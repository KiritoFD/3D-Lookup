"""Loop-corrected agentic VLM understanding on a real rubbing (no generation).

Design principle: OCR errors are expected everywhere, so identification must
be a loop, not a pipeline.
  1) Global tile OCR builds the reading-order character sequence.
  2) Every cell gets a native-resolution crop judgment (status + observed
     char). Crop readings correct sequence chars they confidently disagree
     with - the crop judge is shown NO candidate answer, only neighbours.
  3) Retrieval loop (<=3 rounds): multi-width exact flank matching, then a
     fuzzy BM25 anchor fallback that returns the matched corpus passage.
     Passage alignment proposes corrections to neighbour OCR chars; applying
     them makes previously unmatchable flanks match in the next round.
  4) Overlay review adds missed damage cells into the loop.
Disposition: submit only on retrieval-unique evidence that the crop judge
does not contradict; blank = damage localized, explicitly no glyph;
hold = localized but unresolved. Over-reporting is safe by construction.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageDraw

STATS = {"prompt_tokens": 0, "predicted_tokens": 0, "calls": 0, "wall": 0.0}
_LOCK = threading.Lock()


def _data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _salvage_objects(content: str):
    chars, judge = [], {}
    for obj in re.findall(r"\{[^{}]*\}", content):
        fields = {}
        m = re.search(r'"box"\s*:\s*\[([^\]]*)\]', obj)
        if m:
            try:
                fields["box"] = [int(float(x)) for x in m.group(1).split(",")][:4]
            except ValueError:
                pass
        for key in ("char", "status"):
            m = re.search(rf'"{key}"\s*:\s*"([^"]*)"', obj)
            if m:
                fields[key] = m.group(1)
        m = re.search(r'"conf"\s*:\s*([0-9.]+)', obj)
        if m:
            fields["conf"] = float(m.group(1))
        for key in ("observed", "recovered"):
            m = re.search(rf'"{key}"\s*:\s*(?:"([^"]*)"|null)', obj)
            if m:
                fields[key] = m.group(1)
        if "box" in fields and "char" in fields:
            chars.append(fields)
        elif "status" in fields:
            for k, v in fields.items():
                judge.setdefault(k, v)
    if chars:
        return {"chars": chars}
    return judge or None


def vlm_json(endpoint, model, prompt, img, max_tokens=4096):
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": _data_uri(img)}},
            ],
        }],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall = time.time() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or msg.get("reasoning_content") or ""
    timings = data.get("timings") or {}
    with _LOCK:
        STATS["calls"] += 1
        STATS["wall"] += wall
        STATS["prompt_tokens"] += int(timings.get("prompt_n", 0))
        STATS["predicted_tokens"] += int(timings.get("predicted_n", 0))
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object in reply: {content[:300]!r}")
    try:
        return json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        salvaged = _salvage_objects(content)
        if salvaged:
            return salvaged
        raise


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1, union)


def _char(v):
    return v[:1] if isinstance(v, str) and len(v.strip()) == 1 and v.strip() != "?" else None


def _is_cjk(ch) -> bool:
    return isinstance(ch, str) and len(ch) == 1 and ("㐀" <= ch <= "鿿" or "豈" <= ch <= "﫿")


TURN1 = """这是竖排汉字碑帖拓片（白字黑底，自右向左竖排阅读，每列自上而下）的一块局部高清图。请把图中**每一个**字格都列出来按阅读顺序（从右列到左列、每列从上到下），包括完好字、残损字、和完全空白但按列节奏应有字的空格。

只输出一个 JSON 对象，不要解释：
{"chars": [{"box": [x1,y1,x2,y2], "char": "该字完整形态，空白格填?", "status": "intact或partial或erased", "conf": 0到1}]}
box 是该字在图片中的左上角-右下角坐标，归一化 0-1000（x 按图片宽度、y 按图片高度），框要紧贴单字。intact=笔画完整；partial=有残笔缺损；erased=无笔画或只剩微弱残迹。不要漏字，不要合并多个字到一个框。"""

CONFIRM = """这是碑帖拓片中一个目标字格的高清裁剪（目标字在中央，边缘可能有邻字）。请判断中央目标字，不要参考任何候选答案，只看笔画。

只输出一个 JSON 对象，不要解释：
{"status": "intact或partial或erased", "observed": "可见部分对应的单个汉字，几乎无笔画时填 null", "recovered": "完整形态的单个汉字", "conf": 0到1}"""

REVIEW = """这是碑帖拓片局部图，红框是之前标出的残损字。请仔细检查：还有没有被漏掉的残损字（空白格、缺笔字）？

只输出一个 JSON 对象，不要解释：
{"missed": [{"box": [x1,y1,x2,y2], "char": "推测的完整单个汉字"}]}
box 归一化 0-1000（x 按图片宽度、y 按图片高度）。没有漏掉时 missed 为空数组。"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    parser.add_argument("--chunks", default="")
    parser.add_argument("--reference", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    from benchmarks.text_recovery.corpus_builder import to_simplified

    t_start = time.time()
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    print(f"[agent4] image {W}x{H}", flush=True)

    x_slabs = [(0, 700), (580, 1280), (1160, W)]
    y_slabs = [(0, 410), (350, 740), (680, H)]
    tiles = [(x0, y0, x1, y1) for (x0, x1) in x_slabs for (y0, y1) in y_slabs]

    def parse_tile_reply(reply, tx0, ty0, tw, th):
        out = []
        for it in reply.get("chars", []):
            try:
                b = it["box"]
                pb = [int(tx0 + b[0] / 1000 * tw), int(ty0 + b[1] / 1000 * th),
                      int(tx0 + b[2] / 1000 * tw), int(ty0 + b[3] / 1000 * th)]
                if pb[2] <= pb[0] + 4 or pb[3] <= pb[1] + 4:
                    continue
                out.append({"bbox": pb, "char": _char(it.get("char")),
                            "status": str(it.get("status") or "intact"),
                            "conf": float(it.get("conf", 0.7) or 0.7)})
            except Exception:
                continue
        return out

    # ---- Phase 1: global OCR sequence --------------------------------------
    all_chars = []
    for ti, (tx0, ty0, tx1, ty1) in enumerate(tiles):
        tile = img.crop((tx0, ty0, tx1, ty1))
        tw, th = tx1 - tx0, ty1 - ty0
        chars = []
        for attempt in range(2):
            try:
                reply = vlm_json(args.endpoint, args.model, TURN1, tile, max_tokens=6144)
                chars = parse_tile_reply(reply, tx0, ty0, tw, th)
                if len(chars) >= 25 or attempt == 1:
                    break
                reply2 = vlm_json(args.endpoint, args.model,
                                  TURN1 + "\n注意：必须从最右列开始逐列完整列出全部字格，不要提前结束。",
                                  tile, max_tokens=6144)
                chars2 = parse_tile_reply(reply2, tx0, ty0, tw, th)
                if len(chars2) > len(chars):
                    chars = chars2
                break
            except Exception as exc:
                print(f"[agent4] tile {ti} OCR attempt {attempt} FAILED {type(exc).__name__}: {exc}", flush=True)
                chars = []
        if len(chars) < 25:
            mid = tw // 2
            for hx0, hx1 in ((tx0, tx0 + mid), (tx0 + mid, tx1)):
                try:
                    hrep = vlm_json(args.endpoint, args.model, TURN1,
                                    img.crop((hx0, ty0, hx1, ty1)), max_tokens=6144)
                    chars.extend(parse_tile_reply(hrep, hx0, ty0, hx1 - hx0, th))
                except Exception as exc:
                    print(f"[agent4] tile {ti} half FAILED {type(exc).__name__}: {exc}", flush=True)
        print(f"[agent4] tile {ti}: {len(chars)} chars", flush=True)
        all_chars.extend(chars)

    all_chars.sort(key=lambda c: -c["conf"])
    seq_chars = []
    for c in all_chars:
        if all(_iou(c["bbox"], k["bbox"]) < 0.35 for k in seq_chars):
            seq_chars.append(c)
    columns = []
    for c in sorted(seq_chars, key=lambda c: -(c["bbox"][0] + c["bbox"][2]) / 2):
        cx = (c["bbox"][0] + c["bbox"][2]) / 2
        placed = False
        for col in columns:
            if abs(cx - col["cx"]) < 32:
                col["items"].append(c)
                col["cx"] = (col["cx"] * (len(col["items"]) - 1) + cx) / len(col["items"])
                placed = True
                break
        if not placed:
            columns.append({"cx": cx, "items": [c]})
    sequence = []
    for col in sorted(columns, key=lambda c: -c["cx"]):
        sequence.extend(sorted(col["items"], key=lambda c: c["bbox"][1]))
    print(f"[agent4] sequence: {len(sequence)} cells, {len(columns)} columns, calls={STATS['calls']}", flush=True)

    # ---- Phase 2: crop-confirm every cell (no candidate shown) -------------
    def confirm_one(bbox, prompt):
        x0, y0, x1, y1 = bbox
        mx, my = int((x1 - x0) * 0.45), int((y1 - y0) * 0.35)
        crop = img.crop((max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)))
        scale = min(2.0, 384 / max(1, crop.width))
        if scale > 1.0:
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.LANCZOS)
        rep = vlm_json(args.endpoint, args.model, prompt, crop, max_tokens=512)
        return {"status": str(rep.get("status") or ""),
                "observed": _char(rep.get("observed")),
                "recovered": _char(rep.get("recovered")),
                "conf": float(rep.get("conf", 0.5) or 0.5)}

    def confirm_many(items):
        out = [None] * len(items)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(confirm_one, b, p): i for i, (b, p) in enumerate(items)}
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    out[i] = fut.result()
                except Exception as exc:
                    print(f"[agent4] confirm FAILED {type(exc).__name__}: {exc}", flush=True)
                    out[i] = {"status": "partial", "observed": None, "recovered": None, "conf": 0.3}
        return out

    items = [(c["bbox"], CONFIRM) for c in sequence]
    judged = confirm_many(items)
    corrections = []
    for c, j in zip(sequence, judged):
        c["judge"] = j
        c["char_tile"] = c["char"]

    # Box permutation BEFORE relabeling: tile OCR boxes can lag the char
    # list by one cell (box i contains glyph i+1), which put retrieval
    # answers on neighbouring glyphs. The crop judge read the glyph inside
    # each ORIGINAL box, so reassign each position the box whose judged
    # glyph equals its tile char. Only then relabel remaining misreads.
    glyph_src = {}
    for idx, c in enumerate(sequence):
        g = c["judge"]["observed"] or c["judge"]["recovered"]
        if g and c["judge"]["conf"] >= 0.6:
            glyph_src.setdefault(g, []).append(idx)
    orig_boxes = [list(c["bbox"]) for c in sequence]
    new_boxes = [list(b) for b in orig_boxes]
    claimed = set()
    permuted = set()
    for i, c in enumerate(sequence):
        if not c["char"]:
            continue
        g = c["judge"]["observed"] or c["judge"]["recovered"]
        if g == c["char"] or c["judge"]["conf"] < 0.6:
            continue
        for s in glyph_src.get(c["char"], []):
            if abs(s - i) <= 3 and s not in claimed:
                new_boxes[i] = orig_boxes[s]
                claimed.add(s)
                permuted.add(i)
                break
    for i, c in enumerate(sequence):
        c["bbox"] = new_boxes[i]

    n_relabel = 0
    for i, c in enumerate(sequence):
        if i in permuted:
            continue
        j = c["judge"]
        new_char = None
        if j["status"] == "intact" and j["conf"] >= 0.7 and j["recovered"] and j["recovered"] != c["char"]:
            new_char = j["recovered"]
        elif j["conf"] >= 0.7 and j["observed"] and j["observed"] != c["char"] and j["status"] != "erased":
            new_char = j["observed"]
        if new_char:
            corrections.append({"idx": i, "from": c["char"], "to": new_char, "source": "crop_judge"})
            c["char"] = new_char
            n_relabel += 1
    print(f"[agent4] crop confirm done; box permutations={len(permuted)} relabels={n_relabel}, calls={STATS['calls']}", flush=True)

    # ---- Phase 3: retrieval <-> OCR correction loop -------------------------
    retriever = None
    by_chunk = {}
    if args.chunks:
        from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever

        retriever = JointRetriever(Path(args.chunks))
        by_chunk = {d["chunk_id"]: d for d in retriever.docs}
        print("[agent4] retriever indexed", flush=True)

    def flank(idx, width):
        before, j = [], idx - 1
        while j >= 0 and len(before) < width:
            if sequence[j]["char"]:
                before.append(sequence[j]["char"])
            j -= 1
        before.reverse()
        after, j = [], idx + 1
        while j < len(sequence) and len(after) < width:
            if sequence[j]["char"]:
                after.append(sequence[j]["char"])
            j += 1
        return before, after

    def exact_retrieve(idx):
        for w in (5, 3, 2):
            before, after = flank(idx, w)
            if not before or not after:
                continue
            q = "".join(before) + "□" + "".join(after)
            ret = retriever.search_with_status(q, top_k=5, target_gap_index=0)
            if ret.get("status") == "unique" and ret.get("unique_answer") and _is_cjk(ret["unique_answer"][:1]):
                return {"answer": ret["unique_answer"][:1], "kind": "exact",
                        "query": q, "source_ids": ret.get("source_ids", [])}
        return None

    def align_retrieve(idx):
        """Locate the true source passage by window alignment, correct OCR
        neighbours from it, and read out the answer char. Returns
        (answer_char, n_corrections) or None when no alignment is convincing.

        A neighbour counts as matching when the corpus char equals EITHER
        reading (tile OCR or crop judge), so the alignment tolerates errors
        in both sources; positions where neither reading matches the passage
        are exactly the OCR errors the loop exists to fix.
        """
        before_idx = [j for j in range(idx - 1, -1, -1) if sequence[j]["char"]][:5][::-1]
        after_idx = [j for j in range(idx + 1, len(sequence)) if sequence[j]["char"]][:5]
        if not before_idx and not after_idx:
            return None
        query_text = "".join(sequence[j]["char"] for j in before_idx + after_idx)
        hits = retriever.search_text(query_text, top_k=10)
        grams = []
        for lst in (before_idx, after_idx):
            ss = to_simplified("".join(sequence[j]["char"] for j in lst))
            for k in range(max(0, len(ss) - 2)):
                grams.append((ss[k:k + 3], lst[k]))
        offsets = set()
        for h in hits:
            doc = by_chunk.get(h["chunk_id"])
            if doc is None:
                continue
            txt = doc.get("norm_text") or ""
            for g, spos in grams:
                start = 0
                while True:
                    p = txt.find(g, start)
                    if p < 0:
                        break
                    offsets.add((h["chunk_id"], p - spos))
                    start = p + 1

        def known_chars(j):
            vals = set()
            for key in ("char", "char_tile"):
                if sequence[j].get(key):
                    vals.add(to_simplified(sequence[j][key]))
            return vals

        win = [j for j in range(max(0, idx - 8), min(len(sequence), idx + 9)) if j != idx]
        best = None
        for cid, off in offsets:
            txt = by_chunk[cid].get("norm_text") or ""
            ans_pos = off + idx
            if not (0 <= ans_pos < len(txt)):
                continue
            matches = known = 0
            for j in win:
                p = off + j
                if not (0 <= p < len(txt)):
                    continue
                vals = known_chars(j)
                if not vals:
                    continue
                known += 1
                if txt[p] in vals:
                    matches += 1
            if known >= 6 and (best is None or matches > best[0]):
                best = (matches, known, txt, off, ans_pos)
        if best is None or best[0] < max(5, int(0.6 * best[1])) or not _is_cjk(best[2][best[4]]):
            return None
        matches, known, txt, off, ans_pos = best
        ncorr = 0
        for j in win:
            p = off + j
            if 0 <= p < len(txt) and txt[p] not in known_chars(j):
                corrections.append({"idx": j, "from": sequence[j]["char"],
                                    "to": txt[p], "source": "retrieval_align"})
                sequence[j]["char"] = txt[p]
                ncorr += 1
        return txt[ans_pos], ncorr

    flagged = [i for i, c in enumerate(sequence)
               if c["judge"]["status"] != "intact" or c["char"] is None
               or c["status"] != "intact" or c["conf"] < 0.75]
    answers = {}
    if retriever is not None:
        for rnd in range(args.rounds):
            new_answers = 0
            applied = 0
            for idx in flagged:
                if idx in answers:
                    continue
                hit = exact_retrieve(idx)
                if hit:
                    answers[idx] = {**hit, "round": rnd}
                    new_answers += 1
                    continue
                ar = align_retrieve(idx)
                if ar:
                    ans, ncorr = ar
                    answers[idx] = {"answer": ans, "kind": "align", "round": rnd}
                    new_answers += 1
                    applied += ncorr
            print(f"[agent4] retrieval round {rnd}: answers={len(answers)} (+{new_answers}), corrections={applied}", flush=True)
            if new_answers == 0 and applied == 0:
                break

    # ---- Phase 4: overlay review, missed cells re-enter the loop -----------
    slots_idx = list(flagged)
    for ti, (tx0, ty0, tx1, ty1) in enumerate(tiles):
        tile = img.crop((tx0, ty0, tx1, ty1))
        overlay = tile.copy()
        od = ImageDraw.Draw(overlay)
        for i in slots_idx:
            bx = sequence[i]["bbox"]
            if bx[2] > tx0 and bx[0] < tx1 and bx[3] > ty0 and bx[1] < ty1:
                od.rectangle([bx[0] - tx0, bx[1] - ty0, bx[2] - tx0, bx[3] - ty0], outline=(255, 0, 0), width=3)
        try:
            rev = vlm_json(args.endpoint, args.model, REVIEW, overlay, max_tokens=1024)
            missed = rev.get("missed", [])
        except Exception as exc:
            print(f"[agent4] tile {ti} review FAILED {type(exc).__name__}: {exc}", flush=True)
            missed = []
        new_boxes = []
        for it in missed[:12]:
            try:
                b = it["box"]
                pb = [int(tx0 + b[0] / 1000 * (tx1 - tx0)), int(ty0 + b[1] / 1000 * (ty1 - ty0)),
                      int(tx0 + b[2] / 1000 * (tx1 - tx0)), int(ty0 + b[3] / 1000 * (ty1 - ty0))]
                if pb[2] <= pb[0] + 4 or pb[3] <= pb[1] + 4:
                    continue
                if any(_iou(pb, sequence[i]["bbox"]) >= 0.35 for i in slots_idx):
                    continue
                new_boxes.append(pb)
            except Exception:
                continue
        if new_boxes:
            judged_new = confirm_many([(b, CONFIRM) for b in new_boxes])
            for pb, j in zip(new_boxes, judged_new):
                if j["status"] == "intact" and j["observed"] and j["recovered"] == j["observed"]:
                    continue
                sequence.append({"bbox": pb, "char": _char(j["recovered"]),
                                 "status": j["status"], "conf": j["conf"], "judge": j})
                slots_idx.append(len(sequence) - 1)
            print(f"[agent4] tile {ti} review: slots now {len(slots_idx)}", flush=True)

    # ---- Disposition ---------------------------------------------------------
    slots = []
    for idx in slots_idx:
        c = sequence[idx]
        j = c["judge"]
        ans_entry = answers.get(idx)
        ans = ans_entry["answer"] if ans_entry else None
        contradict = (j["observed"] is not None and ans is not None and j["observed"] != ans
                      and to_simplified(j["observed"]) != to_simplified(ans))
        slot = {
            "bbox": c["bbox"], "seq_idx": idx,
            "damage_type": "erased" if j["observed"] is None else "partial",
            "observed_character": j["observed"],
            "judge_recovered": j["recovered"], "judge_conf": j["conf"],
            "judge_status": j["status"],
            "retrieval_answer": ans,
            "retrieval_kind": ans_entry["kind"] if ans_entry else None,
            "retrieval_round": ans_entry.get("round") if ans_entry else None,
            "candidate_characters": [ans] if ans else ([j["recovered"]] if j["recovered"] else []),
        }
        if ans and not contradict:
            slot["disposition"] = "submit"
            slot["recovered_character"] = ans
            slot["evidence_type"] = f"retrieval_{ans_entry['kind']}+no_contradict"
            slot["confidence"] = max(j["conf"], 0.85)
        elif j["status"] == "erased" and j["observed"] is None:
            slot["disposition"] = "blank"
            slot["guessed_character"] = ans or j["recovered"]
            slot["recovered_character"] = None
            slot["confidence"] = j["conf"]
        else:
            slot["disposition"] = "hold"
            slot["guessed_character"] = ans or j["recovered"]
            slot["recovered_character"] = None
            slot["confidence"] = j["conf"]
        slots.append(slot)

    rank = {"submit": 0, "hold": 1, "blank": 2}
    slots.sort(key=lambda s: rank[s["disposition"]])
    deduped = []
    for s in slots:
        if all(_iou(s["bbox"], k["bbox"]) < 0.35 for k in deduped):
            deduped.append(s)
    deduped.sort(key=lambda s: (-s["bbox"][0], s["bbox"][1]))
    for i, s in enumerate(deduped):
        s["slot_id"] = i

    wall = time.time() - t_start
    summary = {
        "image": args.image, "sequence_chars": len(sequence),
        "flagged": len(slots_idx), "slots": len(deduped),
        "disposition_counts": {d: sum(1 for s in deduped if s["disposition"] == d) for d in ("submit", "hold", "blank")},
        "accepted": sum(1 for s in deduped if s["disposition"] == "submit"),
        "retrieval_answers": len(answers),
        "corrections_total": len(corrections),
        "corrections_by_source": {src: sum(1 for c in corrections if c["source"] == src)
                                  for src in sorted({c["source"] for c in corrections})},
        "wall_seconds": round(wall, 1), "vlm_calls": STATS["calls"],
        "prompt_tokens": STATS["prompt_tokens"], "predicted_tokens": STATS["predicted_tokens"],
        "mean_call_seconds_serial": round(STATS["wall"] / max(1, STATS["calls"]), 2),
    }

    if args.reference:
        ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))["boxes"]
        matched_ref = 0
        used = set()
        for r in ref:
            best_i, best_v = -1, 0.0
            for si, s in enumerate(deduped):
                v = _iou(r["bbox"], s["bbox"])
                if v > best_v:
                    best_i, best_v = si, v
            if best_v >= 0.25:
                matched_ref += 1
                used.add(best_i)
        submitted_correct = 0
        harmless = 0
        for s in deduped:
            best_v, best_r = 0.0, None
            for r in ref:
                v = _iou(s["bbox"], r["bbox"])
                if v > best_v:
                    best_v, best_r = v, r
            if s["disposition"] == "submit":
                if best_v >= 0.25 and to_simplified(s["recovered_character"] or "") == to_simplified(best_r["char"]):
                    submitted_correct += 1
            elif best_v < 0.25:
                harmless += 1
        submitted_n = summary["disposition_counts"]["submit"]
        summary["reference_boxes"] = len(ref)
        summary["recall_localized"] = round(matched_ref / max(1, len(ref)), 4)
        summary["precision_localized"] = round(len(used) / max(1, len(deduped)), 4)
        summary["submitted_correct"] = submitted_correct
        summary["submitted_harm"] = submitted_n - submitted_correct
        summary["submitted_char_precision"] = round(submitted_correct / max(1, submitted_n), 4) if submitted_n else None
        summary["recall_submitted_correct"] = round(submitted_correct / max(1, len(ref)), 4)
        summary["harmless_overreport"] = harmless
        print(f"[agent4] vs frozen: localized recall={summary['recall_localized']} "
              f"submitted_correct={submitted_correct}/{submitted_n} harm={summary['submitted_harm']} "
              f"harmless={harmless} disp={summary['disposition_counts']}", flush=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ledger4.json").write_text(
        json.dumps({"slots": deduped, "summary": summary, "corrections": corrections,
                    "sequence_chars": [c["char"] for c in sequence]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (out / "summary4.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.reference:
        ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))["boxes"]
        ov = img.copy()
        od = ImageDraw.Draw(ov)
        for r in ref:
            od.rectangle(r["bbox"], outline=(0, 200, 0), width=3)
        color = {"submit": (255, 0, 0), "hold": (255, 165, 0), "blank": (0, 0, 255)}
        for s in deduped:
            od.rectangle(s["bbox"], outline=color.get(s["disposition"], (255, 0, 0)), width=3)
        ov.save(out / "overlay_agent4_vs_frozen.png")
    print("[agent4] SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
