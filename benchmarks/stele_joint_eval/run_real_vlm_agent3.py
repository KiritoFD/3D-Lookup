"""Global-first agentic VLM understanding on a real rubbing (no generation).

Flow (identification is global, confirmation is local):
  1) Tile OCR of every character cell -> page-level reading-order sequence
     (the agent's own global text map; native HSR reference is never shown).
  2) For each doubtful cell, corpus retrieval with a ~10-char flank window
     (5 chars each side, falling back to 3+3) proposes the character.
  3) Native-resolution crop tool confirms/refutes the proposal per cell.
  4) Overlay review pass adds missed damage, sent through steps 2-3 again.
Disposition per slot: submit (paintable char) / hold (localized, unresolved)
/ blank (damage localized, explicitly no glyph). Over-reporting is safe
because blank/hold slots carry no recovered character into AR.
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


def vlm_text_json(endpoint, model, prompt, max_tokens=2048):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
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
    with urllib.request.urlopen(req, timeout=300) as resp:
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
    return json.loads(content[start:end + 1])


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1, union)


def _char(v):
    return v[:1] if isinstance(v, str) and len(v.strip()) == 1 and v.strip() != "?" else None


TURN1 = """这是竖排汉字碑帖拓片（白字黑底，自右向左竖排阅读，每列自上而下）的一块局部高清图。请把图中**每一个**字格都列出来按阅读顺序（从右列到左列、每列从上到下），包括完好字、残损字、和完全空白但按列节奏应有字的空格。

只输出一个 JSON 对象，不要解释：
{"chars": [{"box": [x1,y1,x2,y2], "char": "该字完整形态，空白格填?", "status": "intact或partial或erased", "conf": 0到1}]}
box 是该字在图片中的左上角-右下角坐标，归一化 0-1000（x 按图片宽度、y 按图片高度），框要紧贴单字。intact=笔画完整；partial=有残笔缺损；erased=无笔画或只剩微弱残迹。不要漏字，不要合并多个字到一个框。"""

CONFIRM = """这是碑帖拓片中一个目标字格的高清裁剪（目标字在中央，边缘可能有邻字）。请结合上下文确认中央目标字。

只输出一个 JSON 对象，不要解释：
{"status": "intact或partial或erased", "observed": "可见部分对应的单个汉字，几乎无笔画时填 null", "recovered": "完整形态的单个汉字", "conf": 0到1}
若上下文给出的检索候选与残存笔画矛盾，以笔画为准；完全看不到笔画时 observed 填 null。"""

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
    parser.add_argument("--flank", type=int, default=5, help="Chars per side for retrieval window (~10 total)")
    args = parser.parse_args()

    t_start = time.time()
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    print(f"[agent3] image {W}x{H}", flush=True)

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

    # ---- Phase 1: global OCR map -------------------------------------------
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
                print(f"[agent3] tile {ti} OCR attempt {attempt} FAILED {type(exc).__name__}: {exc}", flush=True)
                chars = []
        if len(chars) < 25:
            mid = tw // 2
            for hx0, hx1 in ((tx0, tx0 + mid), (tx0 + mid, tx1)):
                try:
                    hrep = vlm_json(args.endpoint, args.model, TURN1,
                                    img.crop((hx0, ty0, hx1, ty1)), max_tokens=6144)
                    chars.extend(parse_tile_reply(hrep, hx0, ty0, hx1 - hx0, th))
                except Exception as exc:
                    print(f"[agent3] tile {ti} half FAILED {type(exc).__name__}: {exc}", flush=True)
        print(f"[agent3] tile {ti}: {len(chars)} chars", flush=True)
        all_chars.extend(chars)

    # dedupe overlapping tiles, then build reading-order sequence by columns
    all_chars.sort(key=lambda c: -c["conf"])
    seq_chars = []
    for c in all_chars:
        if all(_iou(c["bbox"], k["bbox"]) < 0.35 for k in seq_chars):
            seq_chars.append(c)
    columns = []  # each: {"cx": float, "items": [...]}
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
    print(f"[agent3] global OCR: {len(all_chars)} cells -> {len(sequence)} in reading order, "
          f"{len(columns)} columns, calls={STATS['calls']}", flush=True)

    # ---- Phase 2: retrieval identification over ~10-char windows ----------
    retriever = None
    if args.chunks:
        from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever

        retriever = JointRetriever(Path(args.chunks))
        print("[agent3] retriever indexed", flush=True)

    def window_text(idx, flank):
        before = [sequence[j]["char"] for j in range(max(0, idx - flank), idx) if sequence[j]["char"]]
        after = [sequence[j]["char"] for j in range(idx + 1, min(len(sequence), idx + 1 + flank)) if sequence[j]["char"]]
        return "".join(before), "".join(after)

    def retrieve_for(idx):
        result = {"status": None, "answer": None, "candidates": [], "query": None}
        if retriever is None:
            return result
        for flank in (args.flank, 3, 2):
            before, after = window_text(idx, flank)
            if len(before) + len(after) < 4:
                continue
            query = f"{before}□{after}"
            ret = retriever.search_with_status(query, top_k=5, target_gap_index=0)
            result["query"] = query
            result["status"] = ret.get("status")
            if ret.get("status") == "unique" and ret.get("unique_answer"):
                result["answer"] = ret["unique_answer"][:1]
                result["source_ids"] = ret.get("source_ids", [])
                return result
            result["candidates"] = sorted({h["matched_fill"] for h in ret.get("hits", []) if h.get("matched_fill")})[:5]
        return result

    # Retrieval scan over EVERY position: a unique corpus answer that
    # disagrees with the OCR char flags a misread/damaged cell even when the
    # tile-scale status said "intact". Widths fall back 5 -> 3 -> 2 because
    # longer flanks multiply neighbour-OCR errors.
    retrieval = {i: retrieve_for(i) for i in range(len(sequence))}
    n_unique = sum(1 for r in retrieval.values() if r["answer"])
    n_disagree = sum(1 for i, r in retrieval.items()
                     if r["answer"] and sequence[i]["char"] and r["answer"] != sequence[i]["char"])
    print(f"[agent3] retrieval scan: unique={n_unique} disagree_with_ocr={n_disagree}", flush=True)

    # Context-fill identification: the corpus may simply not contain this
    # page's text (verified: even perfect native flanks return no_match), so
    # identification must also come from the VLM's own language prior over
    # the full OCR sequence. Text-only calls, 60 chars per chunk.
    ctx_fill = {}
    suspect_set = set()
    for start in range(0, len(sequence), 60):
        chunk = sequence[start:start + 60]
        s = "".join(c["char"] or "□" for c in chunk)
        prompt = (
            "下面是碑帖拓片按阅读顺序OCR得到的文本片段（竖排佛经，□为残损待定字）。"
            "请逐字检查：语义上明显是误读的字、以及□处应填的字。\n"
            f"片段（下标从0开始）：{s}\n"
            "只输出一个 JSON 对象，不要解释："
            '{"fills": [{"pos": 下标, "char": "你根据文意推断的单个汉字"}], "suspects": [下标]}'
            "\nsuspects 列出你认为本身可能是误读的下标；fills 给出□或误读位置的推测字。"
        )
        try:
            rep = vlm_text_json(args.endpoint, args.model, prompt)
        except Exception as exc:
            print(f"[agent3] ctx-fill chunk {start} FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        for f in rep.get("fills", []):
            try:
                pos = int(f["pos"])
                ch = _char(f["char"])
                if 0 <= pos < len(chunk) and ch:
                    ctx_fill[start + pos] = ch
                    suspect_set.add(start + pos)
            except Exception:
                continue
        for pos in rep.get("suspects", []):
            try:
                pos = int(pos)
                if 0 <= pos < len(chunk):
                    suspect_set.add(start + pos)
            except Exception:
                continue
    print(f"[agent3] context-fill: fills={len(ctx_fill)} suspects={len(suspect_set)} calls={STATS['calls']}", flush=True)

    def _priority(i):
        r = retrieval[i]
        disagree = bool(r["answer"] and sequence[i]["char"] and r["answer"] != sequence[i]["char"])
        return (0 if disagree else 1, sequence[i]["conf"])

    flagged_idx = [i for i, c in enumerate(sequence)
                   if c["status"] != "intact" or c["char"] is None or c["conf"] < 0.9
                   or i in suspect_set or i in ctx_fill
                   or (retrieval[i]["answer"] and retrieval[i]["answer"] != c["char"])]
    flagged_idx.sort(key=_priority)
    if len(flagged_idx) > 280:
        flagged_idx = flagged_idx[:280]
    print(f"[agent3] flagged cells for crop confirm: {len(flagged_idx)} / {len(sequence)}", flush=True)

    # ---- Phase 3: local crop confirmation ----------------------------------
    def confirm_one(bbox, ctx_prompt):
        x0, y0, x1, y1 = bbox
        mx, my = int((x1 - x0) * 0.45), int((y1 - y0) * 0.35)
        crop = img.crop((max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)))
        scale = min(2.0, 384 / max(1, crop.width))
        if scale > 1.0:
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.LANCZOS)
        rep = vlm_json(args.endpoint, args.model, ctx_prompt, crop, max_tokens=512)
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
                    print(f"[agent3] confirm FAILED {type(exc).__name__}: {exc}", flush=True)
                    out[i] = {"status": "partial", "observed": None, "recovered": None, "conf": 0.3}
        return out

    def confirm_prompt(idx):
        before, after = window_text(idx, args.flank)
        cand = retrieval.get(idx, {}).get("answer") or ctx_fill.get(idx)
        parts = [f"上下文（阅读顺序）：前文「{before}」□ 后文「{after}」。"]
        if cand:
            parts.append(f"上下文推断候选：{cand}（与笔画矛盾时以笔画为准）。")
        elif retrieval.get(idx, {}).get("candidates"):
            parts.append(f"语料检索候选：{'、'.join(retrieval[idx]['candidates'])}。")
        return "\n".join(parts) + "\n" + CONFIRM

    confirm_items = [(sequence[i]["bbox"], confirm_prompt(i)) for i in flagged_idx]
    judged = confirm_many(confirm_items) if confirm_items else []
    print(f"[agent3] crop confirmations done, calls={STATS['calls']}", flush=True)

    slots = []
    for i, j in zip(flagged_idx, judged):
        c = sequence[i]
        if j["status"] == "intact" and j["observed"] and j["recovered"] == j["observed"]:
            continue
        ret = retrieval.get(i, {"status": None, "answer": None, "candidates": []})
        slots.append({
            "bbox": c["bbox"], "seq_idx": i,
            "damage_type": "erased" if j["observed"] is None else "partial",
            "observed_character": j["observed"],
            "_judge_recovered": j["recovered"], "_judge_conf": j["conf"],
            "_turn1_char": c["char"],
            "retrieval_status": ret["status"], "retrieval_answer": ret["answer"],
            "ctx_answer": ctx_fill.get(i),
            "candidate_characters": ret["candidates"],
            "retrieval_query": ret.get("query"),
            "source_ids": ret.get("source_ids", []),
        })

    # ---- Phase 4: overlay review per tile ----------------------------------
    for ti, (tx0, ty0, tx1, ty1) in enumerate(tiles):
        tile = img.crop((tx0, ty0, tx1, ty1))
        overlay = tile.copy()
        od = ImageDraw.Draw(overlay)
        for s in slots:
            bx = s["bbox"]
            if bx[2] > tx0 and bx[0] < tx1 and bx[3] > ty0 and bx[1] < ty1:
                od.rectangle([bx[0] - tx0, bx[1] - ty0, bx[2] - tx0, bx[3] - ty0], outline=(255, 0, 0), width=3)
        try:
            rev = vlm_json(args.endpoint, args.model, REVIEW, overlay, max_tokens=1024)
            missed = rev.get("missed", [])
        except Exception as exc:
            print(f"[agent3] tile {ti} review FAILED {type(exc).__name__}: {exc}", flush=True)
            missed = []
        new_items = []
        for it in missed[:12]:
            try:
                b = it["box"]
                pb = [int(tx0 + b[0] / 1000 * (tx1 - tx0)), int(ty0 + b[1] / 1000 * (ty1 - ty0)),
                      int(tx0 + b[2] / 1000 * (tx1 - tx0)), int(ty0 + b[3] / 1000 * (ty1 - ty0))]
                if pb[2] <= pb[0] + 4 or pb[3] <= pb[1] + 4:
                    continue
                if any(_iou(pb, s["bbox"]) >= 0.35 for s in slots):
                    continue
                # nearest sequence position for context
                cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
                near = min(range(len(sequence)),
                           key=lambda k: ((sequence[k]["bbox"][0] + sequence[k]["bbox"][2]) / 2 - cx) ** 2
                           + ((sequence[k]["bbox"][1] + sequence[k]["bbox"][3]) / 2 - cy) ** 2)
                before = "".join(sequence[j]["char"] for j in range(max(0, near - 4), near + 1) if sequence[j]["char"])
                after = "".join(sequence[j]["char"] for j in range(near + 1, min(len(sequence), near + 6)) if sequence[j]["char"])
                prompt = f"上下文（阅读顺序）：前文「{before}」□ 后文「{after}」。\n" + CONFIRM
                new_items.append((pb, prompt, _char(it.get("char"))))
            except Exception:
                continue
        if new_items:
            m_judged = confirm_many([(b, p) for b, p, _ in new_items])
            for (pb, _p, fb), j in zip(new_items, m_judged):
                if j["status"] == "intact" and j["observed"] and j["recovered"] == j["observed"]:
                    continue
                slots.append({
                    "bbox": pb, "seq_idx": -1,
                    "damage_type": "erased" if j["observed"] is None else "partial",
                    "observed_character": j["observed"],
                    "_judge_recovered": j["recovered"], "_judge_conf": j["conf"],
                    "_turn1_char": fb, "retrieval_status": None,
                    "retrieval_answer": None, "candidate_characters": [],
                    "retrieval_query": None, "source_ids": [],
                    "evidence_type": "vlm_review_crop",
                })
            print(f"[agent3] tile {ti} review added slots, total {len(slots)}", flush=True)

    # ---- Disposition ---------------------------------------------------------
    for s in slots:
        ans = s["retrieval_answer"] or s.get("ctx_answer")
        jr = s["_judge_recovered"]
        if ans and (jr == ans or s["observed_character"] == ans):
            s["disposition"] = "submit"
            s["recovered_character"] = ans
            s["evidence_type"] = ("retrieval_unique+crop_agree" if s["retrieval_answer"]
                                 else "context_fill+crop_agree")
            s["confidence"] = max(s["_judge_conf"], 0.85)
        elif not ans and jr and s["_judge_conf"] >= 0.8 and jr == s["_turn1_char"]:
            s["disposition"] = "submit"
            s["recovered_character"] = jr
            s["evidence_type"] = "vlm_crop_tool"
            s["confidence"] = s["_judge_conf"]
        elif s["damage_type"] == "erased" and not s["observed_character"]:
            s["disposition"] = "blank"
            s["guessed_character"] = ans or jr
            s["recovered_character"] = None
            s["confidence"] = s["_judge_conf"]
            if ans and not s["candidate_characters"]:
                s["candidate_characters"] = [ans]
        else:
            s["disposition"] = "hold"
            s["guessed_character"] = ans or jr
            s["recovered_character"] = None
            s["confidence"] = s["_judge_conf"]
            if ans and ans not in s["candidate_characters"]:
                s["candidate_characters"] = sorted(set(s["candidate_characters"] + [ans]))[:5]
        for k in ("_judge_recovered", "_judge_conf", "_turn1_char"):
            s[k.replace("_", "")] = s.pop(k)

    slots.sort(key=lambda s: -s["bbox"][0])
    # dedupe any remaining overlaps keeping submit first
    rank = {"submit": 0, "hold": 1, "blank": 2}
    slots.sort(key=lambda s: rank.get(s["disposition"], 3))
    deduped = []
    for s in slots:
        if all(_iou(s["bbox"], k["bbox"]) < 0.35 for k in deduped):
            deduped.append(s)
    deduped.sort(key=lambda s: (-s["bbox"][0], s["bbox"][1]))
    for i, s in enumerate(deduped):
        s["slot_id"] = i

    wall = time.time() - t_start
    summary = {
        "image": args.image, "sequence_chars": len(sequence), "flagged": len(flagged_idx),
        "slots": len(deduped),
        "disposition_counts": {d: sum(1 for s in deduped if s["disposition"] == d) for d in ("submit", "hold", "blank")},
        "accepted": sum(1 for s in deduped if s["disposition"] == "submit"),
        "retrieval_unique_flagged": n_unique,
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
                if best_v >= 0.25 and s["recovered_character"] == best_r["char"]:
                    submitted_correct += 1
            elif best_v < 0.25:
                harmless += 1
        submitted_n = summary["disposition_counts"]["submit"]
        summary["reference_boxes"] = len(ref)
        summary["recall_localized"] = round(matched_ref / max(1, len(ref)), 4)
        summary["precision_localized"] = round(len(used) / max(1, len(deduped)), 4)
        summary["submitted_correct"] = submitted_correct
        summary["submitted_harm"] = submitted_n - submitted_correct
        summary["submitted_char_precision"] = round(submitted_correct / max(1, submitted_n), 4)
        summary["recall_submitted_correct"] = round(submitted_correct / max(1, len(ref)), 4)
        summary["harmless_overreport"] = harmless
        print(f"[agent3] vs frozen: localized recall={summary['recall_localized']} "
              f"submitted_correct={submitted_correct}/{submitted_n} harm={summary['submitted_harm']} "
              f"harmless={harmless} disp={summary['disposition_counts']}", flush=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ledger3.json").write_text(
        json.dumps({"slots": deduped, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary3.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.reference:
        ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))["boxes"]
        ov = img.copy()
        od = ImageDraw.Draw(ov)
        for r in ref:
            od.rectangle(r["bbox"], outline=(0, 200, 0), width=3)
        color = {"submit": (255, 0, 0), "hold": (255, 165, 0), "blank": (0, 0, 255)}
        for s in deduped:
            od.rectangle(s["bbox"], outline=color.get(s["disposition"], (255, 0, 0)), width=3)
        ov.save(out / "overlay_agent3_vs_frozen.png")
    print("[agent3] SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
