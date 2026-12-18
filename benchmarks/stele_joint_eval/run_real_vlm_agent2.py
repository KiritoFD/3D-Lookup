"""Agentic-loop VLM understanding on a real rubbing (no generation).

Loop per tile, mirroring native HSR's OCR-first + refinement structure:
  turn 1: OCR *every* character cell in the tile (reading order) with a
          per-char status (intact / partial / erased) and box;
  turn 2: tool use - Python crops each doubtful/damaged char at native
          resolution and the VLM re-judges status + recovered char,
          4-way parallel against the 4 llama-server slots;
  turn 3: review - tile redrawn with proposed damage boxes overlaid,
          VLM reports missed damage, which goes through turn 2 again.
Finally retrieval fills low-confidence slots from reading-order neighbours
(the agent's own OCR map), and the ledger is scored against the frozen
native-HSR reference (evaluation only - never shown to the agent).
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


def _salvage_objects(content: str) -> dict | None:
    """Recover per-char objects from truncated/malformed JSON replies."""
    chars = []
    judge = {}
    for obj in re.findall(r"\{[^{}]*\}", content):
        fields = {}
        m = re.search(r'"box"\s*:\s*\[([^\]]*)\]', obj)
        if m:
            try:
                fields["box"] = [int(float(x)) for x in m.group(1).split(",")][:4]
            except ValueError:
                pass
        m = re.search(r'"char"\s*:\s*"([^"]*)"', obj)
        if m:
            fields["char"] = m.group(1)
        m = re.search(r'"status"\s*:\s*"([^"]*)"', obj)
        if m:
            fields["status"] = m.group(1)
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

CROP_JUDGE = """这是碑帖拓片中一个目标字格的高清裁剪（目标字在中央，边缘可能有邻字）。请判断中央目标字。

只输出一个 JSON 对象，不要解释：
{"status": "intact或partial或erased", "observed": "可见部分对应的单个汉字，几乎无笔画时填 null", "recovered": "完整形态的单个汉字", "conf": 0到1}"""

REVIEW = """这是碑帖拓片局部图，红框是之前标出的残损字FA。请仔细检查：还有没有被漏掉的残损字（空白格、缺笔字）？

只输出一个 JSON 对象，不要解释：
{"missed": [{"box": [x1,y1,x2,y2], "char": "推测的完整单个汉字"}]}
box 归一化 0-1000（x 按图片宽度、y 按图片高度）。没有漏掉时 missed 为空数组。"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    parser.add_argument("--chunks", default="")
    parser.add_argument("--reference", default="", help="Frozen native-HSR JSON (evaluation only)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-crop-per-tile", type=int, default=90)
    args = parser.parse_args()

    t_start = time.time()
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    print(f"[agent2] image {W}x{H}", flush=True)

    x_slabs = [(0, 700), (580, 1280), (1160, W)]
    y_slabs = [(0, 410), (350, 740), (680, H)]
    tiles = [(x0, y0, x1, y1) for (x0, x1) in x_slabs for (y0, y1) in y_slabs]

    def refine_one(page_box, fallback_char, ctx=""):
        x0, y0, x1, y1 = page_box
        mx, my = int((x1 - x0) * 0.45), int((y1 - y0) * 0.35)
        cx0, cy0 = max(0, x0 - mx), max(0, y0 - my)
        cx1, cy1 = min(W, x1 + mx), min(H, y1 + my)
        crop = img.crop((cx0, cy0, cx1, cy1))
        scale = min(2.0, 384 / max(1, crop.width))
        if scale > 1.0:
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.LANCZOS)
        prompt = (f"背景信息：{ctx}\n" + CROP_JUDGE) if ctx else CROP_JUDGE
        rep = vlm_json(args.endpoint, args.model, prompt, crop, max_tokens=512)
        return {
            "status": str(rep.get("status") or ""),
            "observed": _char(rep.get("observed")),
            "recovered": _char(rep.get("recovered")) or fallback_char,
            "conf": float(rep.get("conf", 0.5) or 0.5),
        }

    def refine_many(items):
        """items: list of (page_box, fallback_char, ctx) -> list of judge dicts."""
        out = [None] * len(items)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(refine_one, b, f, c): i for i, (b, f, c) in enumerate(items)}
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    out[i] = fut.result()
                except Exception as exc:
                    print(f"[agent2] crop judge failed: {type(exc).__name__}: {exc}", flush=True)
                    out[i] = {"status": "partial", "observed": None,
                              "recovered": items[i][1], "conf": 0.3}
        return out

    all_slots = []
    ocr_neighbors = {}  # id by rounded bbox -> (prev, next)

    for ti, (tx0, ty0, tx1, ty1) in enumerate(tiles):
        tile = img.crop((tx0, ty0, tx1, ty1))
        tw, th = tx1 - tx0, ty1 - ty0
        t = time.time()
        reply = None
        for attempt in range(2):
            try:
                reply = vlm_json(args.endpoint, args.model, TURN1, tile, max_tokens=6144)
                break
            except Exception as exc:
                print(f"[agent2] tile {ti} OCR attempt {attempt} FAILED {type(exc).__name__}: {exc}", flush=True)
        if reply is None:
            continue
        if len(reply.get("chars", [])) < 25:
            try:
                retry = vlm_json(args.endpoint, args.model,
                                 TURN1 + "\n注意：必须从最右列开始逐列完整列出全部字格，不要提前结束。",
                                 tile, max_tokens=6144)
                if len(retry.get("chars", [])) > len(reply.get("chars", [])):
                    reply = retry
            except Exception as exc:
                print(f"[agent2] tile {ti} short-output retry FAILED {type(exc).__name__}: {exc}", flush=True)
        chars = []
        for it in reply.get("chars", []):
            try:
                b = it["box"]
                page_box = [int(tx0 + b[0] / 1000 * tw), int(ty0 + b[1] / 1000 * th),
                            int(tx0 + b[2] / 1000 * tw), int(ty0 + b[3] / 1000 * th)]
                if page_box[2] <= page_box[0] + 4 or page_box[3] <= page_box[1] + 4:
                    continue
                chars.append({"bbox": page_box, "char": _char(it.get("char")),
                              "status": str(it.get("status") or "intact"),
                              "conf": float(it.get("conf", 0.7) or 0.7)})
            except Exception:
                continue
        if len(chars) < 25:
            # Short-output failure mode (model stops early): split the tile
            # horizontally and OCR each half, then merge.
            mid = tw // 2
            for hx0, hx1 in ((tx0, tx0 + mid), (tx0 + mid, tx1)):
                try:
                    half = img.crop((hx0, ty0, hx1, ty1))
                    hrep = vlm_json(args.endpoint, args.model, TURN1, half, max_tokens=6144)
                except Exception as exc:
                    print(f"[agent2] tile {ti} half x{hx0}-{hx1} FAILED {type(exc).__name__}: {exc}", flush=True)
                    continue
                hw = hx1 - hx0
                for it in hrep.get("chars", []):
                    try:
                        b = it["box"]
                        pb = [int(hx0 + b[0] / 1000 * hw), int(ty0 + b[1] / 1000 * th),
                              int(hx0 + b[2] / 1000 * hw), int(ty0 + b[3] / 1000 * th)]
                        if pb[2] <= pb[0] + 4 or pb[3] <= pb[1] + 4:
                            continue
                        chars.append({"bbox": pb, "char": _char(it.get("char")),
                                      "status": str(it.get("status") or "intact"),
                                      "conf": float(it.get("conf", 0.7) or 0.7)})
                    except Exception:
                        continue
            print(f"[agent2] tile {ti} short-output split retry -> {len(chars)} chars", flush=True)
        print(f"[agent2] tile {ti} ({tx0},{ty0})-({tx1},{ty1}): {len(chars)} chars OCR, "
              f"damaged={sum(c['status'] != 'intact' for c in chars)} ({time.time()-t:.1f}s)", flush=True)

        for idx, c in enumerate(chars):
            before = [chars[j]["char"] for j in range(idx - 1, -1, -1) if chars[j]["char"]][:5][::-1]
            after = [chars[j]["char"] for j in range(idx + 1, len(chars)) if chars[j]["char"]][:5]
            ocr_neighbors[tuple(c["bbox"])] = (before, after)

        # Tile-scale status is unreliable (most tiles report 0 damaged); the
        # native-resolution crop judge is the reliable signal (Track A per-cell
        # intact acc ~0.91), so refine EVERY OCR'd cell.
        doubtful = list(chars)
        doubtful = doubtful[: args.max_crop_per_tile]

        def _ctx(c):
            before, after = ocr_neighbors.get(tuple(c["bbox"]), ([], []))
            parts = []
            if before:
                parts.append(f"阅读顺序前一字={before[-1]}")
            if after:
                parts.append(f"后一字={after[0]}")
            if c["char"]:
                parts.append(f"整图初判={c['char']}")
            return "；".join(parts)

        judged = refine_many([(c["bbox"], c["char"], _ctx(c)) for c in doubtful]) if doubtful else []
        tile_slots = []
        for c, j in zip(doubtful, judged):
            if j["status"] == "intact" and j["observed"] and j["recovered"] == j["observed"]:
                continue
            tile_slots.append({
                "bbox": c["bbox"], "damage_type": "erased" if j["observed"] is None else "partial",
                "observed_character": j["observed"], "recovered_character": j["recovered"],
                "confidence": j["conf"], "evidence_type": "vlm_crop_tool",
                "turn1_char": c["char"], "tile": ti,
            })

        # review pass: overlay proposed damage boxes, ask for misses
        overlay = tile.copy()
        od = ImageDraw.Draw(overlay)
        for s in tile_slots:
            bx = s["bbox"]
            od.rectangle([bx[0] - tx0, bx[1] - ty0, bx[2] - tx0, bx[3] - ty0], outline=(255, 0, 0), width=3)
        try:
            rev = vlm_json(args.endpoint, args.model, REVIEW, overlay, max_tokens=1024)
            missed = rev.get("missed", [])
        except Exception as exc:
            print(f"[agent2] tile {ti} review FAILED {type(exc).__name__}: {exc}", flush=True)
            missed = []
        if missed:
            m_items = []
            for it in missed[:12]:
                try:
                    b = it["box"]
                    pb = [int(tx0 + b[0] / 1000 * tw), int(ty0 + b[1] / 1000 * th),
                          int(tx0 + b[2] / 1000 * tw), int(ty0 + b[3] / 1000 * th)]
                    if pb[2] > pb[0] + 4 and pb[3] > pb[1] + 4:
                        fb = _char(it.get("char"))
                        m_items.append((pb, fb, f"整图初判={fb}" if fb else ""))
                except Exception:
                    continue
            if m_items:
                m_judged = refine_many(m_items)
                for (pb, fb, _ctx_s), j in zip(m_items, m_judged):
                    if j["status"] == "intact" and j["observed"] and j["recovered"] == j["observed"]:
                        continue
                    tile_slots.append({
                        "bbox": pb, "damage_type": "erased" if j["observed"] is None else "partial",
                        "observed_character": j["observed"], "recovered_character": j["recovered"],
                        "confidence": j["conf"], "evidence_type": "vlm_review_crop",
                        "turn1_char": fb, "tile": ti,
                    })
                print(f"[agent2] tile {ti} review added {len(m_items)} missed, slots now {len(tile_slots)}", flush=True)
        print(f"[agent2] tile {ti} slots={len(tile_slots)} calls={STATS['calls']}", flush=True)
        all_slots.extend(tile_slots)

    # dedupe across tiles (overlap zones), keep higher confidence
    all_slots.sort(key=lambda s: -s["confidence"])
    deduped = []
    for s in all_slots:
        if all(_iou(s["bbox"], k["bbox"]) < 0.35 for k in deduped):
            deduped.append(s)
    print(f"[agent2] merged slots before retrieval: {len(deduped)} (raw {len(all_slots)})", flush=True)

    retriever = None
    if args.chunks:
        from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever

        retriever = JointRetriever(Path(args.chunks))
        print("[agent2] retriever indexed", flush=True)
    if retriever is not None:
        from benchmarks.text_recovery.corpus_builder import to_simplified

        by_chunk = {d["chunk_id"]: d for d in retriever.docs}

        def fuzzy_anchor_answer(before, after):
            """BM25 over flank text, then read the char after the anchor span.

            Tolerates neighbour OCR errors that kill exact multi-gap matching:
            take top hits for the concatenated flanks, locate the longest
            suffix of `before` in each hit's norm_text, and read the next
            char (checked against the `after` prefix). Unique iff all
            verifying hits agree on one character.
            """
            query_text = "".join(before[-5:]) + "".join(after[:5])
            hits = retriever.search_text(query_text, top_k=5)
            answers = {}
            for h in hits:
                doc = by_chunk.get(h["chunk_id"])
                if doc is None:
                    continue
                txt = doc.get("norm_text") or ""
                for alen in (5, 4, 3, 2):
                    anchor = to_simplified("".join(before[-alen:])) if len(before) >= alen else ""
                    if not anchor or anchor not in txt:
                        continue
                    i = txt.index(anchor) + len(anchor)
                    if i >= len(txt):
                        continue
                    nxt = txt[i:i + 1 + min(2, len(after))]
                    want = to_simplified("".join(after[:2])) if after else ""
                    if want and not nxt[1:].startswith(want[:len(nxt) - 1]):
                        continue
                    answers[nxt[0]] = answers.get(nxt[0], 0) + 1
                    break
            if len(answers) == 1:
                return next(iter(answers))
            return None

        for s in deduped:
            before, after = ocr_neighbors.get(tuple(s["bbox"]), ([], []))
            s["prev_char"] = before[-1] if before else None
            s["next_char"] = after[0] if after else None
            s["retrieval_status"] = None
            if not (before and after):
                continue
            ans = None
            source_ids = []
            # Exact multi-gap at decreasing widths (long flanks are selective
            # but brittle to neighbour OCR errors; short flanks are robust
            # but ambiguous), then the fuzzy anchor fallback.
            for w in (5, 3, 2):
                query = "".join(before[-w:]) + "□" + "".join(after[:w])
                s["retrieval_query"] = query
                ret = retriever.search_with_status(query, top_k=5, target_gap_index=0)
                s["retrieval_status"] = ret.get("status")
                if ret.get("status") == "unique" and ret.get("unique_answer"):
                    ans = ret["unique_answer"][:1]
                    source_ids = ret.get("source_ids", [])
                    break
                s["candidate_characters"] = sorted({h["matched_fill"] for h in ret.get("hits", []) if h.get("matched_fill")})[:5]
            if ans is None:
                fuzzy = fuzzy_anchor_answer(before, after)
                if fuzzy:
                    ans = fuzzy[:1]
                    s["retrieval_status"] = "fuzzy_unique"
            if ans:
                if ans != s["recovered_character"]:
                    s["vlm_recovered"] = s["recovered_character"]
                s["recovered_character"] = ans
                s["confidence"] = max(s["confidence"], 0.85)
                s["evidence_type"] = "retrieval_unique"
                s["source_ids"] = source_ids

    # Three-state disposition. Over-reporting damage is harmless PROVIDED the
    # harness can say "no character here": only slots cleared to submit may
    # carry a recovered character into AR; hold/blank must not paint a guess.
    # Calibration on v2b/v2c ledgers: crop-judge conf>=0.8 is still only ~30%
    # char-correct, so submit requires retrieval-unique evidence, or crop
    # conf>=0.8 with turn-1/tile OCR agreement on the same character.
    for s in deduped:
        rec = s.get("recovered_character")
        # Submit gate is retrieval-unique ONLY: offline rescoring showed
        # crop-judge confidence and turn1 agreement are not correctness
        # evidence on real rubbings (v2c agree-submit was 1/41 correct).
        if s.get("evidence_type") == "retrieval_unique" and rec:
            s["disposition"] = "submit"
        elif s.get("damage_type") == "erased" and not s.get("observed_character"):
            s["disposition"] = "blank"
            s["guessed_character"] = rec
            s["recovered_character"] = None
        elif rec or s.get("observed_character"):
            s["disposition"] = "hold"
            s["guessed_character"] = rec
            s["recovered_character"] = None
        else:
            s["disposition"] = "blank"
            s["guessed_character"] = rec
            s["recovered_character"] = None

    deduped.sort(key=lambda s: (-s["bbox"][0], s["bbox"][1]))
    for i, s in enumerate(deduped):
        s["slot_id"] = i

    wall = time.time() - t_start
    summary = {
        "image": args.image, "slots": len(deduped),
        "accepted": sum(1 for s in deduped if s["recovered_character"]),
        "wall_seconds": round(wall, 1),
        "vlm_calls": STATS["calls"],
        "prompt_tokens": STATS["prompt_tokens"],
        "predicted_tokens": STATS["predicted_tokens"],
        "overall_tps": round(STATS["predicted_tokens"] / max(1e-9, STATS["wall"]), 2),
        "mean_call_seconds": round(STATS["wall"] / max(1, STATS["calls"]), 2),
    }

    if args.reference:
        ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))["boxes"]
        matched_ref = 0
        char_ok = 0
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
                if deduped[best_i]["recovered_character"] == r["char"]:
                    char_ok += 1
        summary["reference_boxes"] = len(ref)
        summary["recall_iou025"] = round(matched_ref / max(1, len(ref)), 4)
        summary["precision_iou025"] = round(len(used) / max(1, len(deduped)), 4)
        summary["char_acc_on_matched"] = round(char_ok / max(1, matched_ref), 4)
        summary["matched"] = matched_ref
        summary["char_ok"] = char_ok
        # Disposition-aware harm accounting: a submitted slot that matches no
        # frozen box, or carries the wrong character, would paint a wrong
        # glyph into intact text (harm). Blank/hold slots only record damage
        # localization and cannot harm downstream AR.
        disp_counts = {"submit": 0, "hold": 0, "blank": 0}
        submitted_correct = 0
        harmless_overreport = 0
        for s in deduped:
            disp_counts[s.get("disposition", "?")] = disp_counts.get(s.get("disposition", "?"), 0) + 1
            best_i, best_v = -1, 0.0
            for ri, r in enumerate(ref):
                v = _iou(s["bbox"], r["bbox"])
                if v > best_v:
                    best_i, best_v = ri, v
            if s.get("disposition") == "submit":
                if best_v >= 0.25 and s.get("recovered_character") == ref[best_i]["char"]:
                    submitted_correct += 1
            elif best_v < 0.25:
                harmless_overreport += 1
        submitted_n = disp_counts.get("submit", 0)
        summary["disposition_counts"] = disp_counts
        summary["submitted_correct"] = submitted_correct
        summary["submitted_harm"] = submitted_n - submitted_correct
        summary["submitted_char_precision"] = round(submitted_correct / max(1, submitted_n), 4)
        summary["recall_submitted_correct"] = round(submitted_correct / max(1, len(ref)), 4)
        summary["harmless_overreport_blank_hold"] = harmless_overreport
        print(f"[agent2] vs frozen HSR: recall@.25={summary['recall_iou025']} "
              f"prec={summary['precision_iou025']} char_acc={summary['char_acc_on_matched']} "
              f"disp={disp_counts} submitted_correct={submitted_correct}/{submitted_n} "
              f"harm={summary['submitted_harm']} harmless_overreport={harmless_overreport}", flush=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ledger2.json").write_text(
        json.dumps({"slots": deduped, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.reference:
        ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))["boxes"]
        ov = img.copy()
        od = ImageDraw.Draw(ov)
        for r in ref:
            od.rectangle(r["bbox"], outline=(0, 200, 0), width=3)
        for s in deduped:
            od.rectangle(s["bbox"], outline=(255, 0, 0), width=3)
        ov.save(out / "overlay_agent2_vs_frozen.png")
    print("[agent2] SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
