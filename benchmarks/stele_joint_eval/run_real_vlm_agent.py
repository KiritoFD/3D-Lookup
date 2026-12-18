"""Free-form VLM-agent understanding on a real rubbing page.

Replaces UniHIR's native DGL+HSR perception with our external VLM agent:
  1) tiled full-page passes ask the VLM for damaged-character boxes,
  2) per-box native-resolution crops confirm/refine each character,
  3) low-confidence slots fall back to unique-answer corpus retrieval.
Output is a Track-A-style ledger consumed by UniHIR/external_understanding.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
import urllib.request
from pathlib import Path

from PIL import Image


def _data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _vlm_json(endpoint: str, model: str, prompt: str, img: Image.Image, max_tokens: int = 3000) -> dict:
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
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    message = data["choices"][0]["message"]
    content = message.get("content") or message.get("reasoning_content") or ""
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object in VLM reply: {content[:400]!r}")
    return json.loads(content[start:end + 1])


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1, union)


PASS1_PROMPT = """这是一幅竖排汉字碑帖拓片（白字黑底，文字自右向左竖排）。请找出图中残损、缺笔或被墨污遮挡的汉字（完好字不要报）。

只输出一个 JSON 对象，不要解释：
{"damaged": [{"box": [x1, y1, x2, y2], "char": "该字完整形态的单个汉字", "conf": 0到1的数字, "prev": "阅读顺序中该字之前的单个汉字", "next": "阅读顺序中该字之后的单个汉字"}]}
box 为该字在图片中的左上角-右下角坐标，归一化到 0-1000（x 按图片宽度、y 按图片高度）。残损字若完全不可见，char 给你根据字形残迹和文意推测的字，conf 给低分。"""

PASS2_PROMPT = """这是碑帖拓片中一个汉字格子及其周边的高清裁剪，目标字位于裁剪中央。请判断中央字的状态。

只输出一个 JSON 对象，不要解释：
{"status": "intact或partial或erased", "observed": "当前可见部分对应的单个汉字，无可见笔画时填 null", "recovered": "该字完整形态的单个汉字", "conf": 0到1的数字}
intact=笔画完整清晰；partial=有残笔但缺损；erased=完全无笔画。上方被遮挡等情形按可见程度判断。"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    parser.add_argument("--chunks", default="")
    parser.add_argument("--reference-text-merge", default="", help="Native frozen text_merge, evaluation only")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-slots", type=int, default=48)
    args = parser.parse_args()

    t0 = time.time()
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    print(f"[real-agent] image {W}x{H}", flush=True)

    slabs = [(0, 760), (520, 1280), (1040, W)]
    proposals = []
    for si, (x0, x1) in enumerate(slabs):
        tile = img.crop((x0, 0, x1, H))
        t = time.time()
        try:
            reply = _vlm_json(args.endpoint, args.model, PASS1_PROMPT, tile)
        except Exception as exc:
            print(f"[real-agent] tile {si} FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        items = reply.get("damaged", [])
        print(f"[real-agent] tile {si} x{x0}-{x1}: {len(items)} boxes, {time.time()-t:.1f}s", flush=True)
        tw = x1 - x0
        for it in items:
            try:
                bx = it["box"]
                px = [int(x0 + bx[0] / 1000 * tw), int(bx[1] / 1000 * H),
                      int(x0 + bx[2] / 1000 * tw), int(bx[3] / 1000 * H)]
                char = str(it.get("char") or "")[:1]
                if len(char) != 1 or px[2] <= px[0] or px[3] <= px[1]:
                    continue
                proposals.append({
                    "bbox": px, "char": char, "conf": float(it.get("conf", 0.5)),
                    "prev": str(it.get("prev") or "")[:1], "next": str(it.get("next") or "")[:1],
                })
            except Exception:
                continue

    proposals.sort(key=lambda p: -p["conf"])
    kept = []
    for p in proposals:
        if all(_iou(p["bbox"], k["bbox"]) < 0.3 for k in kept):
            kept.append(p)
    kept = kept[: args.max_slots]
    print(f"[real-agent] deduped proposals: {len(kept)}", flush=True)

    retriever = None
    if args.chunks:
        from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever

        retriever = JointRetriever(Path(args.chunks))
        print("[real-agent] retriever indexed", flush=True)

    slots = []
    for i, p in enumerate(kept):
        x0, y0, x1, y1 = p["bbox"]
        mx, my = int((x1 - x0) * 0.7), int((y1 - y0) * 0.7)
        crop = img.crop((max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)))
        t = time.time()
        try:
            rep = _vlm_json(args.endpoint, args.model, PASS2_PROMPT, crop, max_tokens=800)
        except Exception as exc:
            print(f"[real-agent] refine {i} FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        status = str(rep.get("status") or "")
        observed = rep.get("observed")
        observed = observed[:1] if isinstance(observed, str) and len(observed.strip()) == 1 else None
        recovered = rep.get("recovered")
        recovered = recovered[:1] if isinstance(recovered, str) and len(recovered.strip()) == 1 else None
        conf = float(rep.get("conf", p["conf"]) or 0)
        if status == "intact" and observed and recovered == observed:
            print(f"[real-agent] slot {i} {p['bbox']} intact {observed} -> dropped", flush=True)
            continue
        evidence = "vlm_crop"
        candidates = []
        if (recovered is None or conf < 0.65) and retriever is not None and p["prev"] and p["next"]:
            query = f'{p["prev"]}□{p["next"]}'
            ret = retriever.search_with_status(query, top_k=5, target_gap_index=0)
            if ret.get("status") == "unique" and ret.get("unique_answer"):
                recovered = ret["unique_answer"][:1]
                evidence = "retrieval_unique"
            else:
                hits = [h.get("matched_fill") for h in ret.get("hits", []) if h.get("matched_fill")]
                candidates = sorted(set(hits))[:5]
        damage_type = "erased" if observed is None else "partial"
        slots.append({
            "slot_id": len(slots),
            "bbox": p["bbox"],
            "damage_type": damage_type,
            "observed_character": observed,
            "recovered_character": recovered,
            "candidate_characters": candidates,
            "confidence": conf,
            "evidence_type": evidence,
            "pass1_char": p["char"],
        })
        print(f"[real-agent] slot {len(slots)-1} {p['bbox']} {status} obs={observed} rec={recovered} conf={conf:.2f} via {evidence} ({time.time()-t:.1f}s)", flush=True)

    summary = {"image": args.image, "proposals_pass1": len(proposals), "deduped": len(kept),
               "slots": len(slots), "accepted": sum(1 for s in slots if s["recovered_character"]),
               "wall_seconds": round(time.time() - t0, 1)}

    if args.reference_text_merge:
        text = Path(args.reference_text_merge).read_text(encoding="utf-8")
        ref = []
        for m in re.finditer(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),(.+?)<\|box_end\|>", text):
            x1, y1, x2, y2 = (int(m.group(k)) for k in range(1, 5))
            ref.append({"bbox": [x1 * W // 1000, y1 * H // 1000, x2 * W // 1000, y2 * H // 1000],
                        "char": m.group(5)[:1]})
        matched = char_ok = 0
        for r in ref:
            best = max((_iou(r["bbox"], s["bbox"]) for s in slots), default=0.0)
            if best >= 0.25:
                matched += 1
                s_best = max(slots, key=lambda s: _iou(r["bbox"], s["bbox"]))
                if s_best["recovered_character"] == r["char"]:
                    char_ok += 1
        summary["reference_boxes"] = len(ref)
        summary["box_matched_iou025"] = matched
        summary["char_correct_of_matched"] = char_ok
        print(f"[real-agent] vs native reference: boxes={len(ref)} matched={matched} char_ok={char_ok}", flush=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ledger.json").write_text(json.dumps({"slots": slots, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[real-agent] SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
