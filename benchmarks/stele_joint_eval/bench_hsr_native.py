"""Native UniHIR HSR pipeline (DGL draft + draft text + reflection loops) scored
under the SAME whole-image metrics as bench_frontend_vlm.py / bench_ablation_q27.py.

Calls GPU3 POST /api/analysis (analysis_only, stop_before_ar) per page, then
reconstructs per-GT-cell predictions:
  1. step1 draft transcription (plain chars + box chars in emitted order)
     sequence-aligned (difflib) to the GT reading-order sequence;
  2. HSR reflection rounds replayed through UniHIR's own merge_ocr_texts
     (state = box list, exactly as utils.interleave_inference does);
  3. final pred per GT cell = final box char if a merged box centre falls
     within the cell (expanded 10px), else the step1-aligned char.
M1 = fraction of GT body cells (C02-C28 with GT char) with pred == GT.
M3 = fraction of GT-empty & visually-blank body cells with no final box inside.
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import re
import time
import urllib.request
from pathlib import Path

from PIL import Image

BOX_RE = re.compile(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),([^<]+)<\|box_end\|>")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def svc_post(path, body, timeout=3600):
    req = urllib.request.Request("http://127.0.0.1:6006" + path, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def img_b64(im):
    import base64

    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def reconstruct_step1(text: str) -> tuple[str, list[tuple[int, int, int, int, str]]]:
    """Ordered char sequence (plain + box chars) and parsed boxes (1000-scale)."""
    seq_parts: list[str] = []
    boxes = []
    pos = 0
    for m in BOX_RE.finditer(text or ""):
        seq_parts.append("".join(CJK_RE.findall(text[pos:m.start()])))
        ch = (m.group(5) or "").strip()
        seq_parts.append(ch)
        boxes.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), ch))
        pos = m.end()
    seq_parts.append("".join(CJK_RE.findall(text[pos:])))
    return "".join(seq_parts), boxes


def replay_merges(step1: str, step2: str, merge_fn) -> str:
    """Replay HSR rounds exactly like utils loop: reflec = boxes of current text."""
    state = step1 or ""
    # split step2 into per-round correction chunks by 第N次修正 headers
    chunks = re.split(r"第\d+次修正\s*\n", step2 or "")
    for chunk in chunks:
        if not BOX_RE.search(chunk or "") and "没有发现" not in (chunk or ""):
            continue
        reflec = "".join(
            f"<|box_start|>{m.group(1)},{m.group(2)},{m.group(3)},{m.group(4)},{m.group(5)}<|box_end|>"
            for m in BOX_RE.finditer(state)
        )
        try:
            state = merge_fn(reflec, chunk)
        except Exception as exc:
            print(f"merge replay failed: {exc}", flush=True)
            break
    return state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/root/bagel_exp/hsr_native")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--reflections", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "results.jsonl"

    def rec(row):
        row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(rec_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False)[:500], flush=True)

    # UniHIR's own merge (no self usage) via unbound call on a bare instance
    import sys

    sys.path.insert(0, "/root/Test/UniHIR")
    from utils import UniHIRInferencer

    bare = object.__new__(UniHIRInferencer)
    merge_fn = lambda reflec, corr: UniHIRInferencer.merge_ocr_texts(bare, reflec, corr)  # noqa: E731

    pages = {
        "FS159": ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", "/root/Test/results/demo_jobs/fed92f3822/ledger.json"),
        "FS138": ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json"),
    }
    for page_id, (img_path, ref_path) in pages.items():
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
        gt_by_cell, ref_vis, ref_bbox = {}, {}, {}
        for c in ref["cells"]:
            if not (2 <= int(c["column"]) <= 28):
                continue
            a = c.get("alignment") or {}
            gt_by_cell[c["cell_id"]] = a.get("source_character") or a.get("character") or ""
            ref_vis[c["cell_id"]] = c.get("visual_char") or ""
            ref_bbox[c["cell_id"]] = c["bbox_px"]
        # GT reading-order sequence (columns ascending = RTL reading order, rows ascending)
        ordered_ids = sorted(gt_by_cell, key=lambda cid: (int(cid[1:3]), int(cid.split("_R")[1])))
        gt_seq = "".join(gt_by_cell[c] for c in ordered_ids if gt_by_cell[c])
        gt_ids_with_char = [c for c in ordered_ids if gt_by_cell[c]]

        t0 = time.perf_counter()
        try:
            out = svc_post("/api/analysis", {
                "image_b64": img_b64(img), "num_timesteps": args.steps,
                "reflection_count": args.reflections,
            }, timeout=3600)
            err = None
        except Exception as exc:
            out, err = {}, f"{type(exc).__name__}: {exc}"
        wall = round(time.perf_counter() - t0, 2)
        step1 = out.get("text_step1") or ""
        step2 = out.get("text_step2") or ""
        text_merge = out.get("text_merge") or ""
        (out_dir / f"{page_id}_step1.txt").write_text(step1, encoding="utf-8")
        (out_dir / f"{page_id}_step2.txt").write_text(step2, encoding="utf-8")
        (out_dir / f"{page_id}_merge.txt").write_text(text_merge, encoding="utf-8")

        seq1, _boxes1 = reconstruct_step1(step1)
        ok1, tot1 = 0, len(gt_seq)
        sm = difflib.SequenceMatcher(a=gt_seq, b=seq1, autojunk=False)
        ok1 = sum(m.size for m in sm.get_matching_blocks() if m.size)
        # map GT index -> step1 pred char via matching blocks
        step1_pred_by_gtidx: dict[int, str] = {}
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                step1_pred_by_gtidx[blk.a + k] = seq1[blk.b + k]

        final_text = replay_merges(step1, step2, merge_fn) if step2 else step1
        final_boxes = [(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), (m.group(5) or "").strip())
                       for m in BOX_RE.finditer(final_text)]
        # also consider service-returned text_merge boxes (authoritative final state)
        merge_boxes = [(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), (m.group(5) or "").strip())
                       for m in BOX_RE.finditer(text_merge)]
        use_boxes = merge_boxes if merge_boxes else final_boxes

        def box_char_for_cell(bb_px):
            cx = 0.5 * (bb_px[0] + bb_px[2]); cy = 0.5 * (bb_px[1] + bb_px[3])
            for (nx1, ny1, nx2, ny2, ch) in use_boxes:
                px1, py1 = nx1 / 1000 * W, ny1 / 1000 * H
                px2, py2 = nx2 / 1000 * W, ny2 / 1000 * H
                if px1 - 10 <= cx <= px2 + 10 and py1 - 10 <= cy <= py2 + 10:
                    return ch
            return None

        final_correct = 0
        per_cell = {}
        for gi, cid in enumerate(gt_ids_with_char):
            # gi indexes into gt_seq only when all GT chars are single chars in order;
            # gt_seq built from gt_ids_with_char in same order, so gi aligns.
            bc = box_char_for_cell(ref_bbox[cid])
            pred = bc if bc else step1_pred_by_gtidx.get(gi, "")
            per_cell[cid] = pred
            if pred == gt_by_cell[cid]:
                final_correct += 1
        blanks = [cid for cid in ordered_ids if not gt_by_cell[cid] and not ref_vis[cid]]
        blank_ok = sum(1 for cid in blanks if box_char_for_cell(ref_bbox[cid]) is None)
        rec({
            "task": "HSR_native", "page": page_id, "variant": "HSR_native_pipeline",
            "M1_step1_correct": ok1, "M1_total": tot1, "M1_step1_acc": round(ok1 / max(1, tot1), 4),
            "M1_final_correct": final_correct, "M1_final_acc": round(final_correct / max(1, tot1), 4),
            "M3_blank_ok": blank_ok, "M3_blank_total": len(blanks),
            "n_boxes_step1": len(_boxes1), "n_boxes_final": len(use_boxes),
            "wall_s": wall, "error": err,
        })
    print("DONE hsr_native ->", rec_path, flush=True)


if __name__ == "__main__":
    main()
