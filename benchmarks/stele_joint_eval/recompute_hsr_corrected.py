"""Recompute HSR/BAGELN ACC+Blank on CORRECTED GT from saved texts (no GPU calls except none)."""
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/root/Test")
sys.path.insert(0, "/root/bagel_exp")
from audit_hsr_errors import map_pred, reconstruct, replay  # noqa: E402
from benchmarks.stele_joint_eval.agent_v5_core import _sim  # noqa: E402

GT = json.loads(Path("/root/bagel_exp/gt_corrected.json").read_text(encoding="utf-8"))["pages"]
REFS = {
    "FS159": "/root/Test/results/demo_jobs/fed92f3822/ledger.json",
    "FS138": "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json",
}
SIZES = {"FS159": (1836, 1033), "FS138": (1836, 1040)}


def box_in_cell(boxes, bb, W, H):
    cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
    for (x1, y1, x2, y2, ch) in boxes:
        if x1 / 1000 * W - 10 <= cx <= x2 / 1000 * W + 10 and y1 / 1000 * H - 10 <= cy <= y2 / 1000 * H + 10:
            return ch
    return None


for page_id in ("FS159", "FS138"):
    gt_by = GT[page_id]["gt"]
    ref = json.loads(Path(REFS[page_id]).read_text(encoding="utf-8"))
    ref_bbox, ref_vis = {}, {}
    for c in ref["cells"]:
        if 2 <= int(c["column"]) <= 28:
            ref_bbox[c["cell_id"]] = c["bbox_px"]
            ref_vis[c["cell_id"]] = c.get("visual_char") or ""
    ordered = sorted(gt_by, key=lambda cid: (int(cid[1:3]), int(cid.split("_R")[1])))
    gt_ids = [c for c in ordered if gt_by[c]]
    gt_seq = "".join(gt_by[c] for c in gt_ids)
    blanks = [c for c in ordered if not gt_by[c] and not ref_vis[c]]
    W, H = SIZES[page_id]
    print(f"\n=== {page_id} corrected GT: denom={len(gt_ids)} blanks={len(blanks)} ===", flush=True)

    def acc_of(pred_by_idx):
        ex = sum(1 for gi, cid in enumerate(gt_ids) if pred_by_idx.get(gi) == gt_by[cid])
        va = sum(1 for gi, cid in enumerate(gt_ids) if pred_by_idx.get(gi) and _sim(pred_by_idx[gi]) == _sim(gt_by[cid]))
        return ex, va

    # HSR step1 + final
    step1 = Path(f"/root/bagel_exp/hsr_native/{page_id}_step1.txt").read_text(encoding="utf-8")
    step2 = Path(f"/root/bagel_exp/hsr_native/{page_id}_step2.txt").read_text(encoding="utf-8")
    merge_t = Path(f"/root/bagel_exp/hsr_native/{page_id}_merge.txt").read_text(encoding="utf-8")
    seq1, boxes1 = reconstruct(step1)
    map1 = map_pred(gt_seq, seq1)
    ex1, va1 = acc_of(map1)
    final_text = replay(step1, step2) if step2 else step1
    import re

    BOX_RE = re.compile(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),([^<]+)<\|box_end\|>")
    final_boxes = [(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), (m.group(5) or "").strip())
                   for m in BOX_RE.finditer(merge_t or final_text)]
    if not final_boxes:
        final_boxes = [(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), (m.group(5) or "").strip())
                       for m in BOX_RE.finditer(final_text)]
    pred_final = {}
    for gi, cid in enumerate(gt_ids):
        bc = box_in_cell(final_boxes, ref_bbox[cid], W, H)
        pred_final[gi] = bc if bc else map1.get(gi, "")
    exf, vaf = acc_of(pred_final)
    bf1 = [c for c in blanks if box_in_cell(boxes1, ref_bbox[c], W, H) is not None]
    bff = [c for c in blanks if box_in_cell(final_boxes, ref_bbox[c], W, H) is not None]
    print(f"HSR step1 : exact {ex1}/{len(gt_ids)}={ex1/len(gt_ids):.4f} variant {va1}/{len(gt_ids)}={va1/len(gt_ids):.4f} BlankFalse={bf1}")
    print(f"HSR final : exact {exf}/{len(gt_ids)}={exf/len(gt_ids):.4f} variant {vaf}/{len(gt_ids)}={vaf/len(gt_ids):.4f} BlankFalse={bff}")

    # BAGELN draft (saved)
    bt = Path(f"/root/bagel_exp/hsr_audit/{page_id}_bageln_draft.txt").read_text(encoding="utf-8")
    bseq, bboxes = reconstruct(bt)
    bmap = map_pred(gt_seq, bseq)
    exb, vab = acc_of(bmap)
    bfb = [c for c in blanks if box_in_cell(bboxes, ref_bbox[c], W, H) is not None]
    print(f"BAGELN    : exact {exb}/{len(gt_ids)}={exb/len(gt_ids):.4f} variant {vab}/{len(gt_ids)}={vab/len(gt_ids):.4f} BlankFalse={bfb}")
print("\nDONE recompute")
