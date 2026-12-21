"""Dedicated detector boxing evaluation vs GT cell boxes (reference ledgers).

Boxers compared (same GT, same matching: predicted box centre inside GT cell):
  grid   : locate_grid_v8 lattice cell boxes (current CV boxes, no learned detector)
  dgl    : UniHIR DGL draft mask connected-component tight boxes (existing job masks)
  rapid  : RapidOCR (DBNet ONNX) detection boxes, raw
Metrics: precision (matched pred / all pred), recall on glyph-bearing GT cells,
         recall on DGL-damaged GT cells, median centre error (px) for matched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/Test")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402


def match_stats(pred_boxes, gt_cells):
    """pred_boxes: list of [x1,y1,x2,y2] px. gt_cells: list of dicts with bbox_px + flags."""
    gt_centers = []
    for c in gt_cells:
        bb = c["bbox_px"]
        gt_centers.append((0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3]), bb))
    matched_pred = 0
    errs = []
    hit_gt = set()
    for pb in pred_boxes:
        pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
        best_j, best_d = -1, 1e18
        for j, (gx, gy, bb) in enumerate(gt_centers):
            if bb[0] - 6 <= pcx <= bb[2] + 6 and bb[1] - 6 <= pcy <= bb[3] + 6:
                d = (pcx - gx) ** 2 + (pcy - gy) ** 2
                if d < best_d:
                    best_d, best_j = d, j
        if best_j >= 0:
            matched_pred += 1
            hit_gt.add(best_j)
            errs.append(float(np.sqrt(best_d)))
    prec = matched_pred / max(1, len(pred_boxes))
    rec = len(hit_gt) / max(1, len(gt_cells))
    return {
        "n_pred": len(pred_boxes), "precision": round(prec, 4), "recall": round(rec, 4),
        "n_hit_gt": len(hit_gt), "median_center_err_px": round(float(np.median(errs)), 2) if errs else None,
    }


def dgl_boxes_from_mask(mask_path: str, min_area: int = 60):
    mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    try:
        import cv2

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        boxes = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area >= min_area:
                boxes.append([int(x), int(y), int(x + w), int(y + h)])
        return boxes
    except Exception:
        from scipy import ndimage

        labels, n = ndimage.label(mask)
        boxes = []
        objs = ndimage.find_objects(labels)
        for i, sl in enumerate(objs, start=1):
            if sl is None:
                continue
            area = int((labels[sl] == i).sum())
            if area >= min_area:
                boxes.append([int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)])
        return boxes


def main():
    pages = {
        "FS159": ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", "/root/Test/results/demo_jobs/fed92f3822/ledger.json", "/root/Test/results/demo_jobs/97bec79166/dgl_mask.png"),
        "FS138": ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json", "/root/Test/results/demo_jobs/d9b8786cb2/dgl_mask.png"),
    }
    # Optional RapidOCR
    try:
        sys.path.insert(0, "/root/bagel_exp/qimg-pkgs")
        from rapidocr_onnxruntime import RapidOCR

        rapid = RapidOCR()
        print("RapidOCR loaded", flush=True)
    except Exception as exc:
        rapid = None
        print(f"RapidOCR unavailable: {exc}", flush=True)

    for page_id, (img_path, ref_path, mask_path) in pages.items():
        img = Image.open(img_path).convert("RGB")
        ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
        gt_cells = []
        for c in ref["cells"]:
            if not (2 <= int(c["column"]) <= 28):
                continue
            a = c.get("alignment") or {}
            gt = a.get("source_character") or a.get("character") or ""
            if gt:
                cc = dict(c)
                cc["_damaged"] = bool((c.get("dgl_draft") or {}).get("damaged"))
                gt_cells.append(cc)
        damaged_cells = [c for c in gt_cells if c["_damaged"]]
        print(f"\n=== {page_id}: GT glyph cells={len(gt_cells)} damaged={len(damaged_cells)} ===", flush=True)

        # grid boxes (current locate_grid_v8)
        grid = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        grid_boxes = [c["bbox_px"] for c in grid["cells"] if 2 <= int(c["column"]) <= 28]
        print("grid :", match_stats(grid_boxes, gt_cells), flush=True)

        # DGL tight boxes from mask
        dboxes = dgl_boxes_from_mask(mask_path)
        print("dgl  :", match_stats(dboxes, gt_cells), "recall_damaged:", match_stats(dboxes, damaged_cells)["recall"], flush=True)

        # RapidOCR raw detection boxes
        if rapid is not None:
            result, _elapse = rapid(img_path)
            rboxes = []
            if result:
                for item in result:
                    poly = item[0]
                    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
                    rboxes.append([int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))])
            print("rapid:", match_stats(rboxes, gt_cells), f"raw_n={len(rboxes)}", flush=True)
            if rboxes:
                print("  sample rapid boxes:", rboxes[:5], flush=True)


if __name__ == "__main__":
    main()
