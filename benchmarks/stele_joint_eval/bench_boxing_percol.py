"""Per-column RapidOCR detection test for vertical stele columns.

Whole-page RapidOCR merges columns into horizontal strips. Test whether feeding
one column crop at a time yields per-glyph boxes, calibrated against GT cells.
Also evaluates ink-tight CV boxes (largest carved-ink component per grid cell)
as the deterministic baseline detector.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/Test")
sys.path.insert(0, "/root/bagel_exp/qimg-pkgs")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402


def match(pred_boxes, gt_cells, iou_thr=0.3):
    def iou(a, b):
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    used, hits, errs = set(), 0, []
    for pb in pred_boxes:
        bj, bv = -1, 0.0
        for j, gb in enumerate(gt_cells):
            v = iou(pb, gb)
            if v > bv:
                bv, bj = v, j
        if bj >= 0 and bv >= iou_thr:
            hits += 1
            used.add(bj)
            errs.append(float(np.hypot(0.5 * (pb[0] + pb[2]) - 0.5 * (gt_cells[bj][0] + gt_cells[bj][2]),
                                        0.5 * (pb[1] + pb[3]) - 0.5 * (gt_cells[bj][1] + gt_cells[bj][3]))))
    return {
        "n_pred": len(pred_boxes), "precision": round(hits / max(1, len(pred_boxes)), 4),
        "recall": round(hits / max(1, len(gt_cells)), 4),
        "median_center_err_px": round(float(np.median(errs)), 2) if errs else None,
        "offsets_dxdy_median": None,
    }


def main():
    from rapidocr_onnxruntime import RapidOCR

    eng = RapidOCR()
    print("RapidOCR loaded", flush=True)
    pages = {
        "FS159": ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", "/root/Test/results/demo_jobs/fed92f3822/ledger.json"),
        "FS138": ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json"),
    }
    for page_id, (img_path, ref_path) in pages.items():
        img = Image.open(img_path).convert("RGB")
        ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
        gt_by_id = {}
        for c in ref["cells"]:
            if 2 <= int(c["column"]) <= 28:
                a = c.get("alignment") or {}
                if a.get("source_character") or a.get("character"):
                    gt_by_id[c["cell_id"]] = c["bbox_px"]
        gt_boxes = list(gt_by_id.values())

        # ink-tight boxes per grid cell (deterministic CV detector baseline)
        g = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        ink = g["materials"]["carved_ink"]
        tight_boxes = []
        for c in g["cells"]:
            if not (2 <= int(c["column"]) <= 28):
                continue
            x0, y0, x1, y1 = [int(v) for v in c["bbox_px"]]
            sub = ink[y0:y1, x0:x1]
            ys, xs = np.where(sub)
            if len(xs) >= 12:
                tight_boxes.append([int(x0 + np.percentile(xs, 2)), int(y0 + np.percentile(ys, 2)),
                                    int(x0 + np.percentile(xs, 98)), int(y0 + np.percentile(ys, 98))])
            else:
                tight_boxes.append([x0, y0, x1, y1])
        print(f"{page_id} ink-tight vs GT grid boxes:", match(tight_boxes, gt_boxes), flush=True)

        # per-column RapidOCR
        by_col = {}
        for c in g["cells"]:
            by_col.setdefault(int(c["column"]), []).append(c)
        all_pred = []
        for col_id in sorted(by_col):
            if not (2 <= col_id <= 28):
                continue
            cs = sorted(by_col[col_id], key=lambda c: int(c["row"]))
            x0 = max(0, min(c["bbox_px"][0] for c in cs) - 14)
            x1 = min(img.width, max(c["bbox_px"][2] for c in cs) + 14)
            y0 = max(0, min(c["bbox_px"][1] for c in cs) - 10)
            y1 = min(img.height, max(c["bbox_px"][3] for c in cs) + 10)
            crop = img.crop((x0, y0, x1, y1))
            # upscale x2 for detector (narrow columns ~80px wide -> 160px)
            crop2 = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
            result, _ = eng(crop2)
            if not result:
                continue
            for item in result:
                poly = item[0]
                xs = [p[0] / 2 + x0 for p in poly]
                ys = [p[1] / 2 + y0 for p in poly]
                all_pred.append([int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))])
        print(f"{page_id} rapid-percol vs GT:", match(all_pred, gt_boxes), flush=True)
        if all_pred:
            print("  sample:", all_pred[:4], flush=True)


if __name__ == "__main__":
    main()
