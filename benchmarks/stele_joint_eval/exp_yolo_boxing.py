"""Dedicated YOLO glyph-boxing experiment (cross-leaf generalization).

Train: FS138 tight ink boxes (largest carved-ink component per grid cell).
Test : FS159 full page (tiled inference + NMS), scored vs tight GT boxes and
       vs grid cell boxes. Also reports grid-box centre error vs tight GT as baseline.
Run: CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/bagel_exp/qimg-pkgs:/root/Test:/root/Test/UniHIR \
     python3 exp_yolo_boxing.py --out-dir /root/bagel_exp/yolo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8


def tight_boxes_for_page(img_path: str) -> tuple[list[dict], dict]:
    g = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
    mats = g["materials"]
    ink = mats["carved_ink"]
    cells = []
    for c in g["cells"]:
        if not (2 <= int(c["column"]) <= 28):
            continue
        x0, y0, x1, y1 = [int(v) for v in c["bbox_px"]]
        sub = ink[y0:y1, x0:x1]
        ys, xs = np.where(sub)
        if len(xs) >= 12:
            # percentile-trimmed ink bbox (robust to speckle)
            tx0 = int(x0 + np.percentile(xs, 2)); tx1 = int(x0 + np.percentile(xs, 98))
            ty0 = int(y0 + np.percentile(ys, 2)); ty1 = int(y0 + np.percentile(ys, 98))
            if tx1 - tx0 >= 10 and ty1 - ty0 >= 10:
                tight = [tx0, ty0, tx1, ty1]
            else:
                tight = [x0, y0, x1, y1]
        else:
            tight = [x0, y0, x1, y1]
        cells.append({"cell_id": c["cell_id"], "bbox_px": c["bbox_px"], "tight_px": tight})
    return cells, g


def tile_page(img: Image.Image, tile: int = 640, stride: int = 384):
    W, H = img.size
    tiles = []
    xs = list(range(0, max(1, W - tile + 1), stride))
    ys = list(range(0, max(1, H - tile + 1), stride))
    if xs[-1] != W - tile:
        xs.append(W - tile)
    if ys[-1] != H - tile:
        ys.append(max(0, H - tile))
    for ty in ys:
        for tx in xs:
            tiles.append((tx, ty, img.crop((tx, ty, min(W, tx + tile), min(H, ty + tile)))))
    return tiles


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def score(pred_boxes, gt_boxes, iou_thr=0.3):
    used = set()
    hits = 0
    errs = []
    for pb in pred_boxes:
        best_j, best_iou = -1, 0.0
        for j, gb in enumerate(gt_boxes):
            if j in used:
                continue
            v = iou(pb, gb)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= iou_thr:
            hits += 1
            used.add(best_j)
            errs.append(float(np.hypot(0.5 * (pb[0] + pb[2]) - 0.5 * (gt_boxes[best_j][0] + gt_boxes[best_j][2]),
                                       0.5 * (pb[1] + pb[3]) - 0.5 * (gt_boxes[best_j][1] + gt_boxes[best_j][3]))))
    return {
        "n_pred": len(pred_boxes), "n_gt": len(gt_boxes),
        "precision": round(hits / max(1, len(pred_boxes)), 4),
        "recall": round(hits / max(1, len(gt_boxes)), 4),
        "median_center_err_px": round(float(np.median(errs)), 2) if errs else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/root/bagel_exp/yolo")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--weights", default="yolo11n.pt")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_img = "/root/Test/UniHIR/examples/FS_12_138_2.jpg"
    test_img = "/root/Test/UniHIR/examples/FS_12_159_2.jpg"

    train_cells, _ = tight_boxes_for_page(train_img)
    test_cells, _ = tight_boxes_for_page(test_img)
    print(f"train cells={len(train_cells)} test cells={len(test_cells)}", flush=True)

    # grid baseline centre error vs tight GT (test page)
    grid_errs = []
    for c in test_cells:
        gb, tb = c["bbox_px"], c["tight_px"]
        grid_errs.append(float(np.hypot(0.5 * (gb[0] + gb[2]) - 0.5 * (tb[0] + tb[2]),
                                        0.5 * (gb[1] + gb[3]) - 0.5 * (tb[1] + tb[3]))))
    print(f"GRID baseline vs tight GT: median centre err={float(np.median(grid_errs)):.2f}px "
          f"p90={float(np.percentile(grid_errs, 90)):.2f}px", flush=True)

    # Build YOLO dataset (tiles of train page)
    ds = out / "dataset"
    (ds / "images" / "train").mkdir(parents=True, exist_ok=True)
    (ds / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (ds / "images" / "val").mkdir(parents=True, exist_ok=True)
    (ds / "labels" / "val").mkdir(parents=True, exist_ok=True)
    img = Image.open(train_img).convert("RGB")
    W, H = img.size
    tile = 640
    tiles = tile_page(img, tile=tile, stride=384)
    for ti, (tx, ty, crop) in enumerate(tiles):
        name = f"tile_{ti:03d}"
        crop.save(ds / "images" / "train" / f"{name}.jpg", quality=92)
        lines = []
        tw, th = crop.size
        for c in train_cells:
            tb = c["tight_px"]
            # clip to tile
            cx0, cy0 = max(tb[0], tx), max(tb[1], ty)
            cx1, cy1 = min(tb[2], tx + tw), min(tb[3], ty + th)
            if cx1 - cx0 < 8 or cy1 - cy0 < 8:
                continue
            # require >=60% of tight box inside tile
            inter = (cx1 - cx0) * (cy1 - cy0)
            if inter < 0.6 * (tb[2] - tb[0]) * (tb[3] - tb[1]):
                continue
            midx = ((cx0 - tx) + (cx1 - tx)) / 2 / tw
            midy = ((cy0 - ty) + (cy1 - ty)) / 2 / th
            bw = (cx1 - cx0) / tw
            bh = (cy1 - cy0) / th
            lines.append(f"0 {midx:.6f} {midy:.6f} {bw:.6f} {bh:.6f}")
        (ds / "labels" / "train" / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    (ds / "data.yaml").write_text(
        f"path: {ds}\ntrain: images/train\nval: images/train\nnames:\n  0: glyph\n", encoding="utf-8")

    from ultralytics import YOLO

    model = YOLO(args.weights)
    model.train(data=str(ds / "data.yaml"), epochs=args.epochs, imgsz=640, batch=8,
                device=0, workers=2, project=str(out / "runs"), name="train138", exist_ok=True, verbose=False)
    best = out / "runs" / "train138" / "weights" / "best.pt"
    print(f"trained -> {best}", flush=True)

    # Tiled inference on test page + NMS merge
    import torch
    from torchvision.ops import nms as tv_nms

    tm = YOLO(str(best))
    timg = Image.open(test_img).convert("RGB")
    all_boxes, all_scores = [], []
    for (tx, ty, crop) in tile_page(timg, tile=640, stride=384):
        res = tm.predict(crop, conf=0.25, verbose=False)[0]
        for b in res.boxes:
            x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
            all_boxes.append([x0 + tx, y0 + ty, x1 + tx, y1 + ty])
            all_scores.append(float(b.conf[0]))
    if all_boxes:
        keep = tv_nms(torch.tensor(all_boxes, dtype=torch.float32),
                      torch.tensor(all_scores, dtype=torch.float32), 0.45).tolist()
        pred_boxes = [all_boxes[i] for i in keep]
    else:
        pred_boxes = []
    gt_tight = [c["tight_px"] for c in test_cells]
    gt_grid = [c["bbox_px"] for c in test_cells]
    result = {
        "yolo_vs_tightGT": score(pred_boxes, gt_tight),
        "yolo_vs_gridGT": score(pred_boxes, gt_grid),
        "grid_vs_tightGT_center_err_median": round(float(np.median(grid_errs)), 2),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE yolo boxing ->", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
