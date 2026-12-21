"""Character Grounding evaluation: quantitative metrics + visual adjudication sheets.

Implements the Character Grounding phase metrics (one-to-one binding):
  - Character Recall / Precision / F1 (optimal 1:1 assignment on normalized centre distance)
  - Duplicate Rate (extra predictions bound to an already-bound GT char)
  - Wrong Binding Rate (a prediction's max-IoU GT differs from its assigned GT)
  - Normalized centre error P50/P90 and within-{0.15,0.25,0.35} pitch ratios
  - Stroke Coverage (GT-ink pixels covered by assigned pred box)
  - IoU, size ratio (median area ratio)
  - Blank false alarm (predictions centred inside GT-blank cells)
Visual adjudication:
  - `render_adjudication_sheet` draws crops with GT (green) and pred (red/cyan) boxes,
    per-cell metrics, and page-level metric banner -> JPG for human review.
  - `--audit` CLI runs a boxer on a page and writes sheets + summary JSON.

Boxers supported via `--boxer`:
  grid     : locate_grid_v8 lattice cell boxes (current)
  tight    : ink-tight percentile boxes inside lattice cells
  grounding: build_character_grounding (Route B, fuse_w/expand/min_frac)
GT box file format (visual adjudication subset):
  {"pages": {"FS159": {"cells": {"C02_R01": [x1,y1,x2,y2], ...}, "source": "..."}}}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/root/Test")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402
from benchmarks.stele_joint_eval.edge_agent_v9 import build_character_grounding  # noqa: E402

PAGES = {
    "FS159": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
    "FS138": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
}
REFS = {
    "FS159": "/root/Test/results/demo_jobs/fed92f3822/ledger.json",
    "FS138": "/root/Test/results/demo_jobs/d9b8786cb2/ledger.json",
}


def font(sz: int):
    for fp in ("/root/Test/UniHIR/font/KaiXinSongA.ttf", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"):
        if Path(fp).exists():
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def _center(bb):
    return 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_one_to_one(pred: dict[str, list[int]], gt: dict[str, list[int]], px: float, py: float, max_dn: float = 0.35):
    """Optimal 1:1 assignment (Hungarian) by normalized centre distance."""
    from scipy.optimize import linear_sum_assignment

    p_ids = list(pred.keys())
    g_ids = list(gt.keys())
    if not p_ids or not g_ids:
        return {}, {}, []
    cost = np.full((len(p_ids), len(g_ids)), 1e6, dtype=np.float64)
    dn = np.zeros((len(p_ids), len(g_ids)), dtype=np.float64)
    for i, pid in enumerate(p_ids):
        pcx, pcy = _center(pred[pid])
        for j, gid in enumerate(g_ids):
            gcx, gcy = _center(gt[gid])
            d = float(np.hypot((pcx - gcx) / px, (pcy - gcy) / py))
            dn[i, j] = d
            if d <= max_dn:
                cost[i, j] = d
    ri, ci = linear_sum_assignment(cost)
    assigned_pred = {}
    assigned_gt = {}
    for i, j in zip(ri, ci):
        if cost[i, j] >= 1e5:
            continue
        assigned_pred[p_ids[i]] = g_ids[j]
        assigned_gt[g_ids[j]] = p_ids[i]
    unassigned_pred = [p for p in p_ids if p not in assigned_pred]
    unassigned_gt = [g for g in g_ids if g not in assigned_gt]
    return assigned_pred, assigned_gt, (unassigned_pred, unassigned_gt, dn)


def evaluate_boxes(pred: dict[str, list[int]], gt: dict[str, list[int]], px: float, py: float,
                   ink=None, blank_cells: dict[str, list[int]] | None = None, max_dn: float = 0.35) -> dict:
    ap, ag, (up, ug, dn_mat) = match_one_to_one(pred, gt, px, py, max_dn)
    n_pred, n_gt = len(pred), len(gt)
    n_match = len(ap)
    rec = n_match / max(1, n_gt)
    prec = n_match / max(1, n_pred)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    # centre errors of matched pairs
    dns = []
    ious, covs, ratios, wrong = [], [], [], 0
    p_ids = list(pred.keys())
    g_ids = list(gt.keys())
    p_idx = {p: i for i, p in enumerate(p_ids)}
    g_idx = {g: j for j, g in enumerate(g_ids)}
    for pid, gid in ap.items():
        dns.append(float(dn_mat[p_idx[pid], g_idx[gid]]))
        pb, gb = pred[pid], gt[gid]
        ious.append(_iou(pb, gb))
        ratios.append(((pb[2] - pb[0]) * (pb[3] - pb[1])) / max(1.0, (gb[2] - gb[0]) * (gb[3] - gb[1])))
        # wrong binding: max-IoU gt is a different gt than the assigned one
        best_g, best_v = gid, -1.0
        for g2 in g_ids:
            v = _iou(pb, gt[g2])
            if v > best_v:
                best_v, best_g = v, g2
        if best_g != gid and best_v > _iou(pb, gb) + 0.05:
            wrong += 1
        if ink is not None:
            sub = ink[gb[1]:gb[3], gb[0]:gb[2]]
            if sub.size and sub.any():
                ix0, iy0 = max(gb[0], pb[0]) - gb[0], max(gb[1], pb[1]) - gb[1]
                ix1, iy1 = min(gb[2], pb[2]) - gb[0], min(gb[3], pb[3]) - gb[1]
                cov = float(sub[max(0, iy0):max(0, iy1), max(0, ix0):max(0, ix1)].sum()) if ix1 > ix0 and iy1 > iy0 else 0.0
                covs.append(cov / max(1.0, float(sub.sum())))
    dns = np.array(dns) if dns else np.array([np.nan])
    dup = max(0, n_pred - n_match)  # unmatched extra predictions (upper bound on duplicates/extra)
    blank_fa = 0
    if blank_cells:
        for pid, pb in pred.items():
            cx, cy = _center(pb)
            for gid, gb in blank_cells.items():
                if gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3]:
                    blank_fa += 1
                    break
    return {
        "n_gt": n_gt, "n_pred": n_pred, "n_match": n_match,
        "recall": round(rec, 4), "precision": round(prec, 4), "f1": round(f1, 4),
        "dn_p50": round(float(np.nanpercentile(dns, 50)), 4) if n_match else None,
        "dn_p90": round(float(np.nanpercentile(dns, 90)), 4) if n_match else None,
        "within_0.15": round(float((dns <= 0.15).mean()), 4) if n_match else 0.0,
        "within_0.25": round(float((dns <= 0.25).mean()), 4) if n_match else 0.0,
        "within_0.35": round(float((dns <= 0.35).mean()), 4) if n_match else 0.0,
        "duplicate_extra_preds": dup,
        "duplicate_rate": round(dup / max(1, n_pred), 4),
        "wrong_binding_rate": round(wrong / max(1, n_match), 4) if n_match else 0.0,
        "iou_mean": round(float(np.mean(ious)), 4) if ious else None,
        "stroke_coverage": round(float(np.mean(covs)), 4) if covs else None,
        "size_ratio_median": round(float(np.median(ratios)), 3) if ratios else None,
        "blank_false_alarms": blank_fa,
        "_pairs": {"assigned_pred": ap, "assigned_gt": ag, "unassigned_pred": up, "unassigned_gt": ug,
                   "dn_mat": dn_mat, "p_ids": p_ids, "g_ids": g_ids},
    }


def get_pred_boxes(page_id: str, boxer: str, *, fuse_w=0.5, expand=1.1, min_frac=0.8,
                   det_dir: str = "/root/bagel_exp/autohdr_det"):
    grid = locate_grid_v8(PAGES[page_id], elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
    cells, mats, stats = grid["cells"], grid["materials"], grid["stats"]
    px, py = float(stats["pitch_x"]), float(stats["pitch_y"])
    ink = mats["carved_ink"]
    pred = {}
    if boxer == "grid":
        for c in cells:
            if 2 <= int(c["column"]) <= 28:
                pred[c["cell_id"]] = [int(v) for v in c["bbox_px"]]
    elif boxer == "tight":
        for c in cells:
            if not (2 <= int(c["column"]) <= 28):
                continue
            x0, y0, x1, y1 = [int(v) for v in c["bbox_px"]]
            sub = ink[y0:y1, x0:x1]
            ys, xs = np.where(sub)
            if len(xs) >= 8:
                pred[c["cell_id"]] = [int(x0 + np.percentile(xs, 2)), int(y0 + np.percentile(ys, 2)),
                                      int(x0 + np.percentile(xs, 98)), int(y0 + np.percentile(ys, 98))]
            else:
                pred[c["cell_id"]] = [x0, y0, x1, y1]
    elif boxer == "grounding":
        gnd = build_character_grounding(cells, mats, stats, fuse_w=fuse_w, expand=expand, min_frac=min_frac,
                                        image_size=(ink.shape[1], ink.shape[0]))
        for g in gnd:
            if 2 <= int(g["column"]) <= 28:
                pred[g["cell_id"]] = [int(v) for v in g["glyph_bbox"]]
    elif boxer in ("autohdr", "fusion"):
        det_path = Path(det_dir) / f"{page_id}_detections.json"
        dets = json.loads(det_path.read_text(encoding="utf-8"))
        det_boxes = [d["bbox"] for d in dets]
        if boxer == "autohdr":
            for i, bb in enumerate(det_boxes):
                pred[f"det_{i}"] = [int(round(v)) for v in bb]
        else:
            # one-to-one matching detector -> lattice cell centres (Hungarian, normalized distance)
            from scipy.optimize import linear_sum_assignment
            cell_list = [c for c in cells if 2 <= int(c["column"]) <= 28]
            if det_boxes and cell_list:
                cost = np.full((len(det_boxes), len(cell_list)), 1e6, dtype=np.float64)
                for i, bb in enumerate(det_boxes):
                    dcx, dcy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
                    for j, c in enumerate(cell_list):
                        gcx = 0.5 * (c["bbox_px"][0] + c["bbox_px"][2])
                        gcy = 0.5 * (c["bbox_px"][1] + c["bbox_px"][3])
                        d = float(np.hypot((dcx - gcx) / px, (dcy - gcy) / py))
                        if d <= 0.5:
                            cost[i, j] = d
                ri, ci = linear_sum_assignment(cost)
                matched_det, matched_cell = set(), set()
                for i, j in zip(ri, ci):
                    if cost[i, j] >= 1e5:
                        continue
                    c = cell_list[j]
                    pred[c["cell_id"]] = [int(round(v)) for v in det_boxes[i]]
                    matched_det.add(i); matched_cell.add(j)
                for j, c in enumerate(cell_list):
                    if j not in matched_cell:
                        pred[c["cell_id"]] = [int(v) for v in c["bbox_px"]]  # expected position (geometry prior)
                for i, bb in enumerate(det_boxes):
                    if i not in matched_det:
                        pred[f"extra_{i}"] = [int(round(v)) for v in bb]
    else:
        raise ValueError(boxer)
    return pred, grid


def render_adjudication_sheet(page_id: str, pred: dict[str, list[int]], gt: dict[str, list[int]],
                              ev: dict, out_path: Path, *, title: str, max_cells: int = 48):
    """Visual adjudication sheet: crops with GT (green) vs pred (cyan) boxes, sorted by worst centre error first."""
    img = Image.open(PAGES[page_id]).convert("RGB")
    pairs = ev["_pairs"]
    ap = pairs["assigned_pred"]
    dn_mat = pairs["dn_mat"]
    p_ids = pairs["p_ids"]
    g_ids = pairs["g_ids"]
    p_idx = {p: i for i, p in enumerate(p_ids)}
    g_idx = {g: j for j, g in enumerate(g_ids)}
    rows = []
    for pid, gid in ap.items():
        rows.append((float(dn_mat[p_idx[pid], g_idx[gid]]), gid, pid, "match"))
    for gid in pairs["unassigned_gt"]:
        rows.append((99.0, gid, None, "miss"))
    for pid in pairs["unassigned_pred"]:
        rows.append((98.0, None, pid, "extra"))
    rows.sort(key=lambda r: (-r[0], str(r[1]) or str(r[2])))
    rows = rows[:max_cells]

    cols, cw, chh, lh = 6, 230, 210, 30
    rows_n = max(1, (len(rows) + cols - 1) // cols)
    banner_h = 46
    sheet = Image.new("RGB", (cols * cw + 10, banner_h + rows_n * (chh + lh) + 10), (28, 28, 32))
    dr = ImageDraw.Draw(sheet)
    dr.text((10, 8), f"{title}  |  R={ev['recall']:.3f} P={ev['precision']:.3f} F1={ev['f1']:.3f}  "
                     f"dn50={ev['dn_p50']} dn90={ev['dn_p90']}  dup={ev['duplicate_rate']:.3f}  "
                     f"cov={ev['stroke_coverage']}  iou={ev['iou_mean']}",
            fill=(255, 230, 140), font=font(17))
    dr.text((10, 26), "green=GT  cyan=pred  red=miss/extra  labels: cell_id dn=normalized centre error (pitch units)",
            fill=(180, 190, 200), font=font(13))
    f1 = font(14)
    for idx, (dn, gid, pid, kind) in enumerate(rows):
        bb = gt.get(gid) if gid else pred.get(pid)
        if not bb:
            continue
        cx, cy = _center(bb)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        half = int(max(bw, bh) * 0.9)
        rx0, ry0 = max(0, int(cx - half)), max(0, int(cy - half))
        rx1, ry1 = min(img.width, int(cx + half)), min(img.height, int(cy + half))
        crop = img.crop((rx0, ry0, rx1, ry1)).convert("RGB")
        crop.thumbnail((cw - 6, chh - 6), Image.Resampling.LANCZOS)
        gx, gy = 5 + (idx % cols) * cw, banner_h + 5 + (idx // cols) * (chh + lh)
        sheet.paste(crop, (gx + 3, gy + lh + 3))
        od = ImageDraw.Draw(sheet)
        sx = crop.width / max(1, rx1 - rx0)
        sy = crop.height / max(1, ry1 - ry0)
        def _draw(bbx, color, width=2):
            if not bbx:
                return
            od.rectangle([gx + 3 + (bbx[0] - rx0) * sx, gy + lh + 3 + (bbx[1] - ry0) * sy,
                          gx + 3 + (bbx[2] - rx0) * sx, gy + lh + 3 + (bbx[3] - ry0) * sy], outline=color, width=width)
        if gid and gid in gt:
            _draw(gt[gid], (40, 230, 90), 2)
        if pid and pid in pred:
            _draw(pred[pid], (60, 220, 255), 2)
        if kind == "match":
            tag = f"{gid} dn={dn:.2f}"
            col = (40, 230, 90) if dn <= 0.15 else ((240, 200, 60) if dn <= 0.25 else (240, 90, 60))
        elif kind == "miss":
            tag = f"MISS {gid}"
            col = (240, 60, 60)
        else:
            tag = f"EXTRA {pid}"
            col = (240, 60, 60)
        dr.rectangle([gx, gy, gx + cw - 4, gy + lh - 2], fill=col)
        dr.text((gx + 4, gy + 6), tag[:30], font=f1, fill=(15, 15, 15))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=90)
    return str(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-file", default="", help="visual-adjudicated GT box json; empty = ink-tight auto GT (same-source caveat)")
    ap.add_argument("--pages", default="FS159,FS138")
    ap.add_argument("--boxers", default="grid,tight,grounding")
    ap.add_argument("--out-dir", default="/root/bagel_exp/grounding_eval")
    ap.add_argument("--sheet", action="store_true", help="render visual adjudication sheets")
    ap.add_argument("--max-sheet-cells", type=int, default=36)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    visual_gt = json.loads(Path(args.gt_file).read_text(encoding="utf-8"))["pages"] if args.gt_file else None
    summary = {}
    for page_id in [p.strip() for p in args.pages.split(",") if p.strip()]:
        pred_g, grid = get_pred_boxes(page_id, "grid")
        px, py = float(grid["stats"]["pitch_x"]), float(grid["stats"]["pitch_y"])
        ink = grid["materials"]["carved_ink"]
        ref = json.loads(Path(REFS[page_id]).read_text(encoding="utf-8"))
        blank_cells = {}
        for c in ref["cells"]:
            if not (2 <= int(c["column"]) <= 28):
                continue
            a = c.get("alignment") or {}
            gt_ch = a.get("source_character") or a.get("character") or ""
            if not gt_ch and not (c.get("visual_char") or ""):
                blank_cells[c["cell_id"]] = c["bbox_px"]
        if visual_gt is not None:
            gt_boxes = {k: [int(v) for v in bb] for k, bb in visual_gt[page_id]["cells"].items()}
            gt_source = "visual_adjudicated"
            # subset protocol: restrict predictions to boxes whose centre lies inside any sampled cell's lattice bbox
            # (with 6px tolerance), so Precision is computed on the same spatial sample as Recall.
            allow = []
            for n in visual_gt[page_id].get("notes", []):
                cb = n.get("cell_bbox")
                if cb:
                    allow.append(cb)
            def _restrict(pred_map):
                if not allow:
                    return pred_map
                out = {}
                for k, bb in pred_map.items():
                    cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
                    if any(cb[0] - 6 <= cx <= cb[2] + 6 and cb[1] - 6 <= cy <= cb[3] + 6 for cb in allow):
                        out[k] = bb
                return out
        else:
            # same-source auto GT: ink-tight boxes for GT-char cells
            tight, _ = get_pred_boxes(page_id, "tight")
            gt_ids = set()
            for c in ref["cells"]:
                if not (2 <= int(c["column"]) <= 28):
                    continue
                a = c.get("alignment") or {}
                if (a.get("source_character") or a.get("character") or ""):
                    gt_ids.add(c["cell_id"])
            gt_boxes = {k: v for k, v in tight.items() if k in gt_ids}
            gt_source = "ink_tight_auto(same-source)"
            _restrict = lambda pm: pm
        print(f"\n=== {page_id} gt={len(gt_boxes)} ({gt_source}) pitch=({px:.1f},{py:.1f}) ===", flush=True)
        page_res = {}
        for boxer in [b.strip() for b in args.boxers.split(",") if b.strip()]:
            if boxer == "grid":
                pred = pred_g
            elif boxer == "tight":
                pred, _ = get_pred_boxes(page_id, "tight")
            elif boxer in ("autohdr", "fusion"):
                pred, _ = get_pred_boxes(page_id, boxer)
            else:
                pred, _ = get_pred_boxes(page_id, "grounding")
            pred_eval = _restrict(pred)
            ev = evaluate_boxes(pred_eval, gt_boxes, px, py, ink=ink, blank_cells=blank_cells)
            pairs = ev.pop("_pairs")
            print(f"  {boxer:10s}: R={ev['recall']:.3f} P={ev['precision']:.3f} F1={ev['f1']:.3f} "
                  f"dn50={ev['dn_p50']} dn90={ev['dn_p90']} w.15={ev['within_0.15']:.3f} "
                  f"dup={ev['duplicate_rate']:.3f} wrong={ev['wrong_binding_rate']:.3f} "
                  f"iou={ev['iou_mean']} cov={ev['stroke_coverage']} size={ev['size_ratio_median']} "
                  f"blankFA={ev['blank_false_alarms']}", flush=True)
            page_res[boxer] = ev
            if args.sheet:
                ev_full = dict(ev)
                ev_full["_pairs"] = pairs
                sp = out_dir / f"{page_id}_{boxer}_audit.jpg"
                render_adjudication_sheet(page_id, pred_eval, gt_boxes, ev_full, sp,
                                          title=f"{page_id} [{boxer}]", max_cells=args.max_sheet_cells)
                print("   sheet ->", sp, flush=True)
        summary[page_id] = {"gt_source": gt_source, "n_gt": len(gt_boxes), "boxers": page_res}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE grounding eval ->", out_dir / "summary.json", flush=True)


if __name__ == "__main__":
    main()
