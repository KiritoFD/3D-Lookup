"""Route B parameter search for build_character_grounding.

GT reference: ink-tight boxes per cell (percentile-trimmed carved-ink bbox inside
the lattice cell). Same-source caveat: fuse_w=1 anchors coincide with ink
centroids by construction, so centre error alone is not independent evidence;
the load-bearing metrics are stroke coverage at a given box size and the
coverage/size tradeoff. Baselines: cell boxes (A0) and raw ink-tight boxes (A1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/Test")
from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8  # noqa: E402
from benchmarks.stele_joint_eval.edge_agent_v9 import build_character_grounding  # noqa: E402


def tight_gt(cells, mats):
    ink = mats["carved_ink"]
    out = {}
    for c in cells:
        if not (2 <= int(c["column"]) <= 28):
            continue
        x0, y0, x1, y1 = [int(v) for v in c["bbox_px"]]
        sub = ink[y0:y1, x0:x1]
        ys, xs = np.where(sub)
        if len(xs) >= 8:
            out[c["cell_id"]] = [int(x0 + np.percentile(xs, 2)), int(y0 + np.percentile(ys, 2)),
                                 int(x0 + np.percentile(xs, 98)), int(y0 + np.percentile(ys, 98))]
        else:
            out[c["cell_id"]] = [x0, y0, x1, y1]
    return out


def evaluate(grounding, gt_tight, ink, pitch_x, pitch_y):
    dn, covs, ratios = [], [], []
    for g in grounding:
        tb = gt_tight.get(g["cell_id"])
        if tb is None:
            continue
        ax, ay = g["anchor_xy"]
        tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
        dn.append(float(np.hypot((ax - tcx) / pitch_x, (ay - tcy) / pitch_y)))
        gb = g["glyph_bbox"]
        # stroke coverage: ink pixels inside GT tight box that lie inside pred box
        sub = ink[tb[1]:tb[3], tb[0]:tb[2]]
        if sub.size and sub.any():
            ix0, iy0 = max(tb[0], gb[0]) - tb[0], max(tb[1], gb[1]) - tb[1]
            ix1, iy1 = min(tb[2], gb[2]) - tb[0], min(tb[3], gb[3]) - tb[1]
            covered = float(sub[max(0, iy0):max(0, iy1), max(0, ix0):max(0, ix1)].sum()) if ix1 > ix0 and iy1 > iy0 else 0.0
            covs.append(covered / max(1.0, float(sub.sum())))
        ratios.append(((gb[2] - gb[0]) * (gb[3] - gb[1])) / max(1.0, (tb[2] - tb[0]) * (tb[3] - tb[1])))
    dn = np.array(dn)
    return {
        "dn_median": round(float(np.median(dn)), 4),
        "dn_p90": round(float(np.percentile(dn, 90)), 4),
        "within_0.15": round(float((dn <= 0.15).mean()), 4) if len(dn) else 0.0,
        "within_0.25": round(float((dn <= 0.25).mean()), 4) if len(dn) else 0.0,
        "within_0.35": round(float((dn <= 0.35).mean()), 4) if len(dn) else 0.0,
        "stroke_coverage": round(float(np.mean(covs)), 4) if covs else 0.0,
        "size_ratio_median": round(float(np.median(ratios)), 3) if ratios else 0.0,
    }


def main():
    pages = {
        "FS159": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
        "FS138": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
    }
    results = {}
    for page_id, img_path in pages.items():
        grid = locate_grid_v8(img_path, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        cells, mats, stats = grid["cells"], grid["materials"], grid["stats"]
        px, py = float(stats["pitch_x"]), float(stats["pitch_y"])
        gt_tight = tight_gt(cells, mats)
        ink = mats["carved_ink"]
        print(f"\n=== {page_id} pitch=({px:.1f},{py:.1f}) gt_cells={len(gt_tight)} ===", flush=True)

        # baselines as grounding-like records
        base_cell = [{"cell_id": c["cell_id"], "anchor_xy": [0.5 * (c["bbox_px"][0] + c["bbox_px"][2]),
                                                              0.5 * (c["bbox_px"][1] + c["bbox_px"][3])],
                      "glyph_bbox": c["bbox_px"]} for c in cells if c["cell_id"] in gt_tight]
        print("A0 cell boxes :", evaluate(base_cell, gt_tight, ink, px, py), flush=True)
        base_tight = [{"cell_id": cid, "anchor_xy": [0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])],
                       "glyph_bbox": tb} for cid, tb in gt_tight.items()]
        print("A1 ink-tight  :", evaluate(base_tight, gt_tight, ink, px, py), flush=True)

        best = []
        for fuse_w in (0.0, 0.25, 0.5, 0.75, 1.0):
            for expand in (1.0, 1.1, 1.2, 1.35):
                for min_frac in (0.6, 0.8, 1.0):
                    gnd = build_character_grounding(cells, mats, stats, fuse_w=fuse_w,
                                                    expand=expand, min_frac=min_frac,
                                                    image_size=(ink.shape[1], ink.shape[0]))
                    ev = evaluate(gnd, gt_tight, ink, px, py)
                    best.append((fuse_w, expand, min_frac, ev))
        # rank by coverage then dn_median (coverage primary, size ratio secondary penalty)
        best_sorted = sorted(best, key=lambda t: (-(t[3]["stroke_coverage"] - 0.05 * abs(np.log(max(0.05, t[3]["size_ratio_median"])))) , t[3]["dn_median"]))
        print("top combos (coverage-penalized):")
        for fw, ex, mf, ev in best_sorted[:6]:
            print(f"  fuse={fw} expand={ex} minfrac={mf} -> {ev}", flush=True)
        print("default (0.5/1.1/0.8):", [ev for fw, ex, mf, ev in best if fw == 0.5 and ex == 1.1 and mf == 0.8][0], flush=True)
        results[page_id] = {"baselines": {"A0_cell": evaluate(base_cell, gt_tight, ink, px, py),
                                          "A1_tight": evaluate(base_tight, gt_tight, ink, px, py)},
                            "top": [{"fuse_w": fw, "expand": ex, "min_frac": mf, **ev} for fw, ex, mf, ev in best_sorted[:6]],
                            "default": [ev for fw, ex, mf, ev in best if fw == 0.5 and ex == 1.1 and mf == 0.8][0]}
    out = Path("/root/bagel_exp/center_search.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE ->", out, flush=True)


if __name__ == "__main__":
    main()
