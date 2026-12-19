"""CPU Benchmark & Visual Diagnostics for Edge Agent v8 vs v5 baseline.

Tests:
  1. Grid drift (rigid vs v5 elastic_x vs v8 2D elastic_x + elastic_y_strip + tilt) on FS159
     against exact human GT boxes (C27, C28, C29) from FS_12_159_2.txt!
  2. Multi-segment carved-ink detection & local pitch / x-shift on FS138 C29 (two-segment
     small font '施主陳國別駕' + '天慶元年' shifted +18px!), FS159 C29, FS159 C01, FS138 C01.
  3. 1D DP char-to-peak anchoring vs naive uniform row split (center_err_px & bbox_iou).
  4. Stress perturbations: 0.5x/1.5x scale invariance, synthetic ±24px left warp, ±1.5° tilt,
     14-row crop, harsh chalk blotch below C29, and synthetic 3D stele S5_00.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import locate_grid
from benchmarks.stele_joint_eval.edge_agent_v8 import (
    align_chars_to_peaks_dp,
    audit_placed_edge_boxes_cv,
    box_center_err,
    box_iou,
    classify_edge_materials,
    compute_page_stats,
    detect_edge_segments_v8,
    locate_grid_v8,
    render_dynamic_ruler_strip,
    render_edge_audit_sheet,
)


def parse_fs159_gt(txt_path: Path, size: tuple[int, int]) -> dict[str, list[dict[str, Any]]]:
    w, h = size
    raw = txt_path.read_text(encoding="utf-8").split("第1次修正")[0]
    pat = re.compile(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),([^<]+)<\|box_end\|>")
    out: dict[str, list[dict[str, Any]]] = {"C29": [], "C28": [], "C27": [], "C01": []}
    for m in pat.finditer(raw):
        x1, y1, x2, y2, ch = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5).strip()
        bb = [round(x1 * w / 1000), round(y1 * h / 1000), round(x2 * w / 1000), round(y2 * h / 1000)]
        item = {"ch": ch, "bbox_px": bb, "cx": 0.5 * (bb[0] + bb[2]), "cy": 0.5 * (bb[1] + bb[3])}
        if x1 < 60:
            out["C29"].append(item)
        elif 60 <= x1 < 95:
            out["C28"].append(item)
        elif 102 <= x1 < 132:
            out["C27"].append(item)
        elif x1 > 900:
            out["C01"].append(item)
    for k in out:
        out[k].sort(key=lambda d: d["cy"])
    return out


def eval_grid_on_gt(grid: dict[str, Any], gt_by_col: dict[str, list[dict[str, Any]]], col_map: dict[str, int]) -> dict[str, Any]:
    by_col: dict[int, list[dict[str, Any]]] = {}
    for c in grid["cells"]:
        by_col.setdefault(int(c["column"]), []).append(c)
    res: dict[str, Any] = {}
    all_dx, all_dy, all_e = [], [], []
    for cname, cid in col_map.items():
        c_list = by_col.get(cid, [])
        gts = gt_by_col.get(cname, [])
        if not c_list or not gts:
            continue
        dxs, dys, errs = [], [], []
        for g in gts:
            best = min(c_list, key=lambda c: math.hypot(0.5 * (c["bbox_px"][0] + c["bbox_px"][2]) - g["cx"], 0.5 * (c["bbox_px"][1] + c["bbox_px"][3]) - g["cy"]))
            bcx = 0.5 * (best["bbox_px"][0] + best["bbox_px"][2])
            bcy = 0.5 * (best["bbox_px"][1] + best["bbox_px"][3])
            dx, dy = bcx - g["cx"], bcy - g["cy"]
            dxs.append(dx)
            dys.append(dy)
            errs.append(math.hypot(dx, dy))
        res[cname] = {
            "n": len(gts),
            "mean_abs_dx": round(float(np.mean(np.abs(dxs))), 2),
            "mean_abs_dy": round(float(np.mean(np.abs(dys))), 2),
            "mean_err": round(float(np.mean(errs)), 2),
            "max_err": round(float(np.max(errs)), 2),
            "signed_dx": round(float(np.mean(dxs)), 2),
        }
        all_dx.extend(np.abs(dxs))
        all_dy.extend(np.abs(dys))
        all_e.extend(errs)
    res["overall"] = {
        "mean_abs_dx": round(float(np.mean(all_dx)), 2) if all_dx else 0.0,
        "mean_abs_dy": round(float(np.mean(all_dy)), 2) if all_dy else 0.0,
        "mean_err": round(float(np.mean(all_e)), 2) if all_e else 0.0,
        "max_err": round(float(np.max(all_e)), 2) if all_e else 0.0,
    }
    return res


def warp_left_edge(img: Image.Image, max_shift_px: float = 24.0) -> Image.Image:
    """Apply progressive leftward horizontal stretch simulating real rubbing perspective warp."""
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    out = np.empty_like(arr)
    xs = np.arange(w, dtype=np.float32)
    # Normalized distance from right edge: 0 at right, 1 at left
    t = (w - 1 - xs) / max(1.0, w - 1)
    # Smooth quadratic warp concentrated on left 35% of image
    src_x = np.clip(xs + max_shift_px * (t ** 2.4), 0, w - 1).astype(np.float32)
    x0 = np.floor(src_x).astype(np.int32)
    x1 = np.minimum(w - 1, x0 + 1)
    frac = (src_x - x0)[None, :, None] if arr.ndim == 3 else (src_x - x0)[None, :]
    out = arr[:, x0] * (1.0 - frac) + arr[:, x1] * frac
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def inject_chalk_below_c29(img: Image.Image, y_start: int, y_end: int, x_end: int) -> Image.Image:
    """Inject a harsh bright low-gradient chalk blotch below C29 colophon."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32).copy()
    rng = np.random.default_rng(42)
    patch = np.clip(225.0 + rng.normal(0, 6.0, size=(y_end - y_start, x_end, 1)), 195, 248)
    mask = np.zeros((arr.shape[0], arr.shape[1]), dtype=np.float32)
    mask[y_start:y_end, 20:x_end] = 1.0
    m_img = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=8))
    alpha = (np.asarray(m_img, dtype=np.float32) / 255.0)[:, :, None]
    arr[y_start:y_end, :x_end] = arr[y_start:y_end, :x_end] * (1 - alpha[y_start:y_end, :x_end]) + patch * alpha[y_start:y_end, :x_end]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def draw_segments_overlay(img: Image.Image, col_cells: list[dict[str, Any]], segs: list[Any], placed: list[dict[str, Any]] | None = None, gt: list[dict[str, Any]] | None = None) -> Image.Image:
    w, h = img.size
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - 36)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + 36)
    crop = img.crop((x0, 0, x1, h)).convert("RGB")
    raw = crop.copy()
    draw = ImageDraw.Draw(crop)
    for s in segs:
        bb = s.bbox_px
        draw.rectangle([bb[0] - x0, bb[1], bb[2] - x0, bb[3]], outline=(60, 200, 255), width=2)
        for pk in s.peaks:
            pb = pk.bbox_px
            draw.rectangle([pb[0] - x0, pb[1], pb[2] - x0, pb[3]], outline=(255, 220, 60), width=1)
    if placed:
        for p in placed:
            pb = p["bbox_px"]
            draw.rectangle([pb[0] - x0, pb[1], pb[2] - x0, pb[3]], outline=(40, 255, 130), width=2)
    if gt:
        for g in gt:
            gb = g["bbox_px"]
            draw.rectangle([gb[0] - x0, gb[1], gb[2] - x0, gb[3]], outline=(255, 70, 70), width=2)
    comb = Image.new("RGB", (raw.width * 2 + 12, h), (24, 24, 28))
    comb.paste(raw, (0, 0))
    comb.paste(crop, (raw.width + 12, 0))
    return comb


def run_benchmark(lab_dir: Path) -> dict[str, Any]:
    fs159_path = lab_dir / "FS_12_159_2.jpg"
    fs138_path = lab_dir / "FS_12_138_2.jpg"
    fs159_txt = lab_dir / "FS_12_159_2.txt"
    out_dir = lab_dir / "bench_out"
    out_dir.mkdir(exist_ok=True)

    im159 = Image.open(fs159_path).convert("RGB")
    im138 = Image.open(fs138_path).convert("RGB")
    gt159 = parse_fs159_gt(fs159_txt, im159.size)
    col_map = {"C29": 29, "C28": 28, "C27": 27}

    report: dict[str, Any] = {}

    # 1. Grid comparison on FS159
    g_rig = locate_grid(fs159_path, elastic_snap=False)
    g_v5e = locate_grid(fs159_path, elastic_snap=True)
    g_v8 = locate_grid_v8(fs159_path, deskew=False, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
    report["fs159_grid"] = {
        "rigid": eval_grid_on_gt(g_rig, gt159, col_map),
        "v5_elastic_x": eval_grid_on_gt(g_v5e, gt159, col_map),
        "v8_2d_elastic": eval_grid_on_gt(g_v8, gt159, col_map),
        "v8_meta_edge": {
            "y_shifts_edge_px": g_v8["meta"]["y_shifts_edge_px"],
            "skew_deg": g_v8["meta"]["skew_deg_est"],
            "col_shifts_left4": {k: g_v8["meta"]["col_shifts_px"].get(k, 0.0) for k in (29, 28, 27, 26)},
        },
    }
    print("=== 1. FS159 GRID ACCURACY (px error vs human GT) ===")
    for k in ("rigid", "v5_elastic_x", "v8_2d_elastic"):
        r = report["fs159_grid"][k]
        print(f"  {k:15s}: overall dx={r['overall']['mean_abs_dx']:5.2f} dy={r['overall']['mean_abs_dy']:5.2f} err={r['overall']['mean_err']:5.2f} max={r['overall']['max_err']:5.2f} | C29 dx={r['C29']['signed_dx']:+6.2f} | C27 dy={r['C27']['mean_abs_dy']:5.2f}")

    # 2. FS159 C29 anchoring: uniform (old demo R07-R12) vs v8 1D DP char-to-peak!
    gray159 = np.asarray(im159.convert("L"), dtype=np.float32)
    stats159, mats159 = g_v8["stats"], g_v8["materials"]
    c29_159 = [c for c in g_v8["cells"] if c["column"] == 29]
    c01_159 = [c for c in g_v8["cells"] if c["column"] == 1]
    segs_c29_159 = detect_edge_segments_v8(gray159, c29_159, stats159, mats159)
    segs_c01_159 = detect_edge_segments_v8(gray159, c01_159, stats159, mats159)
    print("\n=== 2. FS159 EDGE SEGMENTS (CV scale-free) ===")
    print("  C29 segs:", [(s.seg_id, s.bbox_px, f"x={s.x_center}", f"p={s.local_pitch_y}", f"sc={s.font_scale}", f"n_pk={len(s.peaks)}", f"R{s.start_row:02d}..R{s.end_row:02d}") for s in segs_c29_159])
    print("  C01 segs:", [(s.seg_id, s.bbox_px, f"x={s.x_center}", f"p={s.local_pitch_y}", f"sc={s.font_scale}", f"n_pk={len(s.peaks)}", f"R{s.start_row:02d}..R{s.end_row:02d}") for s in segs_c01_159])

    # Place '施主陳國別駕' with v8 DP inside main detected segment (or R07..R12 row band)
    chars_c29 = [{"ch": ch, "tier": "ooc_ocr_confirmed"} for ch in "施主陳國別駕"]
    # Compare old live demo #80b2bcc57d hard boxes vs v8 DP!
    old_demo_c29 = [[85, 370, 131, 416], [85, 423, 131, 469], [85, 477, 131, 523], [85, 530, 131, 576], [85, 584, 131, 630], [85, 637, 131, 683]]
    old_errs = [box_center_err(a, g["bbox_px"]) for a, g in zip(old_demo_c29, gt159["C29"])]
    old_ious = [box_iou(a, g["bbox_px"]) for a, g in zip(old_demo_c29, gt159["C29"])]

    # v8 DP using detected segment bounds directly (NO manual row tuning!)
    main_seg = max(segs_c29_159, key=lambda s: s.bbox_px[3] - s.bbox_px[1])
    placed_v8_seg = align_chars_to_peaks_dp(
        gray159, mats159, stats159, chars_c29,
        main_seg.bbox_px[1], main_seg.bbox_px[3], main_seg.bbox_px[0] - 8, main_seg.bbox_px[2] + 8,
        local_pitch_y=main_seg.local_pitch_y, x_center_hint=main_seg.x_center,
    )
    v8_errs = [box_center_err(p["bbox_px"], g["bbox_px"]) for p, g in zip(placed_v8_seg, gt159["C29"])]
    v8_ious = [box_iou(p["bbox_px"], g["bbox_px"]) for p, g in zip(placed_v8_seg, gt159["C29"])]
    # Also test R07..R12 row span + v8 DP (exact comparison with gutter-tick output)
    rmap159 = {int(c["row"]): c for c in c29_159}
    placed_v8_row = align_chars_to_peaks_dp(
        gray159, mats159, stats159, chars_c29,
        rmap159[7]["bbox_px"][1], rmap159[12]["bbox_px"][3],
        min(c["bbox_px"][0] for c in c29_159) - 10, max(c["bbox_px"][2] for c in c29_159) + 10,
    )
    v8r_errs = [box_center_err(p["bbox_px"], g["bbox_px"]) for p, g in zip(placed_v8_row, gt159["C29"])]
    v8r_ious = [box_iou(p["bbox_px"], g["bbox_px"]) for p, g in zip(placed_v8_row, gt159["C29"])]
    kept_c29, drop_c29 = audit_placed_edge_boxes_cv(placed_v8_seg, gray159, mats159, stats159, "colophon")
    report["fs159_c29"] = {
        "old_demo_80b2": {"mean_err": round(float(np.mean(old_errs)), 2), "max_err": round(float(np.max(old_errs)), 2), "mean_iou": round(float(np.mean(old_ious)), 4)},
        "v8_dp_seg": {"mean_err": round(float(np.mean(v8_errs)), 2), "max_err": round(float(np.max(v8_errs)), 2), "mean_iou": round(float(np.mean(v8_ious)), 4), "dropped": len(drop_c29)},
        "v8_dp_row7_12": {"mean_err": round(float(np.mean(v8r_errs)), 2), "max_err": round(float(np.max(v8r_errs)), 2), "mean_iou": round(float(np.mean(v8r_ious)), 4)},
    }
    print("\n=== 3. FS159 C29 PLACEMENT vs EXACT HUMAN GT ===")
    for k, v in report["fs159_c29"].items():
        print(f"  {k:16s}: mean_err={v['mean_err']:5.2f}px  max_err={v['max_err']:5.2f}px  mean_iou={v['mean_iou']:.4f}")
    draw_segments_overlay(im159, c29_159, segs_c29_159, placed_v8_seg, gt159["C29"]).save(out_dir / "fs159_c29_v8.png")
    draw_segments_overlay(im159, c01_159, segs_c01_159).save(out_dir / "fs159_c01_v8.png")
    render_dynamic_ruler_strip(im159, c29_159, stats159, segs_c29_159).save(out_dir / "fs159_c29_ruler_v8.png")
    render_edge_audit_sheet(im159, placed_v8_seg).save(out_dir / "fs159_c29_audit_sheet.png")

    # 3. FS138 C29 (2-segment small font!) & C01
    g138 = locate_grid_v8(fs138_path, deskew=False, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
    gray138 = np.asarray(im138.convert("L"), dtype=np.float32)
    c29_138 = [c for c in g138["cells"] if c["column"] == 29]
    c01_138 = [c for c in g138["cells"] if c["column"] == 1]
    segs_c29_138 = detect_edge_segments_v8(gray138, c29_138, g138["stats"], g138["materials"])
    segs_c01_138 = detect_edge_segments_v8(gray138, c01_138, g138["stats"], g138["materials"])
    print("\n=== 4. FS138 EDGE SEGMENTS (testing 2-seg x-shift & small font!) ===")
    print("  C29 segs:", [(s.seg_id, s.bbox_px, f"x={s.x_center}", f"p={s.local_pitch_y}", f"sc={s.font_scale}", f"n_pk={len(s.peaks)}", f"R{s.start_row:02d}..R{s.end_row:02d}") for s in segs_c29_138])
    print("  C01 segs:", [(s.seg_id, s.bbox_px, f"x={s.x_center}", f"p={s.local_pitch_y}", f"sc={s.font_scale}", f"n_pk={len(s.peaks)}", f"R{s.start_row:02d}..R{s.end_row:02d}") for s in segs_c01_138])
    placed_138 = []
    if len(segs_c29_138) >= 2:
        placed_138.extend(align_chars_to_peaks_dp(
            gray138, g138["materials"], g138["stats"], [{"ch": ch} for ch in "施主陳國別駕"],
            segs_c29_138[0].bbox_px[1], segs_c29_138[0].bbox_px[3], segs_c29_138[0].bbox_px[0] - 8, segs_c29_138[0].bbox_px[2] + 8,
            local_pitch_y=segs_c29_138[0].local_pitch_y, x_center_hint=segs_c29_138[0].x_center,
        ))
        placed_138.extend(align_chars_to_peaks_dp(
            gray138, g138["materials"], g138["stats"], [{"ch": ch} for ch in "天慶元年"],
            segs_c29_138[1].bbox_px[1], segs_c29_138[1].bbox_px[3], segs_c29_138[1].bbox_px[0] - 8, segs_c29_138[1].bbox_px[2] + 8,
            local_pitch_y=segs_c29_138[1].local_pitch_y, x_center_hint=segs_c29_138[1].x_center,
        ))
    draw_segments_overlay(im138, c29_138, segs_c29_138, placed_138).save(out_dir / "fs138_c29_v8.png")
    draw_segments_overlay(im138, c01_138, segs_c01_138).save(out_dir / "fs138_c01_v8.png")
    render_dynamic_ruler_strip(im138, c29_138, g138["stats"], segs_c29_138).save(out_dir / "fs138_c29_ruler_v8.png")
    report["fs138_c29_segs"] = [
        {"seg_id": s.seg_id, "x_center": s.x_center, "local_pitch_y": s.local_pitch_y, "font_scale": s.font_scale, "rows": [s.start_row, s.end_row], "n_peaks": len(s.peaks)}
        for s in segs_c29_138
    ]

    # 4. Stress Tests: Scale 0.5x/1.5x, Rotation ±1.5°, 14-row crop, Extra chalk, Warped FS138, S5_00
    print("\n=== 5. MULTI-PERTURBATION STRESS TESTS ===")
    stress: dict[str, Any] = {}
    for label, im_t in [
        ("fs159_scale_0.5x", im159.resize((im159.width // 2, im159.height // 2), Image.Resampling.LANCZOS)),
        ("fs159_scale_1.5x", im159.resize((int(im159.width * 1.5), int(im159.height * 1.5)), Image.Resampling.LANCZOS)),
        ("fs159_rot_p1.5", im159.rotate(1.5, resample=Image.Resampling.BICUBIC, fillcolor=(245, 245, 245))),
        ("fs159_crop_14r", im159.crop((0, 0, im159.width, int(im159.height * 0.82)))),
        ("fs159_chalk_c29", inject_chalk_below_c29(im159, 710, 960, 145)),
        ("fs138_warp_24px", warp_left_edge(im138, 24.0)),
    ]:
        tmp = out_dir / f"{label}.jpg"
        im_t.save(tmp, quality=92)
        gt_d = locate_grid_v8(tmp, deskew=("rot" in label), elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        mc = gt_d["meta"]["n_columns"]
        c_left = [c for c in gt_d["cells"] if c["column"] == mc]
        s_left = detect_edge_segments_v8(np.asarray(Image.open(tmp).convert("L"), dtype=np.float32), c_left, gt_d["stats"], gt_d["materials"])
        stress[label] = {
            "grid": f"{gt_d['meta']['n_columns']}x{gt_d['meta']['n_rows']}",
            "pitch": [gt_d["meta"]["pitch_x"], gt_d["meta"]["pitch_y"]],
            "deskew_deg": gt_d["meta"]["deskew_applied_deg"],
            "n_left_segs": len(s_left),
            "left_seg_rows": [[s.start_row, s.end_row] for s in s_left],
            "left_shifts_px": {k: gt_d["meta"]["col_shifts_px"].get(k, 0.0) for k in range(max(1, mc - 3), mc + 1)},
        }
        print(f"  {label:18s}: grid={stress[label]['grid']:6s} deskew={stress[label]['deskew_deg']:+5.2f}deg segs={stress[label]['n_left_segs']} rows={stress[label]['left_seg_rows']} shifts={stress[label]['left_shifts_px']}")
    report["stress"] = stress

    # 5. Synthetic S5_00 check
    s5_path = lab_dir / "synth" / "S5_00.png"
    if s5_path.exists():
        g_s5 = locate_grid_v8(s5_path, deskew=False, elastic_x=True, elastic_y_strip=False, refine_col_tilt=False)
        report["s5_00"] = {"grid": f"{g_s5['meta']['n_columns']}x{g_s5['meta']['n_rows']}", "pitch": [g_s5["meta"]["pitch_x"], g_s5["meta"]["pitch_y"]]}
        print(f"  {'S5_00 (synth)':18s}: grid={report['s5_00']['grid']} pitch={report['s5_00']['pitch']}")

    # 6. Verify FS159 chalk rejection gate on fake hallucinated chalk box
    fake_chalk = [{"ch": "天", "bbox_px": [75, 760, 125, 810]}, {"ch": "慶", "bbox_px": [75, 820, 125, 870]}]
    kept_f, drop_f = audit_placed_edge_boxes_cv(fake_chalk, gray159, mats159, stats159, "colophon")
    report["chalk_gate_test"] = {"kept": len(kept_f), "dropped": len(drop_f), "reasons": [d["drop_reason"] for d in drop_f]}
    print(f"\n=== 6. CHALK REJECTION GATE (injected fake glyphs on FS159 C29 chalk) ===")
    print(f"  kept={len(kept_f)} dropped={len(drop_f)} reasons={report['chalk_gate_test']['reasons']}")

    (out_dir / "bench_v8_cpu.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    default_lab = Path(r"C:\Users\xy\.t3\userdata\providers\antigravity\ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32\antigravity-acp\brain\e1f82792-9536-43bc-96f7-8d295e0c7319\scratch\edge_lab")
    run_benchmark(Path(sys.argv[1]) if len(sys.argv) > 1 else default_lab)
