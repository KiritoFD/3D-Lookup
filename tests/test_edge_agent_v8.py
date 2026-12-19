"""Unit tests for Edge Agent v8 (scale-free geometry, zero-hardcode role gate, DP peak alignment, CV chalk gate)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from benchmarks.stele_joint_eval.edge_agent_v8 import (
    EdgeInkSegment,
    align_chars_to_peaks_dp,
    apply_discrete_shift_audit,
    audit_placed_edge_boxes_cv,
    box_center_err,
    box_iou,
    build_adaptive_m4_stele_mask,
    classify_edge_materials,
    classify_edge_role_v8,
    compute_page_stats,
    detect_edge_segments_v8,
    estimate_skew_angle,
    locate_grid_v8,
    render_dynamic_ruler_strip,
    render_edge_audit_sheet,
)


def _make_synthetic_rubbing(
    *,
    w: int = 900,
    h: int = 600,
    n_cols: int = 12,
    n_rows: int = 9,
    border: int = 36,
    colophon_rows: tuple[int, ...] = (3, 4, 5, 6),
    chalk_below: bool = True,
) -> tuple[Image.Image, list[list[int]]]:
    """Build a crisp synthetic stele rubbing with dark stone, white paper border, carved glyphs,
    and optional chalk damage below the leftmost colophon column. Returns (img, colophon_gt_boxes).
    """
    arr = np.full((h, w), 18, dtype=np.uint8)
    # Outer white paper border
    arr[:border, :] = 242
    arr[h - border:, :] = 242
    arr[:, :border] = 242
    arr[:, w - border:] = 242

    im = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(im)
    px = (w - 2 * border - 20) / n_cols
    py = (h - 2 * border - 20) / n_rows
    col_gt = []
    for ci in range(n_cols):
        cx = border + 10 + (ci + 0.5) * px
        is_left_colophon = ci == 0
        for ri in range(n_rows):
            cy = border + 10 + (ri + 0.5) * py
            if is_left_colophon and ri not in colophon_rows:
                if chalk_below and ri > max(colophon_rows):
                    draw.rectangle([cx - px * 0.42, cy - py * 0.45, cx + px * 0.42, cy + py * 0.45], fill=216)
                continue
            r = int(min(px, py) * (0.31 if is_left_colophon else 0.34))
            draw.rectangle([cx - r, cy - r, cx + r, cy + r], outline=228, width=4)
            draw.line([(cx - r, cy), (cx + r, cy)], fill=228, width=3)
            draw.line([(cx, cy - r), (cx, cy + r)], fill=228, width=3)
            if is_left_colophon:
                col_gt.append([int(cx - r), int(cy - r), int(cx + r), int(cy + r)])
    return im.convert("RGB"), col_gt


def test_role_classifier_zero_hardcode():
    fake_cells = [{"row": r, "bbox_px": [10, r * 50, 60, (r + 1) * 50]} for r in range(1, 18)]
    seg_small = EdgeInkSegment(1, [14, 150, 56, 420], 35.0, 36.0, 0.72, [], 3, 8, 0.4, True)
    seg_full = EdgeInkSegment(1, [10, 50, 60, 820], 35.0, 50.0, 1.0, [], 1, 17, 0.5, True)

    # 1. Body-on-edge must NEVER be shrunk to colophon
    r_body = classify_edge_role_v8(
        fake_cells, is_outermost=True, aligned_ratio=0.82, segments=[seg_full],
        blind_role_hint="colophon", blind_text="願世尊加我威神", doc_title="佛說觀佛三昧海經", body_pitch_y=50.0,
    )
    assert r_body["role"] == "body_edge"

    # 2. Title match beats partial SW hijack
    r_title = classify_edge_role_v8(
        fake_cells, is_outermost=True, aligned_ratio=0.25, segments=[seg_full],
        blind_role_hint="body", blind_text="觀佛三昧海九", doc_title="佛說觀佛三昧海經", body_pitch_y=50.0,
    )
    assert r_title["role"] == "title"

    # 3. Colophon detected even on second-from-left (non-outermost) when small-font + lexicon match
    r_col2 = classify_edge_role_v8(
        fake_cells, is_outermost=False, aligned_ratio=0.0, segments=[seg_small],
        blind_role_hint="colophon", blind_text="施主陳國別駕", doc_title="佛說觀佛三昧海經", body_pitch_y=50.0,
    )
    assert r_col2["role"] == "colophon"

    # 4. Empty margin returns margin
    r_m = classify_edge_role_v8(
        fake_cells, is_outermost=True, aligned_ratio=0.0, segments=[],
        blind_role_hint="margin", blind_text="", doc_title="佛說觀佛三昧海經", body_pitch_y=50.0,
    )
    assert r_m["role"] == "margin"


def test_materials_chalk_gate_and_adaptive_m4_mask():
    im, col_gt = _make_synthetic_rubbing(chalk_below=True)
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    stats = compute_page_stats(gray, 66.0, 56.0)
    mats = classify_edge_materials(gray, stats)

    # White outer border must be classified as outer_paper
    assert mats["outer_paper"][5, 5]
    assert mats["outer_paper"][im.height - 5, im.width - 5]
    # Center interior stone must NOT be outer_paper
    assert not mats["outer_paper"][im.height // 2, im.width // 2]

    # Chalk gate keeps real glyphs and drops fake glyphs on bright flat chalk (inside row 7/8 chalk block)
    real_placed = [{"ch": "施", "bbox_px": col_gt[0]}, {"ch": "主", "bbox_px": col_gt[1]}]
    fake_chalk = [{"ch": "天", "bbox_px": [60, 495, 98, 530]}]
    kept, dropped = audit_placed_edge_boxes_cv(real_placed + fake_chalk, gray, mats, stats, "colophon")
    assert [p["ch"] for p in kept] == ["施", "主"]
    assert len(dropped) == 1 and dropped[0]["drop_reason"] == "on_chalk_damage"

    # Interior chalk-gate protection: weathered glyph sandwiched between two valid chars must NOT be dropped!
    gray_mid = gray.copy()
    g0, g2 = col_gt[0], col_gt[2]
    gray_mid[col_gt[1][1]:col_gt[1][3], col_gt[1][0]:col_gt[1][2]] = 216
    mats_mid = classify_edge_materials(gray_mid, stats)
    kept_int, drop_int = audit_placed_edge_boxes_cv(
        [
            {"ch": "施", "bbox_px": g0},
            {"ch": "主", "bbox_px": col_gt[1]},
            {"ch": "陳", "bbox_px": g2},
        ],
        gray_mid, mats_mid, stats, "colophon",
    )
    assert [p["ch"] for p in kept_int] == ["施", "主", "陳"]
    assert kept_int[1].get("interior_protected") is True
    assert len(drop_int) == 0

    # Adaptive M4_stele preserves white paper border pixel (0) while allowing interior edge column (255)
    base = Image.fromarray(np.zeros((im.height, im.width), dtype=np.uint8), mode="L")
    m = build_adaptive_m4_stele_mask(im, base, [[0, 0, 120, im.height]], pitch=56.0)
    assert m is not None
    ma = np.asarray(m)
    assert ma[10, 10] == 0
    assert ma[col_gt[0][1] + 5, col_gt[0][0] + 5] > 180


def test_dp_peak_alignment_and_ruler_and_audit(tmp_path):
    im, col_gt = _make_synthetic_rubbing(chalk_below=True)
    p = tmp_path / "synth.png"
    im.save(p)
    g8 = locate_grid_v8(p, elastic_x=True, elastic_y_strip=False, refine_col_tilt=False)
    assert g8["meta"]["n_columns"] >= 10 and g8["meta"]["n_rows"] >= 7

    gray = np.asarray(im.convert("L"), dtype=np.float32)
    stats, mats = g8["stats"], g8["materials"]
    sy0 = col_gt[0][1] - 12
    sy1 = col_gt[-1][3] + 12
    sx0 = col_gt[0][0] - 10
    sx1 = col_gt[0][2] + 10
    placed = align_chars_to_peaks_dp(
        gray, mats, stats,
        [{"ch": ch} for ch in "施主陳國"],
        sy0, sy1, sx0, sx1,
    )
    assert len(placed) == 4
    errs = [box_center_err(a["bbox_px"], b) for a, b in zip(placed, col_gt)]
    ious = [box_iou(a["bbox_px"], b) for a, b in zip(placed, col_gt)]
    assert max(errs) < 6.0
    assert min(ious) > 0.45

    # Ruler strip works for arbitrary non-17 row counts
    mc = g8["meta"]["n_columns"]
    c_left = [c for c in g8["cells"] if c["column"] == mc]
    segs = detect_edge_segments_v8(gray, c_left, stats, mats)
    ruler = render_dynamic_ruler_strip(im, c_left, stats, segs, zoom=1.5)
    assert ruler.width > 100 and ruler.height > 200

    # Audit contact sheet + bounded discrete shift safety
    sheet = render_edge_audit_sheet(im, placed, zoom=2.0)
    assert sheet.width > 200 and sheet.height > 200
    updated, actions = apply_discrete_shift_audit(
        placed,
        [{"id": 1, "status": "shifted", "dx_q": 0, "dy_q": 0}, {"id": 2, "status": "wrong_char", "alt_char": "王"}],
        gray, mats, stats, role="colophon",
    )
    assert len(updated) == 4
    assert updated[1]["audit_alt_char"] == "王"


def test_skew_estimator_recovers_tilt():
    im, _ = _make_synthetic_rubbing(chalk_below=False)
    rot = im.rotate(1.8, resample=Image.Resampling.BICUBIC, fillcolor=(242, 242, 242))
    ang, gain = estimate_skew_angle(np.asarray(rot.convert("L"), dtype=np.float32))
    assert abs(ang - (-1.8)) < 0.6 and gain > 1.05


def test_agent_zoom_and_discrete_box_adjust():
    from benchmarks.stele_joint_eval.agent_grid_tools import apply_box_adjust_discrete, zoom_region_view

    im, col_gt = _make_synthetic_rubbing(chalk_below=True)
    # 1. Local magnification tool produces side-by-side raw + enhanced zoomed strip
    z_img, crop_bb = zoom_region_view(im, col_gt[0], zoom=3.0, pad_ratio=0.75, show_box=True, label="tail")
    assert z_img.width > 200 and z_img.height > 150
    assert crop_bb[0] <= col_gt[0][0] and crop_bb[1] <= col_gt[0][1]

    # 2. Discrete single-glyph box adjustment shifts/resizes safely within bounds
    bb = [100, 100, 150, 150]
    nb = apply_box_adjust_discrete(bb, im.size, dx_q=1, dy_q=-1, dw_q=1, dh_q=-1, pitch_x=58.0, pitch_y=54.0)
    assert (nb[0] + nb[2]) > (bb[0] + bb[2])  # shifted right
    assert (nb[1] + nb[3]) < (bb[1] + bb[3])  # shifted up
    assert (nb[2] - nb[0]) > (bb[2] - bb[0])  # widened
    assert (nb[3] - nb[1]) < (bb[3] - bb[1])  # narrowed vertically
    # Extreme clamped input never leaves image bounds
    edge_b = apply_box_adjust_discrete([0, 0, 20, 20], (200, 200), dx_q=-2, dy_q=-2, dw_q=-1, dh_q=-1)
    assert edge_b[0] >= 0 and edge_b[1] >= 0 and edge_b[2] <= 200 and edge_b[3] <= 200
