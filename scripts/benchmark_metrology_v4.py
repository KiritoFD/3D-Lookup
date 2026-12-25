"""Controlled multi-geometry physics benchmark: Legacy v3 vs Naive Wide-Closing vs Metrology v4.

Tests four orthogonal physical regimes:
  1. W3Dge-scale wide impressed wedge (3.6 mm wide, 0.72 mm deep) on a curved dome (before vs after).
  2. Multi-width V-grooves (w in {0.40, 0.60, 1.20, 2.40, 4.00} mm) on curved stone (scale invariance).
  3. Uncarved negative controls (0.45 mm dome, 0.35 mm saddle, tilted rough stone +-0.035 mm noise).
  4. Analytical Nyquist coarse-mesh sweep (s_local in {0.15..1.80} mm vs w_min = 0.60 mm).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stele3d.geometry import local_relief, surface_base
from stele3d.hypothesis_verify import verify_candidate_glyph
from stele3d.metrology import verify_relief_v4


def _grid(h: int = 180, w: int = 280, pitch: float = 0.05):
    yy, xx = np.indices((h, w), dtype=np.float64)
    return (xx - w / 2.0) * pitch, (yy - h / 2.0) * pitch


def _curved_dome(x: np.ndarray, y: np.ndarray, amp: float = 0.35) -> np.ndarray:
    rx = x / max(1e-9, np.max(np.abs(x)))
    ry = y / max(1e-9, np.max(np.abs(y)))
    return amp * (1.0 - 0.65 * rx * rx - 0.55 * ry * ry) + 0.010 * x - 0.008 * y


def _curved_saddle(x: np.ndarray, y: np.ndarray, amp: float = 0.35) -> np.ndarray:
    rx = x / max(1e-9, np.max(np.abs(x)))
    ry = y / max(1e-9, np.max(np.abs(y)))
    return amp * (0.55 * rx * rx - 0.55 * ry * ry) + 0.008 * x


def _add_wedge(z: np.ndarray, x: np.ndarray, y: np.ndarray, depth: float = 0.72):
    u = (x + 3.0) / 6.0
    in_x = (u >= 0.0) & (u <= 1.0)
    half_w = np.clip(1.8 * (1.0 - 0.85 * u), 0.2, 1.8)
    dist_y = np.abs(y) / half_w
    mask = in_x & (dist_y <= 1.0)
    profile = np.clip(1.0 - dist_y, 0.0, 1.0) * np.clip(1.0 - 0.55 * u, 0.2, 1.0)
    out = z.copy()
    out[mask] -= depth * profile[mask]
    return out, mask


def _add_v_groove(z: np.ndarray, x: np.ndarray, y: np.ndarray, width_mm: float, depth_mm: float, length_mm: float = 5.0):
    in_y = np.abs(y) <= length_mm / 2.0
    half_w = width_mm / 2.0
    in_x = np.abs(x) <= half_w
    mask = in_x & in_y
    profile = np.clip(1.0 - np.abs(x) / half_w, 0.0, 1.0)
    out = z.copy()
    out[mask] -= depth_mm * profile[mask]
    return out, mask


def _run_three_methods(z_mm: np.ndarray, cand: np.ndarray, pitch: float, thr: float = 0.15):
    hit = np.ones_like(cand, dtype=bool)
    # 1. Legacy v3 (plane + 5x5 closing)
    rel_leg = np.maximum(0.0, local_relief(z_mm, surface_base(z_mm)))
    r_leg = verify_candidate_glyph(
        rel_leg, hit, cand, abraded_mask=np.zeros_like(hit),
        stroke_threshold=thr, positive_depth=True, registration_radius=1, scales=(1.0,), tolerance_px=1,
    )
    # 2. Naive wide closing (plane + 4.0 mm closing)
    res_plane = z_mm - surface_base(z_mm)
    n_wide = round(4.0 / pitch) | 1
    upper_w = gaussian_filter(grey_closing(res_plane, size=(n_wide, n_wide), mode="nearest"), sigma=max(1.0, n_wide / 4.0), mode="nearest")
    rel_wide = np.maximum(0.0, upper_w - res_plane)
    r_wide = verify_candidate_glyph(
        rel_wide, hit, cand, abraded_mask=np.zeros_like(hit),
        stroke_threshold=thr, positive_depth=True, registration_radius=1, scales=(1.0,), tolerance_px=1,
    )
    # 3. Metrology v4 (quadratic + dual-wall slope)
    r_v4 = verify_relief_v4(
        z_mm, hit, cand, pitch_mm=(pitch, pitch), threshold_mm=thr,
        registration_radius=1, scales=(1.0,), tolerance_px=1,
    )
    return {
        "legacy_v3": {"carved_px": int((rel_leg >= thr).sum()), "verdict": r_leg["verdict"], "recall": r_leg["residue_recall"], "conflict": r_leg["intact_stone_conflict"]},
        "naive_4mm_closing": {"carved_px": int((rel_wide >= thr).sum()), "verdict": r_wide["verdict"], "recall": r_wide["residue_recall"], "conflict": r_wide["intact_stone_conflict"]},
        "metrology_v4": {"carved_px": r_v4["surface_metrology"]["confirmed_pixels"], "verdict": r_v4["verdict"], "recall": r_v4["residue_recall"], "conflict": r_v4["intact_stone_conflict"], "wall_slope_p90": r_v4["surface_metrology"]["max_confirmed_wall_slope_p90"]},
    }


def main() -> None:
    pitch = 0.05
    x, y = _grid(180, 280, pitch)
    total_px = x.size

    # 1. W3Dge-scale curved wedge before vs after
    z_before = _curved_dome(x, y, amp=0.35)
    z_after, wedge_mask = _add_wedge(z_before, x, y, depth=0.72)
    true_deep_px = int(((z_before - z_after) >= 0.15).sum())
    wedge_before = _run_three_methods(z_before, wedge_mask, pitch)
    wedge_after = _run_three_methods(z_after, wedge_mask, pitch)
    for m in wedge_after.values():
        m["deep_basin_recovery"] = round(m["carved_px"] / max(1, true_deep_px), 4)
    for m in wedge_before.values():
        m["fp_rate"] = round(m["carved_px"] / total_px, 5)

    # 2. Multi-width V-grooves on curved dome (scale invariance)
    multi_width = []
    for w_mm, d_mm in [(0.40, 0.25), (0.60, 0.30), (1.20, 0.35), (2.40, 0.50), (4.00, 0.65)]:
        z_g, g_mask = _add_v_groove(z_before, x, y, width_mm=w_mm, depth_mm=d_mm)
        td = int(((z_before - z_g) >= 0.15).sum())
        res = _run_three_methods(z_g, g_mask, pitch)
        for m in res.values():
            m["deep_basin_recovery"] = round(m["carved_px"] / max(1, td), 4)
        multi_width.append({"width_mm": w_mm, "depth_mm": d_mm, "true_deep_px": td, **res})

    # 3. Uncarved negative controls (dome, saddle, tilted rough stone)
    rng = np.random.default_rng(42)
    neg_controls = {}
    for name, z_neg in [
        ("dome_0.45mm", _curved_dome(x, y, amp=0.45)),
        ("saddle_0.35mm", _curved_saddle(x, y, amp=0.35)),
        ("dome_plus_rough_noise_0.035mm", _curved_dome(x, y, amp=0.35) + rng.normal(0.0, 0.035, size=x.shape)),
    ]:
        res = _run_three_methods(z_neg, wedge_mask, pitch)
        for m in res.values():
            m["fp_rate"] = round(m["carved_px"] / total_px, 5)
        neg_controls[name] = res

    # 4. Nyquist coarse-mesh sweep against w_min = 0.60 mm
    cand_bar = (np.abs(x) <= 0.30) & (np.abs(y) <= 1.50)
    hit = np.ones_like(cand_bar, dtype=bool)
    nyquist_sweep = []
    for s_mm in (0.15, 0.30, 0.60, 0.80, 0.90, 1.20, 1.80):
        s_map = np.full_like(z_before, s_mm)
        r = verify_relief_v4(
            z_before, hit, cand_bar, pitch_mm=(pitch, pitch), threshold_mm=0.15,
            s_local_mm=s_map, min_stroke_width_mm=0.60, max_p_miss=0.25,
        )
        nyquist_sweep.append({
            "s_local_mm": s_mm,
            "p_miss": r["nyquist"]["mean_p_miss"],
            "unresolved_frac": r["nyquist"]["unresolved_fraction"],
            "verdict": r["verdict"],
        })

    out = {
        "pitch_mm": pitch,
        "total_px": total_px,
        "wedge_true_deep_px": true_deep_px,
        "wedge_before": wedge_before,
        "wedge_after": wedge_after,
        "multi_width_grooves": multi_width,
        "negative_controls": neg_controls,
        "nyquist_sweep_w060": nyquist_sweep,
    }
    out_path = Path("docs/02-physics-and-data/relief-metrology/metrology_v4_benchmark.json")
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
