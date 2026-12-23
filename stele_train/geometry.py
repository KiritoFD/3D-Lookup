"""CPU-only verified V3 fracture-floor geometry with fixed SimKai SW=1 glyphs.

Replaces the ad-hoc V6.1 toy geometry with the verified `simulator_v3.py` recipe:
  - Fixed SimKai SW=1 plates from `KaiBank` (zero font mixing, zero proxy distortion, zero glyph warp).
  - Verified V3 carving profile: `cut = (0.27 + 0.83 * (1 - exp(-dist / (1.8 * s)))) * g * clip(...)`.
  - Subtle organic stone base texture (no harsh periodic sine stripes).
  - 12 glyph-anchored spatial damage modes (corner, opposite_corners, edge, half_cliff,
    spot, center, multi_spot, diagonal, strip, ring, neighbor_gap, uniform).
  - Multi-family V3 fracture floors (`mixed_soft`, `spectral`, `islands`, `mixed`) + real-stele PSD.
  - Brittle 1-2px jagged fractures with optional hairline secondary branches.
  - STRICT invariant: ZERO material removal outside the damage zone/cracks (no `max(env, 0.08)`!).
"""
from __future__ import annotations

import math
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit

from benchmarks.stele_joint_eval.degradation_sim.simulator_v3 import (
    _cells_field,
    _clip01,
    _crack_field,
    _field,
    _island_field,
    _norm,
    _rotated_anis,
    _smooth_mask,
    _softstep,
    _spectral_field,
    load_or_build_psd,
    sample_v3_recipe,
)

from .common import SEED, VERSION, parent, streams

cv2.setNumThreads(1)

PSD_CACHE_PATHS = (
    Path("/root/bagel_exp/stele_degradation_sim/v3_eval/reference_samples.npz"),
)
MODES = ("clean", "ink_only", "shallow", "spall", "crack", "composite")
MODE_TO_V3 = {
    "clean": ("none", "intact"),
    "ink_only": ("medium", "A"),
    "shallow": ("light", "B"),
    "spall": ("medium", "C"),
    "crack": ("light", "D"),
    "composite": ("severe", "E"),
}
# Downstream target is damaged glyphs: 90% 3D stone damage (42% severe/extreme),
# compensating for real `severe` being capped at 7% under <=3x oversampling.
# Keeps 4% clean + 6% ink_only as anti-hallucination guardrails.
TIER_PROBS = (
    ("none", "intact", 0.04),
    ("light", "A", 0.03),
    ("medium", "A", 0.03),
    ("micro", "B", 0.04),
    ("light", "B", 0.05),
    ("medium", "B", 0.06),
    ("light", "C", 0.05),
    ("medium", "C", 0.12),
    ("severe", "C", 0.14),
    ("extreme", "C", 0.10),
    ("light", "D", 0.04),
    ("medium", "D", 0.06),
    ("medium", "E", 0.06),
    ("severe", "E", 0.10),
    ("extreme", "E", 0.08),
)
CG = {
    "radius": (0.15, 2.0),
    "aspect": (1.0, 4.0),
    "cluster": (0.0, 1.0),
    "coarse": (0.2, 1.0),
    "fine": (0.005, 0.15),
    "fragment": (0.0, 1.0),
}
LOCKED = {
    "depth": (0.0, 2.5),
    "rough": (0.0, 1.2),
    "retreat": (0.0, 0.18),
    "crack_gain": (0.0, 2.5),
    "base_gain": (0.0, 2.0),
}


@lru_cache(maxsize=1)
def get_verified_psd() -> tuple[np.ndarray, np.ndarray]:
    for p in PSD_CACHE_PATHS:
        if p.exists():
            return load_or_build_psd(npz_path=p)
    return load_or_build_psd(npz_path=None)


def _spatial_bias_v3(
    N: int,
    xy: tuple[int, int],
    crop_size: int,
    center: tuple[float, float],
    neighbors: list[tuple[float, float]],
    loc_mode: str,
    loc_angle: float,
    loc_offset: tuple[float, float],
    loc_strength: float,
    loc_anchor: str = "glyph",
    loc_extra: dict | None = None,
) -> np.ndarray:
    """Exact port of `FractureFloorScene._spatial_bias` from verified `simulator_v3.py`."""
    if loc_mode == "uniform" or loc_strength <= 0.0:
        return np.zeros((N, N), dtype=np.float32)
    x0, y0 = xy
    R = float(crop_size)
    yy, xx = np.mgrid[:N, :N].astype(np.float32)
    if loc_anchor == "glyph":
        ax, ay = float(center[0]), float(center[1])
        scale_r = R * 0.42
    else:
        ax, ay = x0 + R * 0.5, y0 + R * 0.5
        scale_r = R * 0.5
    nx = (xx - ax) / max(1.0, scale_r)
    ny = (yy - ay) / max(1.0, scale_r)
    dx, dy = float(loc_offset[0]), float(loc_offset[1])
    ca, sa = math.cos(loc_angle), math.sin(loc_angle)
    ex = loc_extra or {}

    if loc_mode == "edge":
        raw = ca * nx + sa * ny
    elif loc_mode == "half_cliff":
        u = ca * (nx - dx * 0.55) + sa * (ny - dy * 0.55)
        raw = expit(u * float(ex.get("steep", 4.5))) - 0.5
    elif loc_mode == "corner":
        raw = -0.85 * (((nx - dx) / 0.95) ** 2 + ((ny - dy) / 0.95) ** 2) + 1.0
    elif loc_mode == "opposite_corners":
        r1 = (nx - dx) ** 2 + (ny - dy) ** 2
        r2 = (nx + dx) ** 2 + (ny + dy) ** 2
        raw = np.maximum(np.exp(-0.95 * r1), np.exp(-0.95 * r2))
    elif loc_mode == "spot":
        rx, ry = float(ex.get("rx", 0.72)), float(ex.get("ry", 0.85))
        ux = ca * (nx - dx) + sa * (ny - dy)
        uy = -sa * (nx - dx) + ca * (ny - dy)
        raw = 1.6 * np.exp(-0.75 * ((ux / rx) ** 2 + (uy / ry) ** 2)) - 0.5
    elif loc_mode == "center":
        rx, ry = float(ex.get("rx", 0.70)), float(ex.get("ry", 0.70))
        ux = ca * (nx - dx * 0.25) + sa * (ny - dy * 0.25)
        uy = -sa * (nx - dx * 0.25) + ca * (ny - dy * 0.25)
        raw = 1.8 * np.exp(-1.05 * ((ux / rx) ** 2 + (uy / ry) ** 2)) - 0.5
    elif loc_mode == "multi_spot":
        spots = ex.get("spots") or [(dx, dy, 0.52, 0.62, 0.0), (-dx * 0.85, -dy * 0.75, 0.48, 0.58, 0.8)]
        acc = np.zeros_like(nx)
        for sx_c, sy_c, rx, ry, ang_s in spots:
            cs, sn = math.cos(ang_s), math.sin(ang_s)
            ux = cs * (nx - sx_c) + sn * (ny - sy_c)
            uy = -sn * (nx - sx_c) + cs * (ny - sy_c)
            acc = np.maximum(acc, np.exp(-1.15 * ((ux / max(0.2, rx)) ** 2 + (uy / max(0.2, ry)) ** 2)))
        raw = acc
    elif loc_mode == "diagonal":
        u = ca * (nx - dx * 0.5) + sa * (ny - dy * 0.5)
        raw = 1.4 * np.exp(-float(ex.get("band_w", 1.1)) * (u ** 2)) - 0.4
    elif loc_mode == "strip":
        u = ca * (nx - dx * 0.65) + sa * (ny - dy * 0.65)
        raw = 1.6 * np.exp(-float(ex.get("band_w", 3.2)) * (u ** 2)) - 0.4
    elif loc_mode == "ring":
        rad = np.sqrt((nx - dx * 0.15) ** 2 + (ny - dy * 0.15) ** 2)
        raw = np.clip(rad - 0.35, -0.5, 2.0)
    elif loc_mode == "neighbor_gap":
        if neighbors:
            ni = int(ex.get("neighbor_idx", 0)) % len(neighbors)
            ncx, ncy = neighbors[ni]
            mx, my = 0.5 * (center[0] + ncx), 0.5 * (center[1] + ncy)
            raw = np.exp(-1.1 * (((xx - mx) / max(1.0, scale_r)) ** 2 + ((yy - my) / max(1.0, scale_r)) ** 2))
        else:
            raw = ca * nx + sa * ny
    else:
        raw = np.zeros_like(nx)
    roi = raw[y0 : y0 + crop_size, x0 : x0 + crop_size]
    return ((raw - float(roi.mean())) / (float(roi.std()) + 1e-7) * float(loc_strength)).astype(np.float32)


def _layout_kai(bank, rng, placement, n: int, w: int, split: str, background: bool):
    """Place fixed SimKai SW=1 glyphs on the 3x3 lattice with zero shape distortion."""
    if hasattr(bank, "splits") and hasattr(bank, "masks"):
        lo, hi = bank.splits[split]
        if hi <= lo:
            raise ValueError(f"Empty KaiBank split {split}")
        target = int(rng.integers(lo, hi))
        pick = lambda: int(rng.integers(lo, hi))
    else:
        # Fallback for unit tests using legacy synthetic glyph_bank fixtures
        ids = bank.ids[split, "ttf"]
        target = int(rng.choice(ids))
        pick = lambda: int(rng.choice(ids))

    # V3 dense spacing (108/128 = 0.844 of plate width), with small natural position jitter
    pitch = max(16, int(round(w * 0.92)))
    jit = max(2, int(round(w * 0.045)))
    offset = placement.integers(-int(round(0.18 * w)), int(round(0.18 * w)) + 1, 2)
    center_xy = (n // 2 + int(offset[0]), n // 2 + int(offset[1]))

    glyph = np.zeros((n, n), dtype=np.float32)
    layout_ids = []
    neighbors_xy = []
    if not background:
        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                k = target if (i == 0 and j == 0) else pick()
                jx = 0 if (i == 0 and j == 0) else int(rng.integers(-jit, jit + 1))
                jy = 0 if (i == 0 and j == 0) else int(rng.integers(-jit, jit + 1))
                cx = center_xy[0] + i * pitch + jx
                cy = center_xy[1] + j * pitch + jy
                x = cx - w // 2
                y = cy - w // 2
                l, t, r, b = max(x, 0), max(y, 0), min(n, x + w), min(n, y + w)
                if r <= l or b <= t:
                    continue
                plate = bank.masks[k]
                if plate.shape != (w, w):
                    plate = cv2.resize(plate, (w, w), interpolation=cv2.INTER_AREA if plate.shape[0] > w else cv2.INTER_LINEAR)
                cut = np.s_[t - y : b - y, l - x : r - x]
                np.maximum(glyph[t:b, l:r], plate[cut].astype(np.float32) / np.float32(255.0), out=glyph[t:b, l:r])
                layout_ids.append((k, x, y))
                if not (i == 0 and j == 0):
                    neighbors_xy.append((float(cx), float(cy)))
    return glyph, layout_ids, target, (float(center_xy[0]), float(center_xy[1])), neighbors_xy


def _holdout_damage(rng, n: int, w: int) -> np.ndarray:
    raw = np.zeros((n, n), dtype=np.uint8)
    for _ in range(3):
        poly = rng.normal(n / 2, 0.35 * w, (7, 2)).astype(np.int32)
        cv2.fillConvexPoly(raw, cv2.convexHull(poly), 1)
    return cv2.GaussianBlur(raw.astype(np.float32), (0, 0), max(0.5, 0.01 * w))


def _continuous_spatial_bias(
    N: int,
    xy: tuple[int, int],
    crop_size: int,
    center: tuple[float, float],
    loc_bias_x: float,
    loc_bias_y: float,
    loc_strength: float,
    loc_aspect: float,
    loc_ring: float,
    loc_multi: float,
    loc_angle: float,
    geo_rng: np.random.Generator,
) -> np.ndarray:
    """Smooth continuous spatial damage envelope (replaces coarse discrete loc_mode)."""
    if loc_strength <= 0.0:
        return np.zeros((N, N), dtype=np.float32)
    x0, y0 = xy
    R = float(crop_size)
    scale_r = R * 0.42
    yy, xx = np.mgrid[:N, :N].astype(np.float32)
    nx = (xx - float(center[0])) / max(1.0, scale_r)
    ny = (yy - float(center[1])) / max(1.0, scale_r)
    ca, sa = math.cos(loc_angle), math.sin(loc_angle)
    ux = ca * (nx - loc_bias_x) + sa * (ny - loc_bias_y)
    uy = -sa * (nx - loc_bias_x) + ca * (ny - loc_bias_y)
    asp = max(0.35, float(loc_aspect))
    # Primary oriented elliptical lobe
    rad_sq = (ux / asp) ** 2 + (uy * asp) ** 2
    center_lobe = np.exp(-0.70 * rad_sq) - 0.35
    # Continuous ring vs center preference: loc_ring > 0 pushes damage to border/edges, < 0 to center
    raw_rad = np.sqrt(nx ** 2 + ny ** 2)
    ring_field = np.clip(raw_rad - 0.65, -0.8, 1.8)
    base_single = (1.0 - abs(loc_ring) * 0.65) * center_lobe + loc_ring * ring_field * 0.85

    # Continuous multi-spot blending (0 = single dominant region, 1 = 3 dispersed loci)
    if loc_multi > 1e-3:
        acc = np.zeros_like(nx)
        for si in range(3):
            a_s = loc_angle + si * (2.0 * math.pi / 3.0) + float(geo_rng.uniform(-0.45, 0.45))
            r_s = float(geo_rng.uniform(0.45, 1.15))
            sx_c = loc_bias_x * 0.35 + r_s * math.cos(a_s)
            sy_c = loc_bias_y * 0.35 + r_s * math.sin(a_s)
            acc = np.maximum(acc, np.exp(-1.15 * (((nx - sx_c) / max(0.45, asp * 0.65)) ** 2 + ((ny - sy_c) * max(0.55, 0.65 * asp)) ** 2)))
        multi_field = acc - 0.35
        raw = (1.0 - loc_multi) * base_single + loc_multi * multi_field
    else:
        raw = base_single

    roi = raw[y0 : y0 + crop_size, x0 : x0 + crop_size]
    return ((raw - float(roi.mean())) / (float(roi.std()) + 1e-7) * float(loc_strength)).astype(np.float32)


def scene(
    bank,
    scene_id,
    size=256,
    split="train",
    seed=SEED,
    operator="v3",
    kind=None,
    mode=None,
    overrides=None,
    anisotropic=True,
    background=None,
    glyph_split=None,
    controls=False,
):
    if size < 32 or size > 512 or operator not in ("v3", "holdout"):
        raise ValueError("invalid resolution or operator")
    if operator == "holdout" and split == "train":
        raise ValueError("independent operator is evaluation only")
    if split == "train" and glyph_split not in (None, "train"):
        raise ValueError("held-out glyphs cannot enter training")

    seed_base, (base, geo, crop, _, _) = streams(scene_id, split, seed=seed)
    n = parent(size)
    # Match V3 SimKai SW=1 plate scale with clean border margin for neighbor context
    s = float(size) / 128.0
    w = int(round(0.68 * size * 1.30))  # ~226px on size=256 (clean framing + visible neighbors)
    w = max(32, min(n // 2, w))
    if background is None:
        background = bool(crop.random() < 0.04)

    t0 = time.perf_counter()
    glyph, ids, target, center_xy, neighbors_xy = _layout_kai(
        bank, base, crop, n, w, glyph_split or split, background
    )
    bank_ms = 1000.0 * (time.perf_counter() - t0)

    # Choose V3 tier + scenario
    if mode is not None:
        if mode not in MODE_TO_V3:
            raise ValueError(mode)
        tier, scenario = MODE_TO_V3[mode]
    else:
        probs = np.array([p for _, _, p in TIER_PROBS], dtype=np.float64)
        idx = int(geo.choice(len(TIER_PROBS), p=probs / probs.sum()))
        tier, scenario, _ = TIER_PROBS[idx]
        mode = {"intact": "clean", "A": "ink_only", "B": "shallow", "C": "spall", "D": "crack", "E": "composite"}[scenario]

    base_tier = {"micro": "light", "extreme": "severe"}.get(tier, tier)
    rec_v3 = sample_v3_recipe(base_tier, scenario, geo)
    # Richer severity & spatial localization coverage while preserving verified V3 physics
    if tier == "micro":
        rec_v3["cov"] = float(geo.uniform(0.03, 0.09))
        rec_v3["depth"] = float(geo.uniform(0.12, 0.34))
        rec_v3["rough"] = float(geo.uniform(0.25, 0.58))
        if rec_v3["loc_mode"] != "uniform":
            rec_v3["loc_strength"] = float(geo.uniform(1.4, 3.0))
    elif tier == "extreme" and scenario != "A":
        rec_v3["cov"] = float(geo.uniform(0.62, 0.88))
        rec_v3["depth"] = float(geo.uniform(0.85, 1.40))
        rec_v3["rough"] = float(geo.uniform(0.90, 1.45))
        if rec_v3["loc_mode"] != "uniform":
            rec_v3["loc_strength"] = float(geo.uniform(0.45, 1.95))
    elif tier == "severe" and scenario != "A":
        rec_v3["cov"] = float(geo.uniform(0.40, 0.64))
        rec_v3["depth"] = float(geo.uniform(0.55, 0.98))
        rec_v3["rough"] = float(geo.uniform(0.65, 1.15))
    elif tier == "medium" and scenario == "D":
        rec_v3["cov"] = float(geo.uniform(0.16, 0.34))
        rec_v3["depth"] = float(geo.uniform(0.30, 0.62))
        rec_v3["rough"] = float(geo.uniform(0.45, 0.82))
        rec_v3["add_crack"] = True
    elif tier != "none" and scenario != "A" and rec_v3["loc_mode"] != "uniform":
        # Sharper localized hits across corners, radicals, centers, strips, diagonals, multi-spots
        rec_v3["loc_strength"] = float(geo.uniform(0.65, 3.0))
    # Randomize secondary cracks across spall/composite for multi-mode brittle fractures
    if scenario == "C" and tier in ("medium", "severe", "extreme") and geo.random() < 0.20:
        rec_v3["add_crack"] = True
    if scenario == "E" and tier == "extreme":
        rec_v3["add_crack"] = True

    # Unified continuous V3 learnable `Cg` interface (21 continuous params, zero discrete jumps!)
    use_cont_spatial = False
    use_cont_tex = False
    pit_bias = 0.0
    drift_w = 0.16
    crack_prob_ovr = None
    crack_gain_scale = 1.0
    depth_scale = 1.0
    rough_scale = 1.0
    if overrides:
        from .sampler import CG_CONTINUOUS
        unknown = set(overrides) - set(CG_CONTINUOUS) - {
            "depth", "rough", "base_gain", "loc_mode", "texture", "loc_offset_x", "loc_offset_y"
        }
        if unknown:
            raise ValueError(f"unknown geometry parameters: {sorted(unknown)}")
        for k in ("loc_bias_x", "loc_bias_y", "loc_aspect", "loc_ring", "loc_multi"):
            if k in overrides and overrides[k] is not None:
                use_cont_spatial = True
        for k in ("w_spec", "w_cells", "w_island", "w_fine"):
            if k in overrides and overrides[k] is not None:
                use_cont_tex = True
        if "pit_bias" in overrides and overrides["pit_bias"] is not None:
            pit_bias = float(np.clip(float(overrides["pit_bias"]), -0.5, 0.5))
        if "drift_w" in overrides and overrides["drift_w"] is not None:
            drift_w = float(np.clip(float(overrides["drift_w"]), 0.0, 0.8))
        if "crack_prob" in overrides and overrides["crack_prob"] is not None:
            crack_prob_ovr = float(np.clip(float(overrides["crack_prob"]), 0.0, 0.95))
        if "crack_gain_scale" in overrides and overrides["crack_gain_scale"] is not None:
            crack_gain_scale = float(np.clip(float(overrides["crack_gain_scale"]), 0.4, 2.0))
        if "depth_scale" in overrides and overrides["depth_scale"] is not None:
            depth_scale = float(np.clip(float(overrides["depth_scale"]), 0.35, 2.2))
        if "rough_scale" in overrides and overrides["rough_scale"] is not None:
            rough_scale = float(np.clip(float(overrides["rough_scale"]), 0.35, 2.2))

        if "loc_mode" in overrides and overrides["loc_mode"] is not None:
            rec_v3["loc_mode"] = str(overrides["loc_mode"])
        if "texture" in overrides and overrides["texture"] is not None:
            rec_v3["texture"] = str(overrides["texture"])
        if "loc_offset_x" in overrides or "loc_offset_y" in overrides:
            ox = float(overrides.get("loc_offset_x", rec_v3["loc_offset"][0]))
            oy = float(overrides.get("loc_offset_y", rec_v3["loc_offset"][1]))
            rec_v3["loc_offset"] = (ox, oy)
        for k in ("cov", "loc_strength", "grain", "edge", "depth", "rough", "depth_var", "pit_scale"):
            if k in overrides and overrides[k] is not None:
                val = float(overrides[k])
                if k == "cov":
                    val = float(np.clip(val, 0.0 if mode == "clean" else 0.01, 0.92))
                elif k == "loc_strength":
                    val = float(np.clip(val, 0.0, 4.0))
                elif k == "grain":
                    val = float(np.clip(val, 0.45, 2.2))
                elif k == "edge":
                    val = float(np.clip(val, 0.2, 2.0))
                elif k == "depth_var":
                    val = float(np.clip(val, 0.1, 1.8))
                elif k == "pit_scale":
                    val = float(np.clip(val, 0.15, 1.0))
                rec_v3[k] = val
        # Continuous crack probability override (never forces cracks on clean/ink_only!)
        if crack_prob_ovr is not None and mode in ("spall", "composite"):
            rec_v3["add_crack"] = bool(np.random.default_rng(seed_base + 9193).random() < crack_prob_ovr)
        if mode == "clean":
            rec_v3["cov"] = 0.0
            rec_v3["depth"] = 0.0
            rec_v3["rough"] = 0.0
            rec_v3["add_crack"] = False

    # Verified V3 intact carving height H0 (ZERO glyph deformation!)
    dist = cv2.distanceTransform((glyph > 0.42).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    cut = (
        (0.27 + 0.83 * (1.0 - np.exp(-dist / max(0.5, 1.8 * s))))
        * glyph
        * np.clip(1.0 + 0.10 * _field(base, n, 14.0 * s), 0.75, 1.25)
    ).astype(np.float32)

    # Verified V3 organic stone base B (subtle rotated anisotropy, NO periodic sine stripes!)
    base_gain = float((overrides or {}).get("base_gain", 1.0))
    B = (
        0.042 * _field(base, n, 18.0 * s)
        + 0.017 * _field(base, n, 3.0 * s)
        + 0.009 * _field(base, n, 0.7 * s)
    ).astype(np.float32)
    if anisotropic:
        anis = _rotated_anis(base, n, s)
        B = (B + 0.008 * anis).astype(np.float32)
    B *= base_gain
    h0 = (B - cut).astype(np.float32)

    # Verified V3 fracture-floor damage synthesis
    a = (n - size) // 2
    crop_xy = (a, a)
    psd = get_verified_psd()
    coarse = _field(geo, n, 27.0 * s)
    lf = _field(geo, n, 20.0 * s)
    zone = _field(geo, n, 13.0 * s)
    reg = _field(geo, n, 9.0 * s)
    meso = _field(geo, n, 6.0 * s)
    fine = _field(geo, n, 1.8 * s)
    spec = _spectral_field(geo, n, psd)
    frac_spec = _spectral_field(geo, n, psd)
    drift = _field(geo, n, 4.0 * s)

    if operator == "holdout":
        env = _holdout_damage(geo, n, round(0.68 * size))
        bias = np.zeros_like(env)
    elif rec_v3["cov"] <= 0.0:
        env = np.zeros((n, n), dtype=np.float32)
        bias = env
    else:
        z_stoch = _norm(0.75 * (1.15 * coarse + 0.65 * lf + 0.45 * reg) + 0.18 * spec)
        if use_cont_spatial:
            bias = _continuous_spatial_bias(
                n,
                crop_xy,
                size,
                center_xy,
                float((overrides or {}).get("loc_bias_x", 0.0)),
                float((overrides or {}).get("loc_bias_y", 0.0)),
                float(rec_v3["loc_strength"]),
                float((overrides or {}).get("loc_aspect", 1.0)),
                float((overrides or {}).get("loc_ring", 0.0)),
                float((overrides or {}).get("loc_multi", 0.0)),
                float(rec_v3["loc_angle"]),
                geo,
            )
        else:
            bias = _spatial_bias_v3(
                n,
                crop_xy,
                size,
                center_xy,
                neighbors_xy,
                rec_v3["loc_mode"],
                rec_v3["loc_angle"],
                rec_v3["loc_offset"],
                rec_v3["loc_strength"],
                loc_anchor=rec_v3.get("loc_anchor", "glyph"),
                loc_extra=rec_v3.get("loc_extra"),
            )
        z = _norm(z_stoch + bias)
        env = _smooth_mask(z, rec_v3["cov"], crop_xy, size, rec_v3["edge"])

    if use_cont_tex:
        tex = "continuous"
        ov = overrides or {}
        ws = max(0.01, float(ov.get("w_spec", 0.72)))
        wc = max(0.01, float(ov.get("w_cells", 0.32)))
        wi = max(0.01, float(ov.get("w_island", 0.42)))
        wf = max(0.01, float(ov.get("w_fine", 0.25)))
        wsum = ws + wc + wi + wf
        ws, wc, wi, wf = ws / wsum, wc / wsum, wi / wsum, wf / wsum
        cells_f = _cells_field(geo, n, s, 0.85, 3.0)
        island_f = _island_field(geo, n, s, 0.9)
        v = _norm(ws * frac_spec + wc * cells_f + wi * island_f + wf * fine + 0.16 * reg)
    else:
        tex = rec_v3["texture"]
        if tex == "spectral":
            v = _norm(0.94 * frac_spec + 0.24 * fine + 0.24 * reg)
        elif tex == "cells":
            v = _norm(0.90 * _cells_field(geo, n, s, 0.85, 2.3) + 0.50 * frac_spec + 0.16 * reg)
        elif tex == "islands":
            v = _norm(0.80 * _island_field(geo, n, s, 0.9) + 0.55 * frac_spec + 0.23 * reg)
        elif tex == "mixed":
            v = _norm(
                0.68 * _cells_field(geo, n, s, 0.85, 2.3)
                + 0.70 * frac_spec
                + 0.22 * _island_field(geo, n, s, 0.9)
                + 0.30 * fine
                + 0.16 * reg
            )
        else:
            # mixed_soft (V3 default: organic rock mesas, weak domain-warped Voronoi channels)
            v = _norm(
                0.32 * _cells_field(geo, n, s, 0.85, 3.8)
                + 0.72 * frac_spec
                + 0.42 * _island_field(geo, n, s, 0.9)
                + 0.25 * fine
                + 0.18 * reg
            )

    grain = float(rec_v3["grain"])
    if abs(grain - 1.0) > 1e-3:
        gn = max(16, round(n * grain))
        gw = cv2.resize(v, (gn, gn), interpolation=cv2.INTER_CUBIC)
        if gn >= n:
            off = (gn - n) // 2
            v = gw[off : off + n, off : off + n]
        else:
            pad = n - gn
            v = cv2.copyMakeBorder(gw, pad // 2, pad - pad // 2, pad // 2, pad - pad // 2, cv2.BORDER_REFLECT_101)
    v = _norm(v + drift_w * drift)
    pit_scale = float(rec_v3.get("pit_scale", 0.43))
    pits = expit((v + 0.10 + pit_bias) / max(0.15, pit_scale)).astype(np.float32)

    depth = float(rec_v3["depth"]) * depth_scale
    rough = float(rec_v3["rough"]) * rough_scale
    depth_var = float(rec_v3["depth_var"])

    # STRICT: zero stone removal outside env (no `max(env, 0.08)` leaking onto intact glyphs!)
    if depth <= 0.0 and rough <= 0.0:
        S = np.zeros_like(h0, dtype=np.float32)
        env_mat = np.zeros_like(env, dtype=np.float32)
    else:
        env_mat = np.where(env > 1e-6, env, np.float32(0.0)).astype(np.float32)
        bulk = depth * env_mat * np.clip(
            0.85 + 0.18 * lf + 0.08 * reg + depth_var * (0.30 * zone + 0.22 * meso + 0.08 * fine),
            0.10,
            1.65,
        )
        S = np.maximum(bulk + rough * env_mat * pits, 0.0).astype(np.float32)

    crack_s = np.zeros_like(S)
    crack_raw = np.zeros_like(S)
    crack_gain = 0.0
    crack_w = 0.0
    if rec_v3["add_crack"]:
        max_cracks = 4 if tier == "extreme" else (3 if tier in ("severe", "medium") else 2)
        crack_raw, crack_w = _crack_field(
            geo, n, s, n_cracks=int(geo.integers(1, max_cracks + 1)), crop_xy=crop_xy, crop_size=size
        )
        crack_raw = np.where(crack_raw > 1e-5, crack_raw, np.float32(0.0)).astype(np.float32)
        crack_gain = float(max(0.85, depth * float(geo.uniform(0.95, 1.45))) * crack_gain_scale)
        crack_s = (crack_raw * crack_gain).astype(np.float32)
        S = np.maximum(S, crack_s)

    hd = np.where(S > 0.0, np.minimum(h0, B - S), h0).astype(np.float32)
    if not np.isfinite(hd).all() or np.any(hd > h0 + 1e-6):
        raise FloatingPointError(scene_id)
    hd = np.minimum(hd, h0)

    # Hard invariant: undamaged exterior pixels are BITWISE unchanged
    undamaged = (env_mat == 0.0) & (crack_s == 0.0)
    if undamaged.any() and float(np.max(h0[undamaged] - hd[undamaged])) > 0.0:
        raise AssertionError(f"intact glyph leaked damage in {scene_id}")

    char_label = bank.chars[target] if hasattr(bank, "chars") else bank.items[target].get("glyph_id")
    meta = {
        "scene_id": scene_id,
        "source_group": "simkai_sw1" if hasattr(bank, "chars") else bank.items[target]["source_group"],
        "split": split,
        "glyph_id": char_label if ids else None,
        "seed_base": str(seed_base),
        "seed": seed,
        "crop_transform": [a, a, size, size],
        "pixel_spacing": 128.0 / round(0.68 * size),
        "height_gauge": "outward d_ref=1; V3 Kai SW=1; base nominal 0",
        "version": f"{VERSION}-v3-kai-sw1",
        "operator_id": operator,
        "theta_g": {
            "mode": mode,
            "tier": tier,
            "scenario": scenario,
            "texture": tex,
            "loc_mode": rec_v3["loc_mode"],
            "cov": round(float(rec_v3["cov"]), 4),
            "depth": depth,
            "rough": rough,
            "retreat": 0.0,
            "edge": float(rec_v3["edge"]),
            "crack_gain": crack_gain,
            "crack_width_px": round(crack_w, 2),
            "add_crack": bool(rec_v3["add_crack"]),
            "anisotropic": anisotropic,
            "base_gain": base_gain,
        },
        "layout": ids,
        "kind": "simkai_sw1",
        "glyph_split": glyph_split or split,
    }
    zeros = np.zeros_like(h0, dtype=np.float32)
    result = {
        "meta": meta,
        "H0": h0,
        "Hd": hd,
        "material_loss": h0 - hd,
        "valid": np.ones_like(hd, dtype="u1"),
        "glyph": glyph,
        "edge": zeros,
        "bank_ms": bank_ms,
    }
    if controls:
        result["controls"] = (
            h0,
            B,
            env_mat,
            pits,
            lf,
            zeros,
            zeros,
            zeros,
            crack_raw,
        )
    return result


def _layout_kai_sheet(bank, rng, n: int, char_w: int, pitch_x: int, pitch_y: int, split: str, background: bool):
    """Place fixed SimKai SW=1 glyphs on a 1:1 native multi-row stele grid (zero distortion)."""
    if hasattr(bank, "splits") and hasattr(bank, "masks"):
        lo, hi = bank.splits[split]
        if hi <= lo:
            raise ValueError(f"Empty KaiBank split {split}")
        pick = lambda: int(rng.integers(lo, hi))
    else:
        ids = bank.ids[split, "ttf"]
        pick = lambda: int(rng.choice(ids))

    glyph = np.zeros((n, n), dtype=np.float32)
    if background:
        return glyph, [], (n * 0.5, n * 0.5), []

    jit_x = max(1, int(round(char_w * 0.045)))
    jit_y = max(1, int(round(char_w * 0.045)))
    ox = int(rng.integers(0, max(1, pitch_x)))
    oy = int(rng.integers(0, max(1, pitch_y)))
    # 10% chance of a vertical stele border margin so YD sees blank stone edges too
    margin_left = int(rng.integers(n // 10, n // 3)) if rng.random() < 0.05 else 0
    margin_right = int(rng.integers(n // 10, n // 3)) if rng.random() < 0.05 else 0

    layout_ids = []
    centers = []
    y_c = oy - pitch_y
    while y_c < n + pitch_y:
        x_c = ox - pitch_x
        while x_c < n + pitch_x:
            if x_c >= margin_left and x_c <= n - margin_right:
                k = pick()
                cx = x_c + int(rng.integers(-jit_x, jit_x + 1))
                cy = y_c + int(rng.integers(-jit_y, jit_y + 1))
                x = cx - char_w // 2
                y = cy - char_w // 2
                l, t, r, b = max(x, 0), max(y, 0), min(n, x + char_w), min(n, y + char_w)
                if r > l and b > t:
                    plate = bank.masks[k]
                    if plate.shape != (char_w, char_w):
                        plate = cv2.resize(
                            plate,
                            (char_w, char_w),
                            interpolation=cv2.INTER_AREA if plate.shape[0] > char_w else cv2.INTER_LINEAR,
                        )
                    cut = np.s_[t - y : b - y, l - x : r - x]
                    np.maximum(
                        glyph[t:b, l:r],
                        plate[cut].astype(np.float32) / np.float32(255.0),
                        out=glyph[t:b, l:r],
                    )
                    layout_ids.append(k)
                    centers.append((float(cx), float(cy)))
            x_c += pitch_x
        y_c += pitch_y
    anchor = centers[len(centers) // 2] if centers else (n * 0.5, n * 0.5)
    return glyph, layout_ids, anchor, centers


def scene_native_sheet(
    bank,
    scene_id,
    roi_size: int = 512,
    parent_size: int = 608,
    split: str = "train",
    seed=SEED,
    operator: str = "v3",
    mode: str | None = None,
    overrides=None,
    anisotropic: bool = True,
    background: bool | None = None,
    glyph_split: str | None = None,
    controls: bool = False,
):
    """1:1 native-resolution multi-character stele sheet for YD-Net (matches FPHDR ~53px/char).

    Reuses the exact same pure SimKai SW=1 bank, TIER_PROBS (90% 3D stone damage, 42% severe/extreme),
    continuous Cg override schema, V3 fracture-floor physics, and bitwise zero-leak invariant as
    single-character `scene()`, leaving `scene()` / DS P2 calibration completely untouched.
    """
    if roi_size < 128 or parent_size < roi_size or operator not in ("v3", "holdout"):
        raise ValueError("invalid native sheet resolution or operator")
    if operator == "holdout" and split == "train":
        raise ValueError("independent operator is evaluation only")
    if split == "train" and glyph_split not in (None, "train"):
        raise ValueError("held-out glyphs cannot enter training")

    seed_base, (base, geo, crop_rng, _, _) = streams(scene_id, split, seed=seed)
    n = int(parent_size)
    # Match measured real FPHDR geometry (1832x1032 pages):
    #   char bbox [48.3, 53.0, 57.8] px (em=0.875*plate -> plate 52..65 px)
    #   pitch_x   [45, 55, 58] px, pitch_y [48, 52, 55] px (~70..88 chars per 512x512)
    char_w = int(geo.integers(52, 66))
    pitch_x = max(36, int(round(char_w * float(geo.uniform(0.88, 1.02)))))
    pitch_y = max(36, int(round(char_w * float(geo.uniform(0.84, 0.96)))))
    if background is None:
        background = bool(crop_rng.random() < 0.03)

    t0 = time.perf_counter()
    glyph, ids, center_xy, centers_xy = _layout_kai_sheet(
        bank, base, n, char_w, pitch_x, pitch_y, glyph_split or split, background
    )
    bank_ms = 1000.0 * (time.perf_counter() - t0)

    if mode is not None:
        if mode not in MODE_TO_V3:
            raise ValueError(mode)
        tier, scenario = MODE_TO_V3[mode]
    else:
        probs = np.array([p for _, _, p in TIER_PROBS], dtype=np.float64)
        idx = int(geo.choice(len(TIER_PROBS), p=probs / probs.sum()))
        tier, scenario, _ = TIER_PROBS[idx]
        mode = {"intact": "clean", "A": "ink_only", "B": "shallow", "C": "spall", "D": "crack", "E": "composite"}[scenario]

    base_tier = {"micro": "light", "extreme": "severe"}.get(tier, tier)
    rec_v3 = sample_v3_recipe(base_tier, scenario, geo)
    if tier == "micro":
        rec_v3["cov"] = float(geo.uniform(0.04, 0.12))
        rec_v3["depth"] = float(geo.uniform(0.14, 0.36))
        rec_v3["rough"] = float(geo.uniform(0.25, 0.58))
        if rec_v3["loc_mode"] != "uniform":
            rec_v3["loc_strength"] = float(geo.uniform(1.2, 2.8))
    elif tier == "extreme" and scenario != "A":
        rec_v3["cov"] = float(geo.uniform(0.58, 0.86))
        rec_v3["depth"] = float(geo.uniform(0.85, 1.40))
        rec_v3["rough"] = float(geo.uniform(0.90, 1.45))
        if rec_v3["loc_mode"] != "uniform":
            rec_v3["loc_strength"] = float(geo.uniform(0.45, 1.95))
    elif tier == "severe" and scenario != "A":
        rec_v3["cov"] = float(geo.uniform(0.38, 0.62))
        rec_v3["depth"] = float(geo.uniform(0.55, 0.98))
        rec_v3["rough"] = float(geo.uniform(0.65, 1.15))
    elif tier == "medium" and scenario == "D":
        rec_v3["cov"] = float(geo.uniform(0.16, 0.34))
        rec_v3["depth"] = float(geo.uniform(0.30, 0.62))
        rec_v3["rough"] = float(geo.uniform(0.45, 0.82))
        rec_v3["add_crack"] = True
    elif tier != "none" and scenario != "A" and rec_v3["loc_mode"] != "uniform":
        rec_v3["loc_strength"] = float(geo.uniform(0.65, 2.8))
    if scenario == "C" and tier in ("medium", "severe", "extreme") and geo.random() < 0.25:
        rec_v3["add_crack"] = True
    if scenario == "E" and tier == "extreme":
        rec_v3["add_crack"] = True

    use_cont_spatial = False
    use_cont_tex = False
    pit_bias = 0.0
    drift_w = 0.16
    crack_prob_ovr = None
    crack_gain_scale = 1.0
    depth_scale = 1.0
    rough_scale = 1.0
    if overrides:
        from .sampler import CG_CONTINUOUS
        unknown = set(overrides) - set(CG_CONTINUOUS) - {
            "depth", "rough", "base_gain", "loc_mode", "texture", "loc_offset_x", "loc_offset_y"
        }
        if unknown:
            raise ValueError(f"unknown geometry parameters: {sorted(unknown)}")
        for k in ("loc_bias_x", "loc_bias_y", "loc_aspect", "loc_ring", "loc_multi"):
            if k in overrides and overrides[k] is not None:
                use_cont_spatial = True
        for k in ("w_spec", "w_cells", "w_island", "w_fine"):
            if k in overrides and overrides[k] is not None:
                use_cont_tex = True
        if "pit_bias" in overrides and overrides["pit_bias"] is not None:
            pit_bias = float(np.clip(float(overrides["pit_bias"]), -0.5, 0.5))
        if "drift_w" in overrides and overrides["drift_w"] is not None:
            drift_w = float(np.clip(float(overrides["drift_w"]), 0.0, 0.8))
        if "crack_prob" in overrides and overrides["crack_prob"] is not None:
            crack_prob_ovr = float(np.clip(float(overrides["crack_prob"]), 0.0, 0.95))
        if "crack_gain_scale" in overrides and overrides["crack_gain_scale"] is not None:
            crack_gain_scale = float(np.clip(float(overrides["crack_gain_scale"]), 0.4, 2.0))
        if "depth_scale" in overrides and overrides["depth_scale"] is not None:
            depth_scale = float(np.clip(float(overrides["depth_scale"]), 0.35, 2.2))
        if "rough_scale" in overrides and overrides["rough_scale"] is not None:
            rough_scale = float(np.clip(float(overrides["rough_scale"]), 0.35, 2.2))
        if "loc_mode" in overrides and overrides["loc_mode"] is not None:
            rec_v3["loc_mode"] = str(overrides["loc_mode"])
        if "texture" in overrides and overrides["texture"] is not None:
            rec_v3["texture"] = str(overrides["texture"])
        if "loc_offset_x" in overrides or "loc_offset_y" in overrides:
            ox = float(overrides.get("loc_offset_x", rec_v3["loc_offset"][0]))
            oy = float(overrides.get("loc_offset_y", rec_v3["loc_offset"][1]))
            rec_v3["loc_offset"] = (ox, oy)
        for k in ("cov", "loc_strength", "grain", "edge", "depth", "rough", "depth_var", "pit_scale"):
            if k in overrides and overrides[k] is not None:
                val = float(overrides[k])
                if k == "cov":
                    val = float(np.clip(val, 0.0 if mode == "clean" else 0.01, 0.92))
                elif k == "loc_strength":
                    val = float(np.clip(val, 0.0, 4.0))
                elif k == "grain":
                    val = float(np.clip(val, 0.45, 2.2))
                elif k == "edge":
                    val = float(np.clip(val, 0.2, 2.0))
                elif k == "depth_var":
                    val = float(np.clip(val, 0.1, 1.8))
                elif k == "pit_scale":
                    val = float(np.clip(val, 0.15, 1.0))
                rec_v3[k] = val
        if crack_prob_ovr is not None and mode in ("spall", "composite"):
            rec_v3["add_crack"] = bool(np.random.default_rng(seed_base + 9193).random() < crack_prob_ovr)
        if mode == "clean":
            rec_v3["cov"] = 0.0
            rec_v3["depth"] = 0.0
            rec_v3["rough"] = 0.0
            rec_v3["add_crack"] = False

    # Native stroke carving profile (s_char ~ 0.50 matches ~53px FPHDR characters)
    s_char = float(char_w) / 113.0
    dist = cv2.distanceTransform((glyph > 0.42).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    cut = (
        (0.27 + 0.83 * (1.0 - np.exp(-dist / max(0.65, 1.8 * s_char))))
        * glyph
        * np.clip(1.0 + 0.10 * _field(base, n, max(2.0, 14.0 * s_char)), 0.75, 1.25)
    ).astype(np.float32)

    base_gain = float((overrides or {}).get("base_gain", 1.0))
    B = (
        0.042 * _field(base, n, max(2.0, 18.0 * s_char))
        + 0.017 * _field(base, n, max(1.0, 3.0 * s_char))
        + 0.009 * _field(base, n, max(0.6, 0.7 * s_char))
    ).astype(np.float32)
    if anisotropic:
        B = (B + 0.008 * _rotated_anis(base, n, max(0.6, s_char))).astype(np.float32)
    B *= base_gain
    h0 = (B - cut).astype(np.float32)

    # Page-level regional fracture-floor damage (spans 1..5 characters naturally!)
    a = (n - roi_size) // 2
    crop_xy = (a, a)
    psd = get_verified_psd()
    s_dmg = float(geo.uniform(0.9, 2.0))
    coarse = _field(geo, n, 27.0 * s_dmg)
    lf = _field(geo, n, 20.0 * s_dmg)
    zone = _field(geo, n, 13.0 * s_dmg)
    reg = _field(geo, n, 9.0 * s_dmg)
    meso = _field(geo, n, 6.0 * s_dmg)
    fine = _field(geo, n, max(0.8, 1.6 * s_dmg))
    spec = _spectral_field(geo, n, psd)
    frac_spec = _spectral_field(geo, n, psd)
    drift = _field(geo, n, 4.0 * s_dmg)

    # Anchor damage randomly inside the patch (not pinned to center!)
    if centers_xy:
        acx, acy = centers_xy[int(geo.integers(len(centers_xy)))]
    else:
        acx, acy = n * 0.5, n * 0.5

    if operator == "holdout":
        env = _holdout_damage(geo, n, round(0.45 * roi_size))
    elif rec_v3["cov"] <= 0.0:
        env = np.zeros((n, n), dtype=np.float32)
    else:
        z_stoch = _norm(0.75 * (1.15 * coarse + 0.65 * lf + 0.45 * reg) + 0.18 * spec)
        if use_cont_spatial:
            bias = _continuous_spatial_bias(
                n,
                crop_xy,
                roi_size,
                (acx, acy),
                float((overrides or {}).get("loc_bias_x", 0.0)),
                float((overrides or {}).get("loc_bias_y", 0.0)),
                float(rec_v3["loc_strength"]),
                float((overrides or {}).get("loc_aspect", 1.0)),
                float((overrides or {}).get("loc_ring", 0.0)),
                float((overrides or {}).get("loc_multi", 0.0)),
                float(rec_v3["loc_angle"]),
                geo,
            )
        else:
            bias = _spatial_bias_v3(
                n,
                crop_xy,
                roi_size,
                (acx, acy),
                centers_xy[:8],
                rec_v3["loc_mode"],
                rec_v3["loc_angle"],
                rec_v3["loc_offset"],
                rec_v3["loc_strength"],
                loc_anchor="crop",
                loc_extra=rec_v3.get("loc_extra"),
            )
        z = _norm(z_stoch + bias)
        env = _smooth_mask(z, rec_v3["cov"], crop_xy, roi_size, rec_v3["edge"])

    if use_cont_tex:
        tex = "continuous"
        ov = overrides or {}
        ws = max(0.01, float(ov.get("w_spec", 0.72)))
        wc = max(0.01, float(ov.get("w_cells", 0.32)))
        wi = max(0.01, float(ov.get("w_island", 0.42)))
        wf = max(0.01, float(ov.get("w_fine", 0.25)))
        wsum = ws + wc + wi + wf
        ws, wc, wi, wf = ws / wsum, wc / wsum, wi / wsum, wf / wsum
        cells_f = _cells_field(geo, n, max(0.6, s_char * 1.4), 0.85, 3.0)
        island_f = _island_field(geo, n, max(0.6, s_char * 1.4), 0.9)
        v = _norm(ws * frac_spec + wc * cells_f + wi * island_f + wf * fine + 0.16 * reg)
    else:
        tex = rec_v3["texture"]
        sc_t = max(0.6, s_char * 1.4)
        if tex == "spectral":
            v = _norm(0.94 * frac_spec + 0.24 * fine + 0.24 * reg)
        elif tex == "cells":
            v = _norm(0.90 * _cells_field(geo, n, sc_t, 0.85, 2.3) + 0.50 * frac_spec + 0.16 * reg)
        elif tex == "islands":
            v = _norm(0.80 * _island_field(geo, n, sc_t, 0.9) + 0.55 * frac_spec + 0.23 * reg)
        elif tex == "mixed":
            v = _norm(
                0.68 * _cells_field(geo, n, sc_t, 0.85, 2.3)
                + 0.70 * frac_spec
                + 0.22 * _island_field(geo, n, sc_t, 0.9)
                + 0.30 * fine
                + 0.16 * reg
            )
        else:
            v = _norm(
                0.32 * _cells_field(geo, n, sc_t, 0.85, 3.8)
                + 0.72 * frac_spec
                + 0.42 * _island_field(geo, n, sc_t, 0.9)
                + 0.25 * fine
                + 0.18 * reg
            )

    grain = float(rec_v3["grain"])
    if abs(grain - 1.0) > 1e-3:
        gn = max(16, round(n * grain))
        gw = cv2.resize(v, (gn, gn), interpolation=cv2.INTER_CUBIC)
        if gn >= n:
            off = (gn - n) // 2
            v = gw[off : off + n, off : off + n]
        else:
            pad = n - gn
            v = cv2.copyMakeBorder(gw, pad // 2, pad - pad // 2, pad // 2, pad - pad // 2, cv2.BORDER_REFLECT_101)
    v = _norm(v + drift_w * drift)
    pit_scale = float(rec_v3.get("pit_scale", 0.43))
    pits = expit((v + 0.10 + pit_bias) / max(0.15, pit_scale)).astype(np.float32)

    depth = float(rec_v3["depth"]) * depth_scale
    rough = float(rec_v3["rough"]) * rough_scale
    depth_var = float(rec_v3["depth_var"])

    if depth <= 0.0 and rough <= 0.0:
        S = np.zeros_like(h0, dtype=np.float32)
        env_mat = np.zeros_like(env, dtype=np.float32)
    else:
        env_mat = np.where(env > 1e-6, env, np.float32(0.0)).astype(np.float32)
        bulk = depth * env_mat * np.clip(
            0.85 + 0.18 * lf + 0.08 * reg + depth_var * (0.30 * zone + 0.22 * meso + 0.08 * fine),
            0.10,
            1.65,
        )
        S = np.maximum(bulk + rough * env_mat * pits, 0.0).astype(np.float32)

    crack_s = np.zeros_like(S)
    crack_raw = np.zeros_like(S)
    crack_gain = 0.0
    crack_w = 0.0
    if rec_v3["add_crack"]:
        max_cracks = 5 if tier == "extreme" else (4 if tier in ("severe", "medium") else 2)
        crack_raw, crack_w = _crack_field(
            geo, n, max(0.65, s_char * 1.6), n_cracks=int(geo.integers(1, max_cracks + 1)), crop_xy=crop_xy, crop_size=roi_size
        )
        crack_raw = np.where(crack_raw > 1e-5, crack_raw, np.float32(0.0)).astype(np.float32)
        crack_gain = float(max(0.85, depth * float(geo.uniform(0.95, 1.45))) * crack_gain_scale)
        crack_s = (crack_raw * crack_gain).astype(np.float32)
        S = np.maximum(S, crack_s)

    hd = np.where(S > 0.0, np.minimum(h0, B - S), h0).astype(np.float32)
    if not np.isfinite(hd).all() or np.any(hd > h0 + 1e-6):
        raise FloatingPointError(scene_id)
    hd = np.minimum(hd, h0)

    undamaged = (env_mat == 0.0) & (crack_s == 0.0)
    if undamaged.any() and float(np.max(h0[undamaged] - hd[undamaged])) > 0.0:
        raise AssertionError(f"intact region leaked damage in {scene_id}")

    meta = {
        "scene_id": scene_id,
        "source_group": "simkai_sw1_native_sheet",
        "split": split,
        "glyph_count": len(ids),
        "char_w": char_w,
        "pitch_x": pitch_x,
        "pitch_y": pitch_y,
        "seed_base": str(seed_base),
        "seed": seed,
        "crop_transform": [a, a, roi_size, roi_size],
        "parent_size": n,
        "pixel_spacing": 1.0,
        "height_gauge": "outward d_ref=1; native 1:1 multi-char V3 sheet; base nominal 0",
        "version": f"{VERSION}-v3-kai-sw1-native512",
        "operator_id": operator,
        "theta_g": {
            "mode": mode,
            "tier": tier,
            "scenario": scenario,
            "texture": tex,
            "loc_mode": rec_v3["loc_mode"],
            "cov": round(float(rec_v3["cov"]), 4),
            "depth": depth,
            "rough": rough,
            "retreat": 0.0,
            "edge": float(rec_v3["edge"]),
            "crack_gain": crack_gain,
            "crack_width_px": round(crack_w, 2),
            "add_crack": bool(rec_v3["add_crack"]),
            "anisotropic": anisotropic,
            "base_gain": base_gain,
        },
        "kind": "simkai_sw1_native_sheet",
        "glyph_split": glyph_split or split,
    }
    zeros = np.zeros_like(h0, dtype=np.float32)
    result = {
        "meta": meta,
        "H0": h0,
        "Hd": hd,
        "material_loss": h0 - hd,
        "valid": np.ones_like(hd, dtype="u1"),
        "glyph": glyph,
        "edge": zeros,
        "bank_ms": bank_ms,
    }
    if controls:
        result["controls"] = (
            h0,
            B,
            env_mat,
            pits,
            lf,
            zeros,
            zeros,
            zeros,
            crack_raw,
        )
    return result
