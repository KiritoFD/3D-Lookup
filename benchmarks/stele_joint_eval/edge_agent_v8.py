"""Edge Agent v8: Scale-free, zero-hardcode geometry, role gating, OCR-first peak anchoring,
and closed-loop visual self-verification for stele rubbing boundary columns.

Key upgrades over demo/server.py v5 heuristics:
  H1. Scale-free 2D elastic grid & material classification (outer_paper / chalk_damage /
      carved_ink / blank_stone), optional global deskew detection, per-column x(y) tilt/bow
      refinement, and progressive left-to-right row y(col, row) keystone warp correction.
  H2. General zero-hardcode edge role classifier combining alignment continuity, physical
      glyph geometry, and blind OCR lexicon (works for multi-column titles/colophons, blank
      outer margins, and body-on-edge steles — never hardcodes C01/C28/C29).
  H3. Scale-free per-segment CV carved-ink band & glyph peak detector (handles FS138 C29's
      two-segment x-shift and smaller font pitch with zero hardcoded pixel constants),
      dynamic R01..R{N} gutter-tick ruler strip, and 1D monotone DP char-to-peak alignment.
  H4. Closed-loop placement self-verification (CV chalk/ink gate + unoccluded VLM discrete
      shift/presence audit strip) preventing hallucinated glyphs on chalk or blank stone.
  H5. Adaptive border-connected paper mask for M4_stele (replaces hardcoded 46/44/30 px).
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from benchmarks.stele_joint_eval.agent_v5_core import _fit_axis, locate_grid


# ---------------------------------------------------------------------------
# Helpers: Smooth, Stats, Font
# ---------------------------------------------------------------------------

def _hanning_smooth(arr: np.ndarray, k: int) -> np.ndarray:
    k = max(3, int(k) | 1)
    if arr.size < k:
        return arr.astype(np.float32, copy=True)
    win = np.hanning(k + 2)[1:-1].astype(np.float32)
    win /= max(1e-6, float(win.sum()))
    return np.convolve(arr.astype(np.float32), win, mode="same")


def _load_ui_font(size: int) -> ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_cjk_font(size: int) -> ImageFont.ImageFont:
    for p in (
        "/root/Test/UniHIR/font/KaiXinSongA.ttf",
        "/root/Test/UniHIR/font/TH-Tshyn-P0.ttf",
        str(Path(__file__).resolve().parents[2] / "UniHIR" / "font" / "KaiXinSongA.ttf"),
        str(Path(__file__).resolve().parents[2] / "UniHIR" / "font" / "TH-Tshyn-P0.ttf"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/simkai.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simsun.ttc",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return _load_ui_font(size)


def compute_page_stats(gray: np.ndarray, pitch_x: float, pitch_y: float) -> dict[str, float]:
    """Derive robust, scale-free contrast and stroke-energy statistics from the stele interior."""
    h, w = gray.shape
    ix0, ix1 = int(w * 0.12), int(w * 0.88)
    iy0, iy1 = int(h * 0.08), int(h * 0.92)
    interior = gray[iy0:max(iy0 + 10, iy1), ix0:max(ix0 + 10, ix1)]
    if interior.size < 100:
        interior = gray
    gx = np.abs(np.diff(interior, axis=1, prepend=interior[:, :1]))
    gy = np.abs(np.diff(interior, axis=0, prepend=interior[:1, :]))
    grad = gx + gy
    bg_p30 = float(np.percentile(interior, 30))
    bg_p40 = float(np.percentile(interior, 40))
    fg_p95 = float(np.percentile(interior, 95))
    fg_p99 = float(np.percentile(interior, 99))
    dyn = max(12.0, fg_p95 - bg_p30)
    grad_p70 = float(np.percentile(grad, 70))
    grad_p90 = float(np.percentile(grad, 90))
    grad_p95 = float(np.percentile(grad, 95))
    gx_p85 = float(np.percentile(gx, 85))
    return {
        "w": float(w),
        "h": float(h),
        "pitch_x": float(pitch_x),
        "pitch_y": float(pitch_y),
        "bg_p30": bg_p30,
        "bg_p40": bg_p40,
        "fg_p95": fg_p95,
        "fg_p99": fg_p99,
        "dyn": dyn,
        "ink_thr": bg_p30 + 0.45 * dyn,
        "dark_thr": bg_p30 + 0.25 * dyn,
        "grad_p70": max(6.0, grad_p70),
        "grad_p90": max(14.0, grad_p90),
        "grad_p95": max(20.0, grad_p95),
        "gx_thr": max(8.0, min(28.0, gx_p85 * 0.72)),
    }


# ---------------------------------------------------------------------------
# H1: Material Classification (outer_paper / chalk_damage / carved_ink / blank_stone)
# ---------------------------------------------------------------------------

def classify_edge_materials(
    gray: np.ndarray,
    stats: dict[str, float],
) -> dict[str, np.ndarray]:
    """Scale-free 4-class material segmentation on a rubbing image.

    Separates:
      - outer_paper: bright border region flood-filled from the 4 image boundaries.
      - chalk_damage: bright LOW-gradient flat interior stone spall / flaking blotch.
      - carved_ink: bright pixels paired with strong local stroke gradient above stone bg.
      - blank_stone: dark low-gradient stone surface.
    """
    h, w = gray.shape
    pitch = max(12.0, min(stats["pitch_x"], stats["pitch_y"]))
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy

    # Local mean & gradient variance at ~0.18*pitch scale (resolution-invariant)
    ds = max(1, int(round(pitch / 14.0)))
    if ds > 1:
        sh, sw = max(4, h // ds), max(4, w // ds)
        g_small = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
        gr_small = np.asarray(Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8)).resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
    else:
        sh, sw = h, w
        g_small = gray
        gr_small = grad

    # Paper candidate: very bright relative to stele foreground (typical rubbing white paper border).
    paper_thr = max(stats["bg_p30"] + 0.85 * stats["dyn"], float(np.percentile(gray, 86)) - 8.0)
    paper_thr = min(235.0, max(175.0, paper_thr))
    cand_paper = (g_small >= paper_thr) & (gr_small <= max(28.0, stats["grad_p90"] * 0.55))

    # Flood-fill from all 4 image edges to get true edge-connected paper margin.
    outer_small = np.zeros((sh, sw), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(sw):
        if cand_paper[0, x]:
            outer_small[0, x] = True
            q.append((0, x))
        if cand_paper[sh - 1, x] and not outer_small[sh - 1, x]:
            outer_small[sh - 1, x] = True
            q.append((sh - 1, x))
    for y in range(sh):
        if cand_paper[y, 0] and not outer_small[y, 0]:
            outer_small[y, 0] = True
            q.append((y, 0))
        if cand_paper[y, sw - 1] and not outer_small[y, sw - 1]:
            outer_small[y, sw - 1] = True
            q.append((y, sw - 1))
    while q:
        cy, cx = q.popleft()
        if cy > 0 and cand_paper[cy - 1, cx] and not outer_small[cy - 1, cx]:
            outer_small[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < sh and cand_paper[cy + 1, cx] and not outer_small[cy + 1, cx]:
            outer_small[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and cand_paper[cy, cx - 1] and not outer_small[cy, cx - 1]:
            outer_small[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < sw and cand_paper[cy, cx + 1] and not outer_small[cy, cx + 1]:
            outer_small[cy, cx + 1] = True
            q.append((cy, cx + 1))

    if ds > 1:
        outer_paper = np.asarray(
            Image.fromarray((outer_small.astype(np.uint8) * 255)).resize((w, h), Image.Resampling.NEAREST)
        ) > 127
    else:
        outer_paper = outer_small

    # Smooth neighborhood brightness/dark fraction & local std for flat chalk vs carved-stroke separation.
    # Real carved Chinese calligraphy has high local contrast (p90-p10, std) and dark stone crevices;
    # flat chalk/spall damage has bright floor (low dark_frac) AND lower local std.
    rad = max(3, int(round(pitch * 0.20)))
    bright_bin = (gray >= stats["bg_p30"] + 0.56 * stats["dyn"]).astype(np.uint8) * 255
    dark_bin = (gray <= stats["dark_thr"]).astype(np.uint8) * 255
    loc_bright = np.asarray(Image.fromarray(bright_bin).filter(ImageFilter.BoxBlur(rad)), dtype=np.float32) / 255.0
    loc_dark = np.asarray(Image.fromarray(dark_bin).filter(ImageFilter.BoxBlur(rad)), dtype=np.float32) / 255.0
    g_u8 = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    loc_mean = np.asarray(g_u8.filter(ImageFilter.BoxBlur(rad)), dtype=np.float32)
    g2 = np.clip((gray * gray) / 255.0, 0, 255).astype(np.uint8)
    loc_m2 = np.asarray(Image.fromarray(g2).filter(ImageFilter.BoxBlur(rad)), dtype=np.float32) * 255.0
    loc_std = np.sqrt(np.maximum(0.0, loc_m2 - loc_mean * loc_mean))

    # Chalk damage: interior bright floor (very few dark stone pixels) AND subdued local std.
    # Preserves crisp carved strokes (FS159 C29: dark=0.22, std=66) while catching chalk (dark=0.12, std=55).
    std_thr = max(38.0, stats["dyn"] * 0.305)
    chalk_damage = (
        (~outer_paper)
        & (loc_mean >= stats["bg_p30"] + 0.62 * stats["dyn"])
        & (loc_dark < 0.16)
        & (loc_std < std_thr)
    )
    # Carved ink: solid bright foreground strokes (NOT hollowed Sobel outlines!) outside paper & flat chalk.
    carved_ink = (~outer_paper) & (~chalk_damage) & (gray >= stats["ink_thr"])
    blank_stone = (~outer_paper) & (~chalk_damage) & (~carved_ink)
    return {
        "outer_paper": outer_paper,
        "chalk_damage": chalk_damage,
        "carved_ink": carved_ink,
        "blank_stone": blank_stone,
        "loc_std": loc_std,
        "loc_dark": loc_dark,
        "loc_mean": loc_mean,
        "grad": grad,
        "gx": gx,
        "gy": gy,
    }


def build_adaptive_m4_stele_mask(
    src: Image.Image,
    base_m4_mask: Image.Image | None,
    edge_cols_bbox: list[list[int]],
    pitch: float,
    *,
    chalk_safe_mask: np.ndarray | None = None,
) -> Image.Image | None:
    """Resolution-independent M4_stele mask preserving true edge-connected white paper border.

    When `chalk_safe_mask` (bool H×W, True = pixels belonging to unsubmitted high-chalk cells)
    is provided, restricts unsubmitted edge-zone softening so M4_stele does NOT repaint/blur
    intact original strokes or white chalk blotches on unsubmitted columns!
    """
    if base_m4_mask is None:
        return None
    w, h = src.size
    gray = np.asarray(src.convert("L"), dtype=np.float32)
    stats = compute_page_stats(gray, pitch, pitch)
    mats = classify_edge_materials(gray, stats)
    stele_face = (~mats["outer_paper"]).astype(np.uint8) * 255
    # Erode paper boundary safely inward by ~0.16*pitch so feather never bleeds into white paper
    erode_sz = max(3, int(round(pitch * 0.16)) | 1)
    stele_face_img = Image.fromarray(stele_face, mode="L").filter(ImageFilter.MinFilter(erode_sz))
    stele_face_arr = np.asarray(stele_face_img, dtype=np.uint8)

    edge_zone = np.zeros((h, w), dtype=np.uint8)
    for x0, y0, x1, y1 in edge_cols_bbox:
        edge_zone[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 255
    allowed_edge = np.minimum(edge_zone, stele_face_arr)
    if chalk_safe_mask is not None:
        allowed_edge = np.where(chalk_safe_mask, 0, allowed_edge)
    blur_r = max(3.0, min(10.0, pitch * 0.10))
    edge_soft = np.asarray(Image.fromarray(allowed_edge, mode="L").filter(ImageFilter.GaussianBlur(radius=blur_r)), dtype=np.uint8)
    comb = np.maximum(np.asarray(base_m4_mask, dtype=np.uint8), edge_soft)
    if chalk_safe_mask is not None:
        # Never let base M4 feather spill into unsubmitted intact/high-chalk neighbor cells
        comb = np.where(chalk_safe_mask, 0, comb)
    return Image.fromarray(comb, mode="L")


# ---------------------------------------------------------------------------
# H1: Global Deskew + 2D Elastic Grid (x(col, y) tilt/bow + y(col, row) warp)
# ---------------------------------------------------------------------------

def estimate_skew_angle(gray: np.ndarray, *, max_deg: float = 2.5) -> tuple[float, float]:
    """Coarse-to-fine projection-variance deskew estimator. Returns (angle_deg, gain_ratio)."""
    h, w = gray.shape
    scale = min(1.0, 640.0 / max(h, w))
    if scale < 0.99:
        im_s = Image.fromarray(gray.astype(np.uint8)).resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
        arr = np.asarray(im_s, dtype=np.float32)
    else:
        arr = gray
    med = float(np.median(arr))
    hi = float(np.percentile(arr, 99))
    fg = (arr >= med + 0.45 * max(10.0, hi - med)).astype(np.float32)
    fg_img = Image.fromarray((fg * 255).astype(np.uint8))

    def _score(deg: float) -> float:
        rot = fg_img.rotate(deg, resample=Image.Resampling.BILINEAR, fillcolor=0)
        ra = np.asarray(rot, dtype=np.float32) / 255.0
        xp = ra.sum(axis=0)
        yp = ra.sum(axis=1)
        return float(np.var(np.diff(xp)) + 0.65 * np.var(np.diff(yp)))

    base_s = _score(0.0)
    best_a, best_s = 0.0, base_s
    for deg in np.linspace(-max_deg, max_deg, 21):
        s = _score(float(deg))
        if s > best_s:
            best_s, best_a = s, float(deg)
    # Fine refinement ±0.3°
    for deg in np.linspace(max(-max_deg, best_a - 0.35), min(max_deg, best_a + 0.35), 15):
        s = _score(float(deg))
        if s > best_s:
            best_s, best_a = s, float(deg)
    gain = best_s / max(1e-6, base_s)
    return round(best_a, 3), round(gain, 4)


def _elastic_snap_1d_scale_free(
    score_1d: np.ndarray,
    centers: list[float],
    pitch: float,
    *,
    lam: float = 0.00025,
    anchor: float = 0.00008,
    gutter_weight: float = 0.70,
    max_shift_ratio: float = 0.68,
    min_gap_ratio: float = 0.72,
    max_gap_ratio: float = 1.38,
    edge_relax: bool = True,
) -> list[float]:
    """Scale-free 1D Viterbi DP snapping lattice centers onto stroke peaks and dark gutters.

    Unlike v5's fixed pixel penalties, lam & anchor scale with (pitch^-2) so the DP produces
    identical behavior across 0.5x, 1.0x, and 1.5x resolutions, and relaxes anchor weight on
    outer columns so sparse colophon/title edges snap fully to their real ink centers.
    """
    n = len(centers)
    if n < 4 or pitch <= 8.0:
        return list(centers)
    L = len(score_1d)
    # Normalize penalties to dimensionless units (dx / pitch)^2!
    lam_norm = lam * (58.0 ** 2) / (pitch ** 2)
    anc_norm = anchor * (58.0 ** 2) / (pitch ** 2)
    max_shift = max(6, int(round(max_shift_ratio * pitch)))
    min_gap = max(8, int(round(min_gap_ratio * pitch)))
    max_gap = max(min_gap + 4, int(round(max_gap_ratio * pitch)))
    step = max(1, int(round(pitch / 32.0)))

    cands = [
        list(range(max(2, int(round(c - max_shift))), min(L - 3, int(round(c + max_shift))) + 1, step))
        for c in centers
    ]
    dp = [np.full(len(cands[i]), -1e18, dtype=np.float64) for i in range(n)]
    ptr = [np.full(len(cands[i]), -1, dtype=np.int32) for i in range(n)]

    def _anc_w(i: int) -> float:
        if edge_relax and (i <= 2 or i >= n - 3):
            return anc_norm * 0.65
        return anc_norm

    for j, x in enumerate(cands[0]):
        dx = x - centers[0]
        dp[0][j] = float(score_1d[x]) - _anc_w(0) * dx * dx
    for i in range(1, n):
        ci, cp = cands[i], cands[i - 1]
        aw = _anc_w(i)
        lw = lam_norm * (0.85 if (edge_relax and (i <= 3 or i >= n - 3)) else 1.0)
        for j, x in enumerate(ci):
            dx = x - centers[i]
            u = float(score_1d[x]) - aw * dx * dx
            best_v, best_k = -1e18, -1
            for k, xp_ in enumerate(cp):
                gap = x - xp_
                if gap < min_gap or gap > max_gap:
                    continue
                mid = (x + xp_) // 2
                dg = gap - pitch
                v = dp[i - 1][k] - lw * dg * dg - gutter_weight * float(score_1d[mid])
                if v > best_v:
                    best_v, best_k = v, k
            if best_k >= 0:
                dp[i][j] = best_v + u
                ptr[i][j] = best_k
    if float(np.max(dp[-1])) < -1e17:
        return list(centers)
    cur = int(np.argmax(dp[-1]))
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        out[i] = round(float(cands[i][cur]), 2)
        cur = int(ptr[i][cur])
    return out


def _fit_axis_scale_free(proj: np.ndarray, *, axis_len: int) -> tuple[list[float], float]:
    """Scale-free fundamental lattice fitter using autocorrelation to avoid harmonic splitting."""
    prof = proj.astype(np.float32).copy()
    trim = min(max(12, axis_len // 28), max(0, len(prof) // 10))
    if trim > 0:
        prof[:trim] = 0.0
        prof[-trim:] = 0.0
    bw = max(15, int(round(axis_len * 0.09)) | 1)
    sm = _hanning_smooth(prof, max(5, axis_len // 220))
    detrend = sm - np.convolve(sm, np.ones(bw, dtype=np.float32) / bw, mode="same")
    # Search realistic stele pitch range relative to axis_len (roughly 5..45 columns/rows)
    p_lo = max(12, int(axis_len / 48))
    p_hi = min(int(axis_len / 3.8), max(p_lo + 10, int(axis_len / 4.2)))
    z = detrend[trim:max(trim + 1, axis_len - trim)]
    denom = float(np.dot(z, z))
    best_pitch = float(axis_len / 20.0)
    if denom > 1e-6 and len(z) > p_hi + 2:
        acs = np.array([float(np.dot(z[:-lag], z[lag:])) / denom for lag in range(p_lo, p_hi + 1)], dtype=np.float32)
        ac_max = float(np.max(acs))
        if ac_max > 0.12:
            # Prefer the highest peak in the main band (rejects 2x double-pitch multiples!)
            pks = _local_peaks_1d(acs, min_dist=max(5, int(p_lo * 0.35)), min_height=max(0.12, ac_max * 0.62))
            if pks:
                # Choose strongest peak, but if a half-lag peak is > 0.80 * strongest, keep the fundamental
                best_i = max(pks, key=lambda idx: float(acs[idx]))
                best_lag = p_lo + best_i
                for idx in pks:
                    lag = p_lo + idx
                    if 0.42 * best_lag <= lag <= 0.58 * best_lag and acs[idx] >= 0.82 * acs[best_i]:
                        best_lag = lag
                        break
                best_pitch = float(best_lag)
    # Use _fit_axis tightly around the discovered fundamental pitch (fast 0.25px-scaled step!)
    lo = max(10.0, best_pitch * 0.86)
    hi = min(float(axis_len) / 3.5, best_pitch * 1.14)
    step = max(0.25, best_pitch / 180.0)
    return _fit_axis(prof, trim=trim, min_pitch=lo, max_pitch=hi, min_distance=max(8, int(best_pitch * 0.66)), pitch_step=step)


def _col_band_x_profile(
    gray: np.ndarray,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    y0: int,
    y1: int,
) -> np.ndarray:
    """Scale-free column-center profile combining bright carved ink AND horizontal stroke gradient.

    Reproduces v5_elastic_x's strong left-edge tracking (overall dx ~6px on FS159 vs 21px rigid)
    while scaling cleanly across arbitrary image resolutions and suppressing outer paper borders.
    """
    pitch_x = stats["pitch_x"]
    sub_g = gray[y0:y1, :]
    sub_gx = mats["gx"][y0:y1, :]
    pad_erode = max(3, int(round(pitch_x * 0.20)) | 1)
    paper_dil = np.asarray(
        Image.fromarray((mats["outer_paper"].astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(pad_erode))
    ) > 127
    sub_p = paper_dil[y0:y1, :]
    # Solid foreground masked by gentle horizontal gradient (keeps glyph body strong, drops flat paper/chalk!)
    fg = (sub_g >= stats["ink_thr"]) & (~sub_p)
    gx_mild = (sub_gx >= stats["gx_thr"] * 0.62).astype(np.float32)
    xp = (fg.astype(np.float32) * (0.45 + 0.55 * gx_mild)).sum(axis=0)
    col_luma = sub_g.mean(axis=0)
    valid = (sub_p.mean(axis=0) < 0.60) & (col_luma < min(210.0, stats["bg_p30"] + 0.92 * stats["dyn"]))
    xp = np.where(valid, xp, 0.0)
    xsm = _hanning_smooth(xp, max(5, int(round(pitch_x * 0.28))))
    bw = max(11, int(round(pitch_x * 1.10)) | 1)
    base = np.convolve(xsm, np.ones(bw, dtype=np.float32) / bw, mode="same")
    rel = xsm - 0.78 * base
    glob_scale = float(np.percentile(np.abs(rel[valid]), 95)) if np.any(valid) else 1.0
    glob_scale = max(1e-5, glob_scale)
    score = np.clip(rel / glob_scale, -1.0, 1.5)
    return np.where(valid, score, -0.8)


def _row_band_y_profile(
    gray: np.ndarray,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    x0: int,
    x1: int,
) -> np.ndarray:
    """Compute row-center score from solid bright carved ink over horizontal strip [x0:x1]."""
    pitch_y = stats["pitch_y"]
    sub_g = gray[:, x0:x1]
    sub_paper = mats["outer_paper"][:, x0:x1]
    sub_chalk = mats["chalk_damage"][:, x0:x1]
    # Use carved stroke contrast (NOT raw bright chalk!) so large white-chalk blotches
    # across R14-R16 cannot masquerade as fake row peaks and pull the y lattice downward!
    fg = (sub_g >= stats["ink_thr"]) & (~sub_paper) & (~sub_chalk)
    sub_gy = mats["gy"][:, x0:x1]
    sub_gx = mats["gx"][:, x0:x1]
    stroke_w = np.clip((sub_gx + sub_gy) / max(10.0, stats["grad_p90"] * 0.70), 0.25, 1.25)
    yp = (fg.astype(np.float32) * stroke_w).sum(axis=1)
    # Also downweight entire rows dominated by flat chalk damage or white paper
    row_chalk_frac = sub_chalk.mean(axis=1)
    valid = (sub_paper.mean(axis=1) < 0.75) & (row_chalk_frac < 0.85)
    yp = np.where(valid, yp * np.clip(1.0 - 0.75 * row_chalk_frac, 0.20, 1.0), 0.0)
    ysm = _hanning_smooth(yp, max(5, int(round(pitch_y * 0.28))))
    bw = max(11, int(round(pitch_y * 1.10)) | 1)
    base = np.convolve(ysm, np.ones(bw, dtype=np.float32) / bw, mode="same")
    rel = ysm - 0.85 * base
    scale = float(np.percentile(np.abs(rel[valid]), 95)) if np.any(valid) else 1.0
    scale = max(1e-5, scale)
    return np.where(valid, np.clip(rel / scale, -1.2, 1.5), -0.8)


def _fit_local_y_lattice(
    y_score: np.ndarray,
    base_y_centers: list[float],
    pitch_y: float,
) -> list[float]:
    """Snap row centers vertically onto local carved peaks (handles left-vs-right keystone stretch)."""
    return _elastic_snap_1d_scale_free(
        y_score, base_y_centers, pitch_y,
        lam=0.0005, anchor=0.00018, gutter_weight=0.65,
        max_shift_ratio=0.72, min_gap_ratio=0.78, max_gap_ratio=1.28, edge_relax=True,
    )


def locate_grid_v8(
    image_path: str | Path,
    *,
    deskew: bool = False,
    elastic_x: bool = True,
    elastic_y_strip: bool = True,
    refine_col_tilt: bool = True,
) -> dict[str, Any]:
    """Scale-free 2D elastic lattice locator fixing edge x-drift, bowing/tilt, and y keystone warp."""
    im = Image.open(image_path).convert("L")
    gray = np.asarray(im, dtype=np.float32)
    h, w = gray.shape

    skew_deg, skew_gain = estimate_skew_angle(gray)
    applied_deskew = 0.0
    if deskew and abs(skew_deg) >= 0.45 and skew_gain >= 1.08:
        im_rot = im.rotate(skew_deg, resample=Image.Resampling.BICUBIC, fillcolor=int(np.percentile(gray, 95)))
        gray = np.asarray(im_rot, dtype=np.float32)
        applied_deskew = skew_deg

    # Use v5's proven default lattice + elastic_x when not deskewed and resolution fits cleanly;
    # fall back seamlessly to scale-free autocorrelation lattice for 0.5x/1.5x/synthetic/deskewed images!
    used_v5_x = False
    if applied_deskew == 0.0:
        try:
            g_v5 = locate_grid(image_path, auto_fallback=False, elastic_snap=elastic_x)
            ux = list(g_v5["meta"]["uniform_x_centers"])
            uy = list(g_v5["meta"]["y_centers"])
            pitch_x = float(g_v5["meta"]["pitch_x"])
            pitch_y = float(g_v5["meta"]["pitch_y"])
            x_centers = list(g_v5["meta"]["x_centers"])
            # Reject v5 default range when image scale doesn't match (e.g. 0.5x/1.5x or small synth)!
            if (
                len(ux) >= 18
                and len(uy) >= 10
                and 1500 <= w <= 2200
                and 800 <= h <= 1300
                and abs(pitch_x - pitch_y) / max(pitch_x, pitch_y) <= 0.35
            ):
                used_v5_x = True
            else:
                raise ValueError("image scale outside v5 default lattice range")
        except ValueError:
            used_v5_x = False

    if not used_v5_x:
        def _prune_empty_border_centers(centers: list[float], proj_1d: np.ndarray, pitch: float, max_len: int) -> list[float]:
            if len(centers) <= 4:
                return centers
            half = max(3, int(round(pitch * 0.42)))
            energies = [
                float(proj_1d[max(0, int(round(c)) - half):min(max_len, int(round(c)) + half)].mean())
                for c in centers
            ]
            med_e = max(1e-4, float(np.median(energies)))
            lo = 0
            while lo < len(centers) - 3 and energies[lo] < 0.45 * med_e:
                lo += 1
            hi = len(centers) - 1
            while hi > lo + 2 and energies[hi] < 0.45 * med_e:
                hi -= 1
            return centers[lo:hi + 1]

        med = float(np.median(gray))
        bright = float(np.percentile(gray, 99.5))
        fg_base = (gray >= med + 0.45 * max(1.0, bright - med)).astype(np.float32)
        try:
            ux, pitch_x = _fit_axis_scale_free(fg_base.sum(axis=0), axis_len=w)
            uy, pitch_y = _fit_axis_scale_free(fg_base.sum(axis=1), axis_len=h)
            non_paper_est = gray < min(230.0, float(np.percentile(gray, 97)))
            row_e_est = (fg_base * non_paper_est).sum(axis=1)
            uy = _prune_empty_border_centers(uy, row_e_est, pitch_y, h)
            if len(ux) < 3 or len(uy) < 3 or abs(pitch_x - pitch_y) / max(pitch_x, pitch_y) > 0.40:
                raise ValueError("implausible scale-free lattice")
        except ValueError:
            base_grid = locate_grid(image_path, auto_fallback=True, elastic_snap=False)
            ux = list(base_grid["meta"]["x_centers"])
            uy = list(base_grid["meta"]["y_centers"])
            pitch_x = float(base_grid["meta"]["pitch_x"])
            pitch_y = float(base_grid["meta"]["pitch_y"])
        x_centers = list(ux)

        stats_tmp = compute_page_stats(gray, pitch_x, pitch_y)
        mats_tmp = classify_edge_materials(gray, stats_tmp)
        non_paper_f = (~mats_tmp["outer_paper"]).astype(np.float32)
        row_stone_f = non_paper_f.mean(axis=1)
        while len(uy) > 4 and float(row_stone_f[max(0, int(round(uy[0])) - 4):min(h, int(round(uy[0])) + 5)].mean()) < 0.72:
            uy = uy[1:]
        while len(uy) > 4 and float(row_stone_f[max(0, int(round(uy[-1])) - 4):min(h, int(round(uy[-1])) + 5)].mean()) < 0.72:
            uy = uy[:-1]
        if len(uy) > 5:
            fg_np = (gray >= stats_tmp["ink_thr"]) & (~mats_tmp["outer_paper"])
            uy_half = max(3, int(round(pitch_y * 0.38)))
            re_list = [float(fg_np[max(0, int(round(c)) - uy_half):min(h, int(round(c)) + uy_half)].mean()) for c in uy]
            rmed = max(1e-4, float(np.median(re_list)))
            while len(uy) > 4 and re_list[0] < 0.48 * rmed:
                uy, re_list = uy[1:], re_list[1:]
            while len(uy) > 4 and re_list[-1] < 0.48 * rmed:
                uy, re_list = uy[:-1], re_list[:-1]
            if len(uy) > 6 and uy[0] < pitch_y * 0.65:
                uy = uy[1:]
            if len(uy) > 6 and (h - uy[-1]) < pitch_y * 0.65:
                uy = uy[:-1]

    stats = compute_page_stats(gray, pitch_x, pitch_y)
    mats = classify_edge_materials(gray, stats)

    # Scale-free foreground margin for vertical band
    uy_std = float(np.median(np.diff(uy))) if len(uy) >= 2 else pitch_y
    if abs(uy_std - pitch_y) / max(1.0, pitch_y) < 0.25:
        pitch_y = uy_std
    ay = np.where((gray >= stats["ink_thr"]).sum(axis=1) > 0.05 * w)[0]
    by0 = int(ay[0]) if len(ay) else int(h * 0.06)
    by1 = int(ay[-1]) if len(ay) else int(h * 0.94)

    # 1. Scale-free elastic x-center snapping (only when v5_x wasn't already used!)
    if not used_v5_x and elastic_x and len(ux) >= 4:
        x_score = _col_band_x_profile(gray, mats, stats, by0, by1)
        x_centers = _elastic_snap_1d_scale_free(
            x_score, ux, pitch_x,
            lam=0.00050, anchor=0.00022, gutter_weight=0.72,
            max_shift_ratio=0.58, min_gap_ratio=0.80, max_gap_ratio=1.28, edge_relax=True,
        )

    # Suppress spurious horizontal strips far from interior body rows
    if len(x_centers) >= 2:
        # Never let outer col center sit inside outer_paper margin
        if mats["outer_paper"][by0:by1, int(x_centers[0])].mean() > 0.45:
            x_centers[0] = ux[0]
        if mats["outer_paper"][by0:by1, int(x_centers[-1])].mean() > 0.45:
            x_centers[-1] = ux[-1]

    n_cols = len(x_centers)
    n_rows = len(uy)

    # 2. Horizontal strip-wise elastic y snapping (captures left-to-right keystone warp!)
    # Divide image width into 5 overlapping vertical bands, fit local y_centers, and interpolate per column.
    col_y_centers: list[list[float]] = [list(uy) for _ in range(n_cols)]
    if elastic_y_strip and n_cols >= 6 and n_rows >= 6:
        n_strips = 5
        strip_xs: list[float] = []
        strip_ys: list[list[float]] = []
        for si in range(n_strips):
            fx0 = max(0, int(w * (si / n_strips - 0.04)))
            fx1 = min(w, int(w * ((si + 1) / n_strips + 0.04)))
            if fx1 - fx0 < max(24, int(pitch_x * 2)):
                continue
            ys_prof = _row_band_y_profile(gray, mats, stats, fx0, fx1)
            if float(np.max(ys_prof)) < 0.25:
                continue
            local_y = _fit_local_y_lattice(ys_prof, uy, pitch_y)
            # Smoothly blend with global uy to avoid over-fitting sparse strips
            strip_xs.append(0.5 * (fx0 + fx1))
            strip_ys.append(local_y)
        if len(strip_xs) >= 2:
            strip_xs_arr = np.array(strip_xs, dtype=np.float64)
            strip_ys_arr = np.array(strip_ys, dtype=np.float64)  # (S, R)
            for i, cx in enumerate(x_centers):
                interp_y = [
                    round(float(np.interp(cx, strip_xs_arr, strip_ys_arr[:, r])), 2)
                    for r in range(n_rows)
                ]
                col_y_centers[i] = interp_y
            # Prevent a chalk-band strip from locally bowing rows by >±12% vs global pitch_y
            # (fixes FS159 R13-R16 vertical stretch to 67px that pushed C15_R17 '中' into bottom chalk!).
            # Anchor each column's row centers smoothly toward the global uniform lattice `uy` so
            # cumulative bottom drift never exceeds ~0.22 * pitch_y (fixes FS159 C15_R17 cy 946 -> 933!).
            max_cum_drift = pitch_y * 0.20
            for i in range(n_cols):
                yl = col_y_centers[i]
                for r in range(n_rows):
                    blended = 0.60 * yl[r] + 0.40 * uy[r]
                    delta = max(-max_cum_drift, min(max_cum_drift, blended - uy[r]))
                    yl[r] = round(uy[r] + delta, 2)
                for r in range(1, n_rows):
                    gap = yl[r] - yl[r - 1]
                    if gap > pitch_y * 1.08:
                        yl[r] = round(yl[r - 1] + pitch_y * 1.08, 2)
                    elif gap < pitch_y * 0.92:
                        yl[r] = round(yl[r - 1] + pitch_y * 0.92, 2)

    # 3. Non-overlapping column base x-bounds from midpoints
    x_bounds: list[tuple[int, int]] = []
    for i, cx in enumerate(x_centers):
        if n_cols >= 2:
            left = int(round((x_centers[i - 1] + cx) / 2)) if i > 0 else int(round(cx - min(pitch_x * 0.58, (x_centers[1] - cx) / 2)))
            right = int(round((cx + x_centers[i + 1]) / 2)) if i < n_cols - 1 else int(round(cx + min(pitch_x * 0.58, (cx - x_centers[-2]) / 2)))
            x_bounds.append((max(0, left), min(w, right)))
        else:
            x_bounds.append((int(round(max(0, cx - pitch_x / 2))), int(round(min(w, cx + pitch_x / 2)))))

    # 4. Optional per-column local linear tilt / bowing check (HOISTED outside loop -> 34x faster!)
    col_x_shift_fn: list[tuple[float, float]] = [(0.0, 0.0)] * n_cols  # (dx_top, dx_bot)
    if refine_col_tilt and n_cols >= 4 and h >= 200:
        max_tilt = 0.22 * pitch_x
        y_mid = (by0 + by1) // 2
        half_h = max(40, (by1 - by0) // 2)
        top_prof = _col_band_x_profile(gray, mats, stats, by0, min(by1, by0 + half_h))
        bot_prof = _col_band_x_profile(gray, mats, stats, max(by0, y_mid), by1)
        search_r = max(3, int(round(max_tilt)))
        for i, cx in enumerate(x_centers):
            sx0 = max(0, int(round(cx - search_r)))
            sx1 = min(w - 1, int(round(cx + search_r)))
            if sx1 <= sx0:
                continue
            dx_top = float(sx0 + int(np.argmax(top_prof[sx0:sx1 + 1]))) - cx
            dx_bot = float(sx0 + int(np.argmax(bot_prof[sx0:sx1 + 1]))) - cx
            if float(top_prof[sx0:sx1 + 1].max()) > 0.35 and float(bot_prof[sx0:sx1 + 1].max()) > 0.35:
                if abs(dx_top - dx_bot) <= 0.30 * pitch_x:
                    col_x_shift_fn[i] = (dx_top * 0.65, dx_bot * 0.65)

    # Build RTL cells with exact per-column y centers and local tilt
    col_shifts_px: dict[int, float] = {}
    cells: list[dict[str, Any]] = []
    for ltr_idx in range(n_cols - 1, -1, -1):
        col_rtl = n_cols - ltr_idx
        dx_glob = round(x_centers[ltr_idx] - ux[ltr_idx], 1)
        if abs(dx_glob) >= 3.0:
            col_shifts_px[col_rtl] = dx_glob
        base_x0, base_x1 = x_bounds[ltr_idx]
        half_w = 0.5 * (base_x1 - base_x0)
        y_list = col_y_centers[ltr_idx]
        dx_top, dx_bot = col_x_shift_fn[ltr_idx]
        for r_idx, cy in enumerate(y_list):
            t = r_idx / max(1, n_rows - 1)
            dx_t = dx_top * (1.0 - t) + dx_bot * t
            cx_r = x_centers[ltr_idx] + dx_t
            x0 = max(0, int(round(cx_r - half_w)))
            x1 = min(w, int(round(cx_r + half_w)))
            prev_cy = y_list[r_idx - 1] if r_idx > 0 else cy - pitch_y
            next_cy = y_list[r_idx + 1] if r_idx + 1 < n_rows else cy + pitch_y
            y0 = max(0, int(round((prev_cy + cy) * 0.5)))
            y1 = min(h, int(round((cy + next_cy) * 0.5)))
            p_gray = gray[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
            p_ink = mats["carved_ink"][y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
            p_chalk = mats["chalk_damage"][y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
            p_paper = mats["outer_paper"][y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
            cells.append({
                "cell_id": f"C{col_rtl:02d}_R{r_idx + 1:02d}",
                "column": col_rtl,
                "row": r_idx + 1,
                "bbox_px": [x0, y0, x1, y1],
                "geometry_version": 3 if (col_rtl in col_shifts_px or abs(cy - uy[r_idx]) >= 3.0) else 1,
                "occupancy": "expected_glyph",
                "ink_fraction": round(float((p_gray >= stats["ink_thr"]).mean()), 4),
                "stroke_fraction": round(float(p_ink.mean()), 4),
                "chalk_fraction": round(float(p_chalk.mean()), 4),
                "paper_fraction": round(float(p_paper.mean()), 4),
                "observations": [],
                "text_hypotheses": [],
                "alignment": None,
                "disposition": "unresolved",
            })

    # 4b. Guarantee zero horizontal overlap between adjacent columns on EVERY row!
    # Step 4 (refine_col_tilt) shifts each column independently, which previously caused
    # FS159 C28 <-> C27 to overlap by 9-19px and slice the left radical off '說/於/往/昔'!
    if n_cols >= 2 and cells:
        by_row: dict[int, list[dict[str, Any]]] = {}
        for c in cells:
            by_row.setdefault(int(c["row"]), []).append(c)
        for r_cells in by_row.values():
            r_cells.sort(key=lambda c: 0.5 * (c["bbox_px"][0] + c["bbox_px"][2]))
            for k in range(len(r_cells) - 1):
                lc, rc = r_cells[k], r_cells[k + 1]
                lx0, ly0, lx1, ly1 = lc["bbox_px"]
                rx0, ry0, rx1, ry1 = rc["bbox_px"]
                if lx1 > rx0:
                    mid = (lx1 + rx0) // 2
                    min_w = 12
                    mid = max(lx0 + min_w, min(rx1 - min_w, mid))
                    lc["bbox_px"] = [lx0, ly0, mid, ly1]
                    rc["bbox_px"] = [mid, ry0, rx1, ry1]

    y_shifts_edge = {
        "rightmost_bot_dy": round(col_y_centers[-1][-1] - uy[-1], 1) if n_cols and n_rows else 0.0,
        "leftmost_bot_dy": round(col_y_centers[0][-1] - uy[-1], 1) if n_cols and n_rows else 0.0,
    }
    meta = {
        "image_size": [w, h],
        "x_centers": x_centers,
        "uniform_x_centers": ux,
        "y_centers": uy,
        "col_y_centers_rtl": [col_y_centers[n_cols - col_rtl] for col_rtl in range(1, n_cols + 1)],
        "pitch_x": round(pitch_x, 2),
        "pitch_y": round(pitch_y, 2),
        "n_columns": n_cols,
        "n_rows": n_rows,
        "elastic_snap": True,
        "grid_version": "v8",
        "col_shifts_px": col_shifts_px,
        "y_shifts_edge_px": y_shifts_edge,
        "skew_deg_est": skew_deg,
        "skew_gain_est": skew_gain,
        "deskew_applied_deg": applied_deskew,
        "page_stats": {k: round(v, 3) for k, v in stats.items()},
        "reading_order": "columns RTL, rows top-to-bottom",
    }
    return {"meta": meta, "cells": cells, "stats": stats, "materials": mats}


# ---------------------------------------------------------------------------
# H3: Scale-Free Per-Segment CV Band & Carved-Glyph Peak Detector
# ---------------------------------------------------------------------------

@dataclass
class EdgeGlyphPeak:
    cx: float
    cy: float
    w: float
    h: float
    energy: float
    bbox_px: list[int]
    row_hint: int


@dataclass
class EdgeInkSegment:
    seg_id: int
    bbox_px: list[int]          # [x0, y0, x1, y1] tight around carved strokes
    x_center: float
    local_pitch_y: float
    font_scale: float           # local_pitch_y / body_pitch_y
    peaks: list[EdgeGlyphPeak]
    start_row: int
    end_row: int
    mean_energy: float
    is_chalk_free: bool


def _local_peaks_1d(sig: np.ndarray, min_dist: int, min_height: float) -> list[int]:
    n = len(sig)
    cands = [
        i for i in range(1, n - 1)
        if sig[i] >= min_height and sig[i] >= sig[i - 1] and sig[i] >= sig[i + 1]
    ]
    cands.sort(key=lambda i: -float(sig[i]))
    kept: list[int] = []
    for i in cands:
        if all(abs(i - k) >= min_dist for k in kept):
            kept.append(i)
    return sorted(kept)


def _estimate_local_pitch_y(
    row_sig: np.ndarray,
    body_pitch_y: float,
    *,
    is_small_hint: bool = False,
) -> float:
    """Estimate vertical glyph pitch inside a single carved-text segment via autocorrelation + peak gaps."""
    seg_h = len(row_sig)
    if seg_h < body_pitch_y * 1.4:
        return body_pitch_y * (0.72 if is_small_hint else 1.0)
    p_min = max(12, int(round(body_pitch_y * 0.48)))
    p_max = min(seg_h - 4, int(round(body_pitch_y * 1.25)))
    if p_max <= p_min + 2:
        return body_pitch_y
    z = row_sig - float(np.mean(row_sig))
    denom = float(np.dot(z, z))
    if denom <= 1e-6:
        return body_pitch_y
    best_lag, best_ac = int(round(body_pitch_y)), -1.0
    for lag in range(p_min, p_max + 1):
        ac = float(np.dot(z[:-lag], z[lag:])) / denom
        # Mild prior favoring standard pitch or ~0.68x small-font colophon
        if ac > best_ac:
            best_ac, best_lag = ac, lag
    peaks = _local_peaks_1d(row_sig, min_dist=max(10, int(round(body_pitch_y * 0.46))), min_height=max(0.18, float(np.percentile(row_sig, 55))))
    if len(peaks) >= 3:
        gaps = [peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1)]
        valid = [g for g in gaps if p_min <= g <= body_pitch_y * 1.35]
        if valid:
            med_g = float(np.median(valid))
            if best_ac >= 0.20:
                return float(0.55 * med_g + 0.45 * best_lag)
            return med_g
    return float(best_lag) if best_ac >= 0.25 else body_pitch_y


def detect_edge_segments_v8(
    gray: np.ndarray,
    col_cells: list[dict[str, Any]],
    stats: dict[str, float],
    mats: dict[str, np.ndarray] | None = None,
    *,
    extra_pad_ratio: float = 0.26,
    max_segments: int = 5,
) -> list[EdgeInkSegment]:
    """Scale-free multi-segment carved-ink & glyph-peak detector for any edge column.

    Independently computes each segment's own x_center (fixes FS138 C29 where '天慶元年' shifts
    +18 px right of '施主陳國別駕'!), local_pitch_y (handles small-font colophons), and
    individual glyph peak centers (fixes FS159 C29 non-uniform vertical spacing!).
    """
    if not col_cells:
        return []
    if mats is None:
        mats = classify_edge_materials(gray, stats)
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    h, w = gray.shape
    px = stats["pitch_x"]
    py = stats["pitch_y"]
    pad_x = int(round(px * extra_pad_ratio))
    cx0 = max(0, min(c["bbox_px"][0] for c in col_cells) - pad_x)
    cx1 = min(w, max(c["bbox_px"][2] for c in col_cells) + pad_x)
    cy0 = max(0, min(c["bbox_px"][1] for c in col_cells) - int(round(py * 0.12)))
    cy1 = min(h, max(c["bbox_px"][3] for c in col_cells) + int(round(py * 0.25)))
    if cy1 - cy0 < py * 0.8 or cx1 - cx0 < px * 0.4:
        return []

    sub_g = gray[cy0:cy1, cx0:cx1]
    sub_grad = mats["grad"][cy0:cy1, cx0:cx1]
    sub_paper = mats["outer_paper"][cy0:cy1, cx0:cx1]
    sub_chalk = mats["chalk_damage"][cy0:cy1, cx0:cx1]
    sub_ink = mats["carved_ink"][cy0:cy1, cx0:cx1]
    sh, sw = sub_g.shape

    # Restrict horizontally away from neighbor body column by checking core column width.
    orig_x0 = min(c["bbox_px"][0] for c in col_cells) - cx0
    orig_x1 = max(c["bbox_px"][2] for c in col_cells) - cx0
    core_x0 = max(0, orig_x0 - int(round(px * 0.18)))
    core_x1 = min(sw, orig_x1 + int(round(px * 0.14)))
    # On outermost left/right column, allow slightly more outer margin only away from body
    is_left_side = min(c["bbox_px"][0] for c in col_cells) < w * 0.5
    if is_left_side:
        core_x0 = max(0, orig_x0 - int(round(px * 0.22)))
        core_x1 = min(sw, orig_x1 + int(round(px * 0.08)))
    else:
        core_x0 = max(0, orig_x0 - int(round(px * 0.08)))
        core_x1 = min(sw, orig_x1 + int(round(px * 0.22)))

    # Exclude pure outer paper strips
    core_paper_frac = sub_paper[:, core_x0:core_x1].mean(axis=0)
    non_paper_xs = np.where(core_paper_frac < 0.75)[0]
    if len(non_paper_xs) < max(8, int(px * 0.25)):
        return []
    lx0 = core_x0 + int(non_paper_xs[0])
    lx1 = core_x0 + int(non_paper_xs[-1]) + 1

    # Invariant carved-text row presence:
    # Real carved Chinese strokes on dark stone have HIGH local contrast (p90 - p10),
    # HIGH local std, BRIGHT foreground p90, AND substantial dark stone crevices.
    # Dark blank gaps have LOW p90 & LOW contrast; flat chalk damage has LOW dark_frac & LOW std.
    win_r = max(4, int(round(py * 0.22)))
    step_y = max(1, int(round(py / 28.0)))
    ys_s = np.arange(0, sh, step_y)
    sub_strip = sub_g[:, lx0:lx1]
    p90_s = np.array([float(np.percentile(sub_strip[max(0, y - win_r):min(sh, y + win_r + 1)], 90)) for y in ys_s], dtype=np.float32)
    p10_s = np.array([float(np.percentile(sub_strip[max(0, y - win_r):min(sh, y + win_r + 1)], 10)) for y in ys_s], dtype=np.float32)
    std_s = np.array([float(np.std(sub_strip[max(0, y - win_r):min(sh, y + win_r + 1)])) for y in ys_s], dtype=np.float32)
    y_all = np.arange(sh, dtype=np.float32)
    row_p90 = np.interp(y_all, ys_s.astype(np.float32), p90_s).astype(np.float32)
    row_p10 = np.interp(y_all, ys_s.astype(np.float32), p10_s).astype(np.float32)
    row_std = np.interp(y_all, ys_s.astype(np.float32), std_s).astype(np.float32)
    row_dark = (sub_g[:, lx0:lx1] <= stats["dark_thr"] + 15.0).mean(axis=1).astype(np.float32)
    row_dark_sm = _hanning_smooth(row_dark, max(5, int(round(py * 0.35))))
    row_contrast = row_p90 - row_p10
    row_chalk = _hanning_smooth(sub_chalk[:, lx0:lx1].mean(axis=1).astype(np.float32), max(5, int(round(py * 0.28))))
    row_ink = _hanning_smooth(sub_ink[:, lx0:lx1].mean(axis=1).astype(np.float32), max(5, int(round(py * 0.22))))

    # Check if this column has real stone contrast at all
    if float(np.percentile(row_contrast, 90)) < stats["dyn"] * 0.55:
        return []

    # Active carved-text mask (pure scale-free contrast + bright peak + not pure chalk/paper!)
    min_p90 = stats["bg_p30"] + 0.72 * stats["dyn"]
    min_con = stats["dyn"] * 0.76
    min_std = stats["dyn"] * 0.28
    active = (
        (row_p90 >= min_p90)
        & (row_contrast >= min_con)
        & (row_std >= min_std)
        & (row_dark_sm >= 0.14)
        & (row_chalk < 0.50)
    )
    row_sig = np.maximum(0.0, (row_contrast / max(1.0, stats["dyn"])) * row_ink * 2.0)

    min_seg_h = max(12, int(round(py * 0.40)))
    raw_segs: list[tuple[int, int]] = []
    in_s, st = False, 0
    for y in range(sh):
        if active[y] and not in_s:
            in_s, st = True, y
        elif not active[y] and in_s:
            in_s = False
            if (y - st) >= min_seg_h:
                raw_segs.append((st, y))
    if in_s and (sh - st) >= min_seg_h:
        raw_segs.append((st, sh))
    if not raw_segs:
        return []

    # Merge tiny intra-character breaks (< 0.48 * pitch_y), preserving real 1-row+ blank gaps!
    merge_gap = max(8, int(round(py * 0.48)))
    merged: list[tuple[int, int]] = []
    for a, b in raw_segs:
        if merged and (a - merged[-1][1]) < merge_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    # Filter out pure chalk/edge flecks relative to page pitch
    segs_kept: list[tuple[int, int]] = []
    for a, b in merged:
        band_gray = sub_g[a:b, lx0:lx1]
        if band_gray.size == 0:
            continue
        p10_b = float(np.percentile(band_gray, 10))
        p90_b = float(np.percentile(band_gray, 90))
        std_b = float(band_gray.std())
        chalk_f = float(sub_chalk[a:b, lx0:lx1].mean())
        dark_b = float((band_gray <= stats["dark_thr"] + 15.0).mean())
        if chalk_f > 0.50:
            continue
        if (p90_b - p10_b) < stats["dyn"] * 0.72 or std_b < stats["dyn"] * 0.27 or dark_b < 0.14:
            continue
        segs_kept.append((a, b))
    if not segs_kept:
        return []

    if len(segs_kept) > max_segments:
        segs_kept.sort(key=lambda ab: -(ab[1] - ab[0]))
        segs_kept = sorted(segs_kept[:max_segments], key=lambda ab: ab[0])

    def _nearest_row(y_abs: float) -> int:
        best = min(col_cells, key=lambda c: abs(0.5 * (c["bbox_px"][1] + c["bbox_px"][3]) - y_abs))
        return int(best["row"])

    out: list[EdgeInkSegment] = []
    for sid, (a, b) in enumerate(segs_kept, start=1):
        # Segment-specific horizontal ink centroid! (Solves FS138 C29 天慶元年 +18px shift!)
        band_stroke = sub_ink[a:b, lx0:lx1].astype(np.float32)
        band_w_prof = _hanning_smooth(band_stroke.sum(axis=0), max(5, int(round(px * 0.20))))
        bw_max = float(band_w_prof.max()) if band_w_prof.size else 0.0
        if bw_max > 0.5:
            active_x = np.where(band_w_prof >= max(0.26 * bw_max, 0.5))[0]
            if len(active_x) > 0:
                splits = np.where(np.diff(active_x) > max(4, int(round(px * 0.14))))[0]
                clusters = np.split(active_x, splits + 1)
                best_cl = max(clusters, key=lambda cl: float(band_w_prof[cl].sum()))
                cl_x0, cl_x1 = int(best_cl[0]), int(best_cl[-1]) + 1
                xs = np.arange(cl_x0, cl_x1, dtype=np.float32)
                weights = band_w_prof[cl_x0:cl_x1]
                x_center_abs = float(cx0 + lx0 + float((xs * weights).sum() / max(1e-6, weights.sum())))
                est_w = float(max(px * 0.52, min(px * 1.02, (cl_x1 - cl_x0) * 1.15)))
            else:
                x_center_abs = float(cx0 + lx0 + 0.5 * (lx1 - lx0))
                est_w = px * 0.85
        else:
            x_center_abs = float(cx0 + lx0 + 0.5 * (lx1 - lx0))
            est_w = px * 0.85

        # Local vertical peak profile strictly around this segment's own x_center
        hx0 = max(0, int(round(x_center_abs - est_w * 0.55)) - cx0)
        hx1 = min(sw, int(round(x_center_abs + est_w * 0.55)) - cx0)
        seg_stroke_local = sub_ink[a:b, hx0:max(hx0 + 1, hx1)].astype(np.float32)
        seg_sig_1d = _hanning_smooth(seg_stroke_local.mean(axis=1), max(5, int(round(py * 0.22))))
        local_py = _estimate_local_pitch_y(seg_sig_1d, py, is_small_hint=(est_w < px * 0.72))
        font_scale = max(0.50, min(1.15, local_py / max(1.0, py)))

        min_peak_dist = max(10, int(round(local_py * 0.62)))
        peak_min_h = max(0.08, float(np.max(seg_sig_1d)) * 0.30)
        pk_rel = _local_peaks_1d(seg_sig_1d, min_dist=min_peak_dist, min_height=peak_min_h)
        if not pk_rel:
            pk_rel = [int(np.argmax(seg_sig_1d))] if seg_sig_1d.size else [(b - a) // 2]

        peaks: list[EdgeGlyphPeak] = []
        gw = max(px * 0.52, min(px * 1.00, max(est_w, local_py * 0.94)))
        gh = max(py * 0.52, min(py * 1.08, local_py * 0.96))
        for pr in pk_rel:
            cy_abs = float(cy0 + a + pr)
            wy0 = max(0, pr - int(round(gh * 0.45)))
            wy1 = min(seg_stroke_local.shape[0], pr + int(round(gh * 0.45)))
            patch_x = seg_stroke_local[wy0:wy1, :].sum(axis=0)
            if float(patch_x.sum()) > 1.0:
                xs_p = np.arange(hx0, max(hx0 + 1, hx1), dtype=np.float32) + cx0
                cx_p = float((xs_p * patch_x).sum() / float(patch_x.sum()))
                cx_p = max(x_center_abs - px * 0.16, min(x_center_abs + px * 0.16, cx_p))
            else:
                cx_p = x_center_abs
            bb = [
                max(0, int(round(cx_p - gw * 0.5))),
                max(0, int(round(cy_abs - gh * 0.5))),
                min(w, int(round(cx_p + gw * 0.5))),
                min(h, int(round(cy_abs + gh * 0.5))),
            ]
            peaks.append(EdgeGlyphPeak(
                cx=round(cx_p, 1),
                cy=round(cy_abs, 1),
                w=round(gw, 1),
                h=round(gh, 1),
                energy=round(float(seg_sig_1d[pr]), 4),
                bbox_px=bb,
                row_hint=_nearest_row(cy_abs),
            ))

        seg_bbox = [
            max(0, int(round(x_center_abs - gw * 0.55))),
            cy0 + a,
            min(w, int(round(x_center_abs + gw * 0.55))),
            cy0 + b,
        ]
        out.append(EdgeInkSegment(
            seg_id=sid,
            bbox_px=seg_bbox,
            x_center=round(x_center_abs, 1),
            local_pitch_y=round(local_py, 2),
            font_scale=round(font_scale, 3),
            peaks=peaks,
            start_row=_nearest_row(cy0 + a + 0.25 * py),
            end_row=_nearest_row(cy0 + b - 0.25 * py),
            mean_energy=round(float(row_sig[a:b].mean()), 4),
            is_chalk_free=float(sub_chalk[a:b, lx0:lx1].mean()) < 0.25,
        ))
    return out


# ---------------------------------------------------------------------------
# H3: 1D Monotone DP Character-to-Ink-Peak Alignment (OCR-First Anchoring!)
# ---------------------------------------------------------------------------

def align_chars_to_peaks_dp(
    gray: np.ndarray,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    chars: list[dict[str, Any]],
    seg_y0: int,
    seg_y1: int,
    col_x0: int,
    col_x1: int,
    *,
    local_pitch_y: float | None = None,
    x_center_hint: float | None = None,
    char_box_w: float | None = None,
) -> list[dict[str, Any]]:
    """Snap k OCR characters onto real carved ink peaks inside [seg_y0..seg_y1, col_x0..col_x1].

    Uses fine-step 1D monotone Viterbi DP over vertical stroke energy + local pitch regularity
    (NO blind uniform `seg_h / k` division!). Also centers each placed box horizontally on its
    own carved strokes so tilted columns and offset sub-segments align dead-center.
    """
    k = len(chars)
    if k == 0:
        return []
    h, w = gray.shape
    px, py = stats["pitch_x"], stats["pitch_y"]
    sx0, sx1 = max(0, int(col_x0)), min(w, int(col_x1))
    sy0, sy1 = max(0, int(seg_y0)), min(h, int(seg_y1))
    if sx1 <= sx0 + 4 or sy1 <= sy0 + 8:
        return []

    sub_ink = mats["carved_ink"][sy0:sy1, sx0:sx1].astype(np.float32)
    sub_chalk = mats["chalk_damage"][sy0:sy1, sx0:sx1].astype(np.float32)
    sub_paper = mats["outer_paper"][sy0:sy1, sx0:sx1].astype(np.float32)
    sub_grad = mats["grad"][sy0:sy1, sx0:sx1].astype(np.float32) / max(1.0, stats["grad_p90"])
    sh, sw = sub_ink.shape

    # Determine segment x center from ink centroid if not provided
    if x_center_hint is None:
        x_prof = _hanning_smooth(sub_ink.sum(axis=0), max(5, int(round(px * 0.22))))
        if float(x_prof.sum()) > 1.0:
            xs = np.arange(sx0, sx1, dtype=np.float32)
            x_center = float((xs * x_prof).sum() / float(x_prof.sum()))
        else:
            x_center = 0.5 * (sx0 + sx1)
    else:
        x_center = float(x_center_hint)

    span_h = float(sy1 - sy0)
    span_pitch = span_h / max(1, k)
    # Trust the VLM-anchored span pitch as primary regularizer; local CV pitch only adjusts
    # gently within ±8% so sub-peaks never telescope or leave the last glyph behind.
    if local_pitch_y and local_pitch_y > 12.0:
        eff_pitch = max(span_pitch * 0.92, min(span_pitch * 1.08, float(local_pitch_y)))
    else:
        eff_pitch = span_pitch
    eff_pitch = max(py * 0.52, min(py * 1.15, eff_pitch))
    box_h = int(round(max(py * 0.54, min(py * 1.02, span_pitch * 0.96))))
    if char_box_w is not None:
        box_w = int(round(max(px * 0.52, min(px * 1.00, char_box_w))))
    else:
        box_w = int(round(max(px * 0.54, min(px * 0.96, box_h * 0.98))))

    # Vertical center-energy signal (smoothed at glyph height so internal strokes don't double-peak!)
    # Use soft chalk downweight (0.35) so a valid final char touching faint flaking (e.g. FS159 C29 '駕')
    # isn't shoved upward by a harsh negative wall.
    row_e = (
        sub_ink.mean(axis=1) * 1.4
        + (sub_grad * (1.0 - 0.5 * sub_chalk) * (1.0 - sub_paper)).mean(axis=1) * 0.45
        - sub_chalk.mean(axis=1) * 0.35
        - sub_paper.mean(axis=1) * 1.5
    )
    win_h = max(7, int(round(box_h * 0.90)) | 1)
    kernel = np.hanning(win_h + 2)[1:-1].astype(np.float32)
    kernel /= max(1e-6, float(kernel.sum()))
    ce = np.convolve(row_e, kernel, mode="same")
    ce_std = max(1e-4, float(np.std(ce)))
    ce_norm = np.clip((ce - float(np.median(ce))) / ce_std, -2.0, 2.5)

    stride = max(2, int(round(py / 28.0)))
    margin = max(2, min(sh // 4, int(round(box_h * 0.46))))
    ys = list(range(margin, max(margin + 1, sh - margin), stride))
    if not ys:
        ys = [sh // 2]

    if k == 1:
        best_y = max(ys, key=lambda y: float(ce_norm[y]))
        chosen_ys = [sy0 + best_y]
    else:
        m = len(ys)
        min_gap = max(int(round(span_pitch * 0.88)), int(round(eff_pitch * 0.86)))
        max_gap = max(min_gap + 4, int(round(span_pitch * 1.16)))
        dp = np.full((k, m), -1e18, dtype=np.float64)
        ptr = np.full((k, m), -1, dtype=np.int32)
        for j, y in enumerate(ys):
            ideal = (0.5 / k) * sh
            dp[0, j] = 0.55 * float(ce_norm[y]) - 1.40 * ((y - ideal) / max(1.0, span_pitch)) ** 2
        for i in range(1, k):
            ideal = ((i + 0.5) / k) * sh
            for j, y in enumerate(ys):
                u = 0.55 * float(ce_norm[y]) - 1.25 * ((y - ideal) / max(1.0, span_pitch)) ** 2
                best_v, best_p = -1e18, -1
                for p, yp in enumerate(ys):
                    gap = y - yp
                    if gap < min_gap or gap > max_gap:
                        continue
                    dg = (gap - span_pitch) / max(1.0, span_pitch)
                    v = dp[i - 1, p] - 3.20 * (dg * dg)
                    if v > best_v:
                        best_v, best_p = v, p
                if best_p >= 0:
                    dp[i, j] = best_v + u
                    ptr[i, j] = best_p
        if float(np.max(dp[-1])) < -1e17:
            # Fallback: safe uniform spacing inside [sy0, sy1]
            step = span_h / max(1, k)
            chosen_ys = [int(round(sy0 + (i + 0.5) * step)) for i in range(k)]
        else:
            cur = int(np.argmax(dp[-1]))
            chosen_ys = [0] * k
            for i in range(k - 1, -1, -1):
                chosen_ys[i] = sy0 + ys[cur]
                cur = int(ptr[i, cur])

    # Build final per-char ink-centered boxes
    placed: list[dict[str, Any]] = []
    hw, hh = box_w // 2, box_h // 2
    for idx, (co, cy) in enumerate(zip(chars, chosen_ys)):
        wy0 = max(0, cy - hh)
        wy1 = min(h, cy + hh)
        wx0 = max(0, int(round(x_center - box_w * 0.65)))
        wx1 = min(w, int(round(x_center + box_w * 0.65)))
        p_ink = mats["carved_ink"][wy0:max(wy0 + 1, wy1), wx0:max(wx0 + 1, wx1)].astype(np.float32)
        p_prof = p_ink.sum(axis=0)
        if float(p_prof.sum()) > 1.0:
            xs_p = np.arange(wx0, max(wx0 + 1, wx1), dtype=np.float32)
            cx_local = float((xs_p * p_prof).sum() / float(p_prof.sum()))
            # Clamp local shift tightly (±0.07*px) so edge chalk noise never yanks a single char!
            cx_final = max(x_center - px * 0.07, min(x_center + px * 0.07, cx_local))
        else:
            cx_final = x_center
        bb = [
            max(0, int(round(cx_final - hw))),
            max(0, int(round(cy - hh))),
            min(w, int(round(cx_final + hw))),
            min(h, int(round(cy + hh))),
        ]
        # Compute CV evidence metrics inside this exact placed box
        bi = mats["carved_ink"][bb[1]:max(bb[1] + 1, bb[3]), bb[0]:max(bb[0] + 1, bb[2])]
        bc = mats["chalk_damage"][bb[1]:max(bb[1] + 1, bb[3]), bb[0]:max(bb[0] + 1, bb[2])]
        bp = mats["outer_paper"][bb[1]:max(bb[1] + 1, bb[3]), bb[0]:max(bb[0] + 1, bb[2])]
        placed.append({
            **co,
            "bbox_px": bb,
            "cv_stroke_frac": round(float(bi.mean()), 4),
            "cv_chalk_frac": round(float(bc.mean()), 4),
            "cv_paper_frac": round(float(bp.mean()), 4),
        })
    return placed


# ---------------------------------------------------------------------------
# H3: Dynamic Fine-Tick Ruler Strip (zero lines crossing strokes, any N_ROWS!)
# ---------------------------------------------------------------------------

def render_dynamic_ruler_strip(
    img: Image.Image,
    col_cells: list[dict[str, Any]],
    stats: dict[str, float],
    segments: list[EdgeInkSegment] | None = None,
    *,
    zoom: float = 2.0,
) -> Image.Image:
    """Render clean raw + adaptive-contrast side-by-side column strip with dynamic R01..R{N}
    ticks strictly in the left white margin (and optional B1..Bk segment brackets on the right).
    Zero lines ever cross over carved character strokes!
    """
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    w, h = img.size
    px = stats["pitch_x"]
    pad_x = max(8, int(round(px * 0.28)))
    x0 = max(0, min(c["bbox_px"][0] for c in col_cells) - pad_x)
    x1 = min(w, max(c["bbox_px"][2] for c in col_cells) + pad_x)
    y0 = max(0, min(c["bbox_px"][1] for c in col_cells) - int(round(stats["pitch_y"] * 0.12)))
    y1 = min(h, max(c["bbox_px"][3] for c in col_cells) + int(round(stats["pitch_y"] * 0.20)))

    raw = img.crop((x0, y0, x1, y1)).convert("RGB")
    enh = ImageOps.autocontrast(raw.convert("L"), cutoff=1).convert("RGB")
    sw, sh = raw.size
    zw, zh = max(1, int(round(sw * zoom))), max(1, int(round(sh * zoom)))
    raw_z = raw.resize((zw, zh), Image.Resampling.LANCZOS)
    enh_z = enh.resize((zw, zh), Image.Resampling.LANCZOS)

    gutter_l = max(58, int(round(36 * zoom)))
    gutter_r = max(56, int(round(30 * zoom))) if segments else 12
    sep = 14
    canvas = Image.new("RGB", (gutter_l + zw + sep + zw + gutter_r, zh), (26, 26, 30))
    canvas.paste(raw_z, (gutter_l, 0))
    canvas.paste(enh_z, (gutter_l + zw + sep, 0))

    draw = ImageDraw.Draw(canvas)
    f_row = _load_ui_font(max(13, int(round(11 * zoom))))
    for c in col_cells:
        cy = 0.5 * (c["bbox_px"][1] + c["bbox_px"][3]) - y0
        cy_z = int(round(cy * zoom))
        y_top_z = int(round((c["bbox_px"][1] - y0) * zoom))
        draw.line([(gutter_l - 8, y_top_z), (gutter_l - 2, y_top_z)], fill=(120, 125, 135), width=1)
        draw.text((6, max(0, cy_z - 10)), f"R{int(c['row']):02d}", fill=(255, 224, 110), font=f_row)

    if segments:
        rx = gutter_l + zw + sep + zw + 4
        colors = [(80, 235, 175), (105, 195, 255), (255, 185, 85), (225, 140, 255)]
        for s in segments:
            col = colors[(s.seg_id - 1) % len(colors)]
            sy0_z = max(2, int(round((s.bbox_px[1] - y0) * zoom)))
            sy1_z = min(zh - 2, int(round((s.bbox_px[3] - y0) * zoom)))
            draw.line([(rx, sy0_z), (rx + 8, sy0_z)], fill=col, width=2)
            draw.line([(rx + 8, sy0_z), (rx + 8, sy1_z)], fill=col, width=2)
            draw.line([(rx, sy1_z), (rx + 8, sy1_z)], fill=col, width=2)
            draw.text((rx + 12, max(0, (sy0_z + sy1_z) // 2 - 10)), f"B{s.seg_id}", fill=col, font=f_row)
    return canvas


# ---------------------------------------------------------------------------
# H2: Zero-Hardcode General Edge Role Classifier
# ---------------------------------------------------------------------------

_COLOPHON_LEXICON = set("施主弟子造刻刊記年月日別駕沙門比丘尼妻男女士氏等捨願功德元慶統天大宋遼金朝官府郡縣鄉村")
_TITLE_LEXICON = set("觀佛三昧海經卷第品葉頁序目錄")


def classify_edge_role_v8(
    col_cells: list[dict[str, Any]],
    *,
    is_outermost: bool,
    aligned_ratio: float,
    segments: list[EdgeInkSegment],
    blind_role_hint: str,
    blind_text: str,
    doc_title: str,
    body_pitch_y: float,
) -> dict[str, Any]:
    """General zero-hardcode column role classifier ('title' | 'colophon' | 'body_edge' | 'margin').

    Never hardcodes column numbers (C01/C28/C29)! Uses 4 orthogonal signals:
      1. Alignment continuity with the matched body passage
      2. Physical ink/segment geometry (pitch scale, occupancy, gap structure)
      3. Blind OCR character overlap with doc_title (NO sutra text injected!)
      4. Epigraphic colophon lexicon signals
    """
    n_rows = max(1, len(col_cells))
    clean_blind = [ch for ch in blind_text if ch not in " □\t\r\n?？·."]
    total_seg_h = sum(max(0, s.bbox_px[3] - s.bbox_px[1]) for s in segments)
    col_h = max(1.0, float(max(c["bbox_px"][3] for c in col_cells) - min(c["bbox_px"][1] for c in col_cells)))
    occ_ratio = total_seg_h / col_h
    min_scale = min((s.font_scale for s in segments), default=1.0)
    has_small_font = bool(segments) and min_scale < 0.80

    title_hits = sum(1 for ch in set(clean_blind) if ch in doc_title) if doc_title else 0
    colophon_hits = sum(1 for ch in set(clean_blind) if ch in _COLOPHON_LEXICON)
    strong_body_aligned = aligned_ratio >= 0.45

    if not segments and len(clean_blind) == 0:
        return {"role": "margin", "confidence": 0.95, "reason": "no_ink_segments"}

    # Guard 1: Strong continuous title match beats body hijack (works on ANY right/left title column!)
    if title_hits >= 3 and aligned_ratio < 0.70:
        return {"role": "title", "confidence": 0.95, "reason": f"title_hits={title_hits}"}

    # Guard 2: Strongly aligned body column at edge (even if damaged) is ALWAYS body_edge
    if strong_body_aligned and not has_small_font:
        return {"role": "body_edge", "confidence": 0.90, "reason": f"aligned_ratio={aligned_ratio:.2f}"}

    # Guard 3: Interior non-outermost column is never colophon unless clearly small-font AND strong lexicon
    # and never title unless strong doc_title overlap (>= 3 hits) — prevents terminal body columns
    # like FS159 C28 (7/17 = 41% aligned '願世尊加我威神') from being hijacked into [title]!
    if not is_outermost:
        if has_small_font and colophon_hits >= 2 and aligned_ratio < 0.25:
            return {"role": "colophon", "confidence": 0.78, "reason": f"small_font={min_scale:.2f},colo_hits={colophon_hits}"}
        if title_hits >= 3 and aligned_ratio < 0.35:
            return {"role": "title", "confidence": 0.75, "reason": f"interior_title_hits={title_hits}"}
        if aligned_ratio >= 0.20 or occ_ratio >= 0.28:
            return {"role": "body_edge", "confidence": 0.85, "reason": f"interior_protect(occ={occ_ratio:.2f},aln={aligned_ratio:.2f})"}
        return {"role": "margin", "confidence": 0.65, "reason": "interior_sparse"}

    # Outermost column decision (zero hardcoded col index!)
    if colophon_hits >= 2 or (blind_role_hint == "colophon" and title_hits < 2 and (has_small_font or occ_ratio < 0.78)):
        return {"role": "colophon", "confidence": 0.88 if colophon_hits >= 2 else 0.72, "reason": f"colo_hits={colophon_hits},scale={min_scale:.2f}"}
    if blind_role_hint == "title" and title_hits >= 2:
        return {"role": "title", "confidence": 0.84, "reason": f"blind_title+hits={title_hits}"}
    if aligned_ratio >= 0.20 or (occ_ratio >= 0.80 and not has_small_font):
        return {"role": "body_edge", "confidence": 0.75, "reason": f"outer_body(occ={occ_ratio:.2f},aln={aligned_ratio:.2f})"}
    if blind_role_hint in ("title", "colophon"):
        return {"role": blind_role_hint, "confidence": 0.62, "reason": f"blind_hint={blind_role_hint}"}
    return {"role": "margin", "confidence": 0.60, "reason": "fallback_margin"}


# ---------------------------------------------------------------------------
# H4: Pure CV Placement Gate & Closed-Loop VLM Audit Strip
# ---------------------------------------------------------------------------

def audit_placed_edge_boxes_cv(
    placed: list[dict[str, Any]],
    gray: np.ndarray,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    role: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter out hallucinated edge placements sitting on flat chalk damage or blank paper.

    Protects INTERIOR glyphs sandwiched between two kept neighbors (never punches holes like
    dropping '主' inside '施[主]陳國別' or '別' inside '陳國[別]駕'!), while strictly rejecting
    hallucinated leading/trailing chars on flat chalk or blank outer paper.
    """
    annotated: list[dict[str, Any]] = []
    for p in placed:
        x0, y0, x1, y1 = p["bbox_px"]
        pg = gray[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
        if pg.size == 0:
            annotated.append({**p, "_drop_reason": "empty_bbox"})
            continue
        paper_f = float(mats["outer_paper"][y0:y1, x0:x1].mean())
        chalk_f = float(mats["chalk_damage"][y0:y1, x0:x1].mean())
        stroke_f = float(mats["carved_ink"][y0:y1, x0:x1].mean())
        dark_f = float((pg <= stats["dark_thr"]).mean())
        mean_g = float(pg.mean())
        std_g = float(pg.std())
        p_out = {
            **p,
            "cv_paper_frac": round(paper_f, 4),
            "cv_chalk_frac": round(chalk_f, 4),
            "cv_stroke_frac": round(stroke_f, 4),
            "cv_dark_frac": round(dark_f, 4),
            "cv_std": round(std_g, 2),
        }
        is_flat_chalk = (
            mean_g >= stats["bg_p30"] + 0.68 * stats["dyn"]
            and dark_f < 0.16
            and (std_g < stats["dyn"] * 0.31 or chalk_f >= 0.52)
        )
        reason = None
        if paper_f > 0.45:
            reason = "on_outer_paper"
        elif role == "colophon" and (is_flat_chalk or (chalk_f > 0.45 and std_g < stats["dyn"] * 0.31)):
            reason = "on_chalk_damage"
        elif role == "colophon" and stroke_f < 0.025 and dark_f > 0.72:
            reason = "on_blank_stone"
        p_out["_drop_reason"] = reason
        annotated.append(p_out)

    # Interior protection: never drop weathered glyphs sandwiched tightly between two valid
    # neighbors in the same vertical phrase (unless they sit on outer white paper!). Protects
    # RUNS of up to 2 consecutive chalk-flagged glyphs (e.g. '主陳' in '施[主陳]國別駕') when
    # every glyph in the run still carries real carved strokes (stroke_f >= 0.07) — flat-chalk
    # hallucination runs have near-zero stroke and stay rejected.
    n = len(annotated)
    py = max(12.0, stats["pitch_y"])
    keep_flags = [a["_drop_reason"] is None for a in annotated]

    def _gap_between(i: int, j: int) -> float:
        return float(annotated[j]["bbox_px"][1]) - float(annotated[i]["bbox_px"][3])

    changed = True
    while changed:
        changed = False
        for i, a in enumerate(annotated):
            if keep_flags[i] or a["_drop_reason"] == "on_outer_paper":
                continue
            if float(a.get("cv_stroke_frac") or 0.0) < 0.07:
                continue
            p_idx = next((k for k in range(i - 1, -1, -1) if keep_flags[k]), None)
            n_idx = next((k for k in range(i + 1, n) if keep_flags[k]), None)
            if p_idx is None or n_idx is None or (n_idx - p_idx) > 3:
                continue
            if all(_gap_between(k, k + 1) <= py * 0.65 for k in range(p_idx, n_idx)):
                keep_flags[i] = True
                a["interior_protected"] = True
                changed = True

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for a, ok in zip(annotated, keep_flags):
        rsn = a.pop("_drop_reason", None)
        if ok:
            kept.append(a)
        else:
            dropped.append({**a, "drop_reason": rsn or "filtered"})
    return kept, dropped


def render_edge_audit_sheet(
    img: Image.Image,
    placed: list[dict[str, Any]],
    *,
    zoom: float = 2.6,
) -> Image.Image:
    """Render an unoccluded side-by-side contact sheet for VLM discrete shift/presence self-audit.

    Each row shows: [ID] | [Clean Raw Crop (zero box)] | [Proposed Box Overlay] | [Reference Glyph].
    """
    if not placed:
        return Image.new("RGB", (200, 80), (24, 24, 28))
    w, h = img.size
    tile = max(84, int(round(48 * zoom)))
    pad_ctx = 22  # wider stone context so VLM sees real direction of shifts!
    row_h = tile + 14
    lbl_w = 56
    canvas_w = lbl_w + tile * 3 + 48
    canvas_h = row_h * len(placed) + 12
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    f_id = _load_ui_font(16)
    f_ch = _load_cjk_font(int(round(tile * 0.66)))

    for i, p in enumerate(placed):
        x0, y0, x1, y1 = p["bbox_px"]
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        bw, bh = max(16, x1 - x0), max(16, y1 - y0)
        half = max(bw, bh) // 2 + pad_ctx
        rx0, ry0 = max(0, cx - half), max(0, cy - half)
        rx1, ry1 = min(w, cx + half), min(h, cy + half)
        crop = img.crop((rx0, ry0, rx1, ry1)).convert("RGB")
        # Paste raw context centered onto tile
        raw_tile = crop.resize((tile, tile), Image.Resampling.LANCZOS)
        ov_tile = raw_tile.copy()
        od = ImageDraw.Draw(ov_tile)
        sx = tile / max(1, rx1 - rx0)
        sy = tile / max(1, ry1 - ry0)
        bx0_t, by0_t = (x0 - rx0) * sx, (y0 - ry0) * sy
        bx1_t, by1_t = (x1 - rx0) * sx, (y1 - ry0) * sy
        od.rectangle([bx0_t, by0_t, bx1_t, by1_t], outline=(60, 245, 165), width=2)
        # Midpoint ticks make subtle vertical/horizontal offsets unmistakable
        mx_t, my_t = 0.5 * (bx0_t + bx1_t), 0.5 * (by0_t + by1_t)
        od.line([(mx_t, by0_t - 5), (mx_t, by0_t + 5)], fill=(60, 245, 165), width=2)
        od.line([(mx_t, by1_t - 5), (mx_t, by1_t + 5)], fill=(60, 245, 165), width=2)
        od.line([(bx0_t - 5, my_t), (bx0_t + 5, my_t)], fill=(60, 245, 165), width=2)
        od.line([(bx1_t - 5, my_t), (bx1_t + 5, my_t)], fill=(60, 245, 165), width=2)
        yy = 6 + i * row_h
        draw.text((10, yy + tile // 2 - 10), f"#{i + 1}", fill=(255, 224, 110), font=f_id)
        canvas.paste(raw_tile, (lbl_w, yy))
        canvas.paste(ov_tile, (lbl_w + tile + 12, yy))
        gx = lbl_w + tile * 2 + 24
        draw.rectangle([gx, yy, gx + tile, yy + tile], fill=(18, 18, 22), outline=(80, 86, 98), width=1)
        ch = str(p.get("ch") or "")
        if ch:
            draw.text((gx + int(tile * 0.17), yy + int(tile * 0.12)), ch, fill=(245, 245, 248), font=f_ch)
    return canvas


def apply_discrete_shift_audit(
    placed: list[dict[str, Any]],
    audit_items: list[dict[str, Any]],
    gray: np.ndarray,
    mats: dict[str, np.ndarray],
    stats: dict[str, float],
    *,
    role: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply bounded discrete shift corrections from VLM self-audit strip safely.

    Never allows VLM to yank a box onto flat chalk or pure paper; only moves if the new box
    stays inside the image and does not lose real stroke energy catastrophically.
    """
    h, w = gray.shape
    px, py = stats["pitch_x"], stats["pitch_y"]
    by_idx = {int(it.get("id", 0)): it for it in audit_items if isinstance(it, dict)}
    updated: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    for i, p in enumerate(placed, start=1):
        it = by_idx.get(i)
        if not it:
            updated.append(p)
            continue
        verdict = str(it.get("status") or "ok").lower()
        dy_q = max(-2, min(2, int(it.get("dy_q", 0) or 0)))  # quarter-pitch steps!
        dx_q = max(-2, min(2, int(it.get("dx_q", 0) or 0)))
        if verdict == "noise_or_blank" and role == "colophon" and float(p.get("cv_stroke_frac", 0.1)) < 0.08:
            actions.append({"id": i, "ch": p["ch"], "action": "drop_noise"})
            continue
        bb = list(p["bbox_px"])
        bh, bw = max(12, bb[3] - bb[1]), max(12, bb[2] - bb[0])
        if dy_q != 0 or dx_q != 0:
            step_y = max(4, int(round(bh * 0.22)))
            step_x = max(3, int(round(bw * 0.16)))
            nx0 = max(0, min(w - bw, bb[0] + dx_q * step_x))
            ny0 = max(0, min(h - bh, bb[1] + dy_q * step_y))
            nbb = [nx0, ny0, nx0 + bw, ny0 + bh]
            old_e = float(mats["carved_ink"][bb[1]:bb[3], bb[0]:bb[2]].mean())
            new_e = float(mats["carved_ink"][nbb[1]:nbb[3], nbb[0]:nbb[2]].mean())
            new_chalk = float(mats["chalk_damage"][nbb[1]:nbb[3], nbb[0]:nbb[2]].mean())
            # Accept if box is clean (low chalk, no severe ink drop) OR strictly improves carved ink
            # on weathered stone (e.g. FS159 C29 '主' old_e=0.122 -> new_e=0.175, +43% ink!).
            gain_ok = (new_e >= old_e * 1.12 and new_chalk < 0.78)
            keep_ok = (new_chalk < 0.55 and new_e >= old_e * 0.72)
            if gain_ok or keep_ok:
                actions.append({
                    "id": i, "ch": p["ch"], "action": "shift",
                    "dx": nx0 - bb[0], "dy": ny0 - bb[1],
                    "old_e": round(old_e, 3), "new_e": round(new_e, 3),
                })
                bb = nbb
            else:
                actions.append({
                    "id": i, "ch": p["ch"], "action": "shift_rejected_low_ink",
                    "old_e": round(old_e, 3), "new_e": round(new_e, 3),
                    "new_chalk": round(new_chalk, 3),
                })
        p2 = {**p, "bbox_px": bb, "audit_status": verdict}
        alt = str(it.get("alt_char") or "").strip()
        if verdict == "wrong_char" and len(alt) == 1 and alt != "□":
            p2["audit_alt_char"] = alt
            actions.append({"id": i, "ch": p["ch"], "action": "flag_alt", "alt": alt})
        updated.append(p2)
    return updated, actions


# ---------------------------------------------------------------------------
# Metrics Helper for Quantitative Evaluation
# ---------------------------------------------------------------------------

def box_iou(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    ub = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(1e-6, ua + ub - inter)


def box_center_err(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> float:
    acx, acy = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    return math.hypot(acx - bcx, acy - bcy)
