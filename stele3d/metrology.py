"""Physical 3D relief metrology (v4): Nyquist spacing gate + quadratic upper-biased surface + dual-wall slope.

Addresses two proven failure modes documented in PHYSICAL_WEDGE_PREFLIGHT.md and RELIEF_CALIBRATION.md:
1. Sampling-resolution fallacy: when local mesh vertex spacing s > min_stroke_width w, a V-groove
   can be completely missed with analytical probability P_miss = 1 - w / s. Unresolvable pixels must
   be gated as `nyquist_unresolved` rather than scored as `intact_smooth` contradiction evidence.
2. Wide-groove envelope collapse vs curved-stone false positives: a 5x5 (0.25 mm) morphological
   closing sinks into 1.5-5 mm impressed wedges (detecting only 9/50,400 pixels on W3Dge), while
   a large closing over a degree-1 plane turns gently curved uncarved stone flanks into false
   depressions. Fitting an upper-biased robust quadratic surface (1, x, y, x^2, xy, y^2) absorbs
   macroscopic tablet curvature, and requiring physical groove wall slope (||grad z|| >= 0.08 mm/mm,
   ~4.6 deg) rejects residual low-frequency warp without tuning a window to one stroke width.

Also defines `GeometricEvidenceBundle`, the shared physical evidence contract between real-3D-mesh
(`Stele3D`) and 2D-rubbing geometric inversion (`YD-Net`) pipelines.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label

from .hypothesis_verify import MIN_CARVED_PIXELS, verify_candidate_glyph


def local_mesh_spacing_map(
    mesh: Any,
    face_ids: np.ndarray,
    cam: Any,
    to_mm: float = 1.0,
) -> np.ndarray:
    """Compute per-pixel local triangle edge spacing s_local (in mm) projected onto camera XY.

    Returns an array of shape `face_ids.shape` with `np.nan` on no-hit pixels (`face_ids < 0`).
    """
    fids = np.asarray(face_ids, dtype=np.int64)
    out = np.full(fids.shape, np.nan, dtype=np.float64)
    hit = fids >= 0
    if not hit.any():
        return out

    uniq_f, inv = np.unique(fids[hit], return_inverse=True)
    tris_world = mesh.vertices[mesh.faces[uniq_f]]  # [U, 3, 3]
    # Project into camera (right, up) plane in world/mm units
    basis_xy = np.asarray([cam.right, cam.up], dtype=np.float64)  # [2, 3]
    tris_xy = np.einsum("uvi,ji->uvj", tris_world, basis_xy) * float(to_mm)  # [U, 3, 2]
    e01 = np.linalg.norm(tris_xy[:, 1] - tris_xy[:, 0], axis=-1)
    e12 = np.linalg.norm(tris_xy[:, 2] - tris_xy[:, 1], axis=-1)
    e20 = np.linalg.norm(tris_xy[:, 0] - tris_xy[:, 2], axis=-1)
    # Median of the 3 projected edge lengths is robust to skinny boundary triangles
    s_per_face = np.median(np.stack([e01, e12, e20], axis=-1), axis=-1)
    out[hit] = s_per_face[inv]
    return out


def nyquist_resolvability_gate(
    s_local_mm: np.ndarray,
    hit_mask: np.ndarray,
    min_stroke_width_mm: float = 0.60,
    max_p_miss: float = 0.25,
) -> dict[str, Any]:
    """Analytical Nyquist visibility gate: P_miss = clip(1 - w_min / s_local, 0, 1).

    Pixels where `P_miss > max_p_miss` (equivalently `s_local > w_min / (1 - max_p_miss)`)
    cannot reliably rule out a groove of width `min_stroke_width_mm`, so they are flagged
    as `nyquist_unresolved` rather than `intact_smooth`.
    """
    if min_stroke_width_mm <= 0:
        raise ValueError("min_stroke_width_mm must be positive")
    if not (0.0 <= max_p_miss < 1.0):
        raise ValueError("max_p_miss must lie in [0, 1)")

    s = np.asarray(s_local_mm, dtype=np.float64)
    hit = np.asarray(hit_mask, dtype=bool) & np.isfinite(s) & (s > 0.0)
    p_miss = np.full(s.shape, np.nan, dtype=np.float64)
    p_miss[hit] = np.clip(1.0 - float(min_stroke_width_mm) / np.maximum(s[hit], 1e-12), 0.0, 1.0)

    resolvable = hit & (p_miss <= float(max_p_miss) + 1e-9)
    unresolved = hit & (~resolvable)

    s_valid = s[hit]
    p_valid = p_miss[hit]
    n_hit = int(hit.sum())
    return {
        "p_miss_map": p_miss,
        "resolvable_mask": resolvable,
        "unresolved_mask": unresolved,
        "min_stroke_width_mm": float(min_stroke_width_mm),
        "max_p_miss": float(max_p_miss),
        "hit_pixels": n_hit,
        "resolvable_fraction": round(float(resolvable.sum() / max(1, n_hit)), 4),
        "unresolved_fraction": round(float(unresolved.sum() / max(1, n_hit)), 4),
        "s_local_mm_p50": round(float(np.median(s_valid)), 4) if s_valid.size else None,
        "s_local_mm_p95": round(float(np.percentile(s_valid, 95)), 4) if s_valid.size else None,
        "mean_p_miss": round(float(np.mean(p_valid)), 4) if p_valid.size else 1.0,
    }


def surface_base_quadratic(
    z: np.ndarray,
    n_iter: int = 6,
    neg_weight: float = 0.12,
    huber_k: float = 2.2,
) -> np.ndarray:
    """Upper-biased robust quadratic reference surface: b0 + b1*x + b2*y + b3*x^2 + b4*xy + b5*y^2.

    Absorbs macroscopic stone/clay tablet curvature while down-weighting depressed grooves
    (`res < 0`) so wide incisions do not drag the reference surface into the trench.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    good = np.isfinite(z_arr)
    if good.sum() < 12:
        return np.full_like(z_arr, np.nan)

    h, w = z_arr.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    xn = (xx / max(w - 1, 1)) * 2.0 - 1.0
    yn = (yy / max(h - 1, 1)) * 2.0 - 1.0
    A = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], axis=-1)

    Xg = A[good]
    zg = z_arr[good]
    stride = max(1, len(zg) // 35000)
    Xs = Xg[::stride]
    zs = zg[::stride]

    # Initialize from upper-quartile trimmed fit so deep cavities do not bias step 0
    beta, *_ = np.linalg.lstsq(Xs, zs, rcond=None)
    for _ in range(n_iter):
        res = zs - Xs @ beta
        # Estimate scale from upper-half residuals (stone surface) so large grooves don't inflate MAD
        pos_or_mid = res[res >= np.percentile(res, 35)]
        med = float(np.median(pos_or_mid)) if pos_or_mid.size else float(np.median(res))
        mad = float(np.median(np.abs(pos_or_mid - med))) * 1.4826 if pos_or_mid.size else 1e-6
        scale = max(mad, 1e-6)
        r_abs = np.abs(res - med)
        huber = np.minimum(1.0, (huber_k * scale) / np.maximum(r_abs, 1e-9))
        asym = np.where(res < med - 1.5 * scale, float(neg_weight), 1.0)
        w_sqrt = np.sqrt(np.maximum(huber * asym, 1e-6))
        beta, *_ = np.linalg.lstsq(Xs * w_sqrt[:, None], zs * w_sqrt, rcond=None)

    base = A @ beta
    base[~good] = np.nan
    return base


def extract_multiscale_relief(
    z_mm: np.ndarray,
    pitch_mm: tuple[float, float] | list[float],
    threshold_mm: float = 0.15,
    min_wall_slope: float = 0.08,
    smooth_sigma_mm: float = 0.08,
    min_component_mm2: float = 0.05,
) -> dict[str, Any]:
    """Extract physical groove depth without narrow closing-window collapse.

    Steps:
      1. Fit upper-biased robust quadratic reference surface `base_quad`.
      2. Compute signed depression `d_quad = max(0, base_quad - z_mm)`.
      3. Compute physical wall slope `slope = hypot(dz/dx, dz/dy)` in mm/mm (tan theta)
         after sub-0.1mm micro-noise smoothing.
      4. Confirm each candidate depression basin (`d_quad >= threshold_mm`) by requiring
         its 90th-percentile wall slope inside a 0.5 mm rim/basin to exceed `min_wall_slope`
         and its area to exceed `min_component_mm2`. Unconfirmed gentle dome ripples are zeroed.
    """
    z = np.asarray(z_mm, dtype=np.float64)
    hit = np.isfinite(z)
    px, py = float(pitch_mm[0]), float(pitch_mm[1])
    if px <= 0 or py <= 0:
        raise ValueError("pitch_mm entries must be positive")

    base = surface_base_quadratic(z)
    d_raw = np.where(hit, np.maximum(0.0, base - z), 0.0)

    # Light physical smoothing strictly for gradient stability (does not alter raw depth)
    sig_x = smooth_sigma_mm / px if smooth_sigma_mm > 0 else 0.0
    sig_y = smooth_sigma_mm / py if smooth_sigma_mm > 0 else 0.0
    z_fill = np.where(hit, z - np.where(hit, base, 0.0), 0.0)
    if sig_x > 0.25 or sig_y > 0.25:
        z_sm = gaussian_filter(z_fill, sigma=(sig_y, sig_x), mode="nearest")
    else:
        z_sm = z_fill

    gy, gx = np.gradient(z_sm, py, px)
    slope = np.where(hit, np.hypot(gx, gy), 0.0)

    cand = hit & (d_raw >= float(threshold_mm))
    labeled, n_comp = label(cand)
    cell_mm2 = px * py
    rim_rad_x = max(1, int(round(0.45 / px)))
    rim_rad_y = max(1, int(round(0.45 / py)))
    rim_struct = np.ones((2 * rim_rad_y + 1, 2 * rim_rad_x + 1), dtype=bool)

    confirmed_mask = np.zeros_like(cand, dtype=bool)
    accepted_components = 0
    rejected_components = 0
    max_confirmed_slope_p90 = 0.0

    for cid in range(1, n_comp + 1):
        comp = labeled == cid
        area_mm2 = float(comp.sum()) * cell_mm2
        if area_mm2 < min_component_mm2:
            rejected_components += 1
            continue
        rim = binary_dilation(comp, structure=rim_struct) & hit
        s_vals = slope[rim]
        s_p90 = float(np.percentile(s_vals, 90)) if s_vals.size else 0.0
        if s_p90 >= float(min_wall_slope):
            confirmed_mask |= comp
            accepted_components += 1
            max_confirmed_slope_p90 = max(max_confirmed_slope_p90, s_p90)
        else:
            rejected_components += 1

    # Retain continuous depth on confirmed basins and their immediate transition wall;
    # also identify sloping V-groove walls (depth > 0.03 mm & steep slope adjacent to confirmed basin)
    # so V-groove side walls are treated as transition guard zones rather than contradicting smooth stone.
    wall_keep = binary_dilation(confirmed_mask, structure=np.ones((3, 3), dtype=bool)) & hit
    groove_wall_guard = (
        hit
        & (~confirmed_mask)
        & binary_dilation(confirmed_mask, structure=rim_struct)
        & (d_raw >= 0.025)
        & (slope >= float(min_wall_slope))
    )
    relief_confirmed = np.where(wall_keep, d_raw, 0.0)
    relief_confirmed[~hit] = np.nan

    return {
        "base_quad_mm": base,
        "raw_depression_mm": np.where(hit, d_raw, np.nan),
        "confirmed_relief_mm": relief_confirmed,
        "confirmed_mask": confirmed_mask,
        "groove_wall_guard": groove_wall_guard,
        "wall_slope_map": np.where(hit, slope, np.nan),
        "accepted_components": accepted_components,
        "rejected_components": rejected_components,
        "confirmed_pixels": int(confirmed_mask.sum()),
        "confirmed_mm2": round(float(confirmed_mask.sum()) * cell_mm2, 4),
        "groove_wall_guard_pixels": int(groove_wall_guard.sum()),
        "max_confirmed_wall_slope_p90": round(max_confirmed_slope_p90, 4),
    }


def verify_relief_v4(
    z_mm: np.ndarray,
    hit_mask: np.ndarray,
    candidate_mask: np.ndarray,
    pitch_mm: tuple[float, float] | list[float],
    threshold_mm: float = 0.15,
    s_local_mm: np.ndarray | None = None,
    min_stroke_width_mm: float = 0.60,
    max_p_miss: float = 0.25,
    min_wall_slope: float = 0.08,
    abraded_mask: np.ndarray | None = None,
    crack_mask: np.ndarray | None = None,
    registration_radius: int = 2,
    tolerance_px: int = 2,
    scales: tuple[float, ...] = (1.0,),
) -> dict[str, Any]:
    """End-to-end physical relief verification (v4) with Nyquist gating and quadratic+slope extraction."""
    hit = np.asarray(hit_mask, dtype=bool) & np.isfinite(z_mm)
    cand = np.asarray(candidate_mask, dtype=bool)
    ext = extract_multiscale_relief(
        z_mm,
        pitch_mm=pitch_mm,
        threshold_mm=threshold_mm,
        min_wall_slope=min_wall_slope,
    )

    if s_local_mm is not None:
        nyq = nyquist_resolvability_gate(
            s_local_mm,
            hit,
            min_stroke_width_mm=min_stroke_width_mm,
            max_p_miss=max_p_miss,
        )
        unresolved = nyq["unresolved_mask"]
    else:
        nyq = {
            "min_stroke_width_mm": float(min_stroke_width_mm),
            "max_p_miss": float(max_p_miss),
            "hit_pixels": int(hit.sum()),
            "resolvable_fraction": 1.0,
            "unresolved_fraction": 0.0,
            "s_local_mm_p50": None,
            "s_local_mm_p95": None,
            "mean_p_miss": 0.0,
        }
        unresolved = np.zeros_like(hit, dtype=bool)

    eff_abraded = unresolved | ext["groove_wall_guard"]
    if abraded_mask is not None:
        eff_abraded |= np.asarray(abraded_mask, dtype=bool)

    # Check if the candidate stroke region itself is Nyquist-unresolvable
    cand_hit = cand & hit
    cand_unres_frac = float((cand_hit & unresolved).sum() / max(1, int(cand_hit.sum())))

    relief = np.nan_to_num(ext["confirmed_relief_mm"], nan=0.0)
    res = verify_candidate_glyph(
        relief,
        hit,
        cand,
        abraded_mask=eff_abraded,
        crack_mask=crack_mask,
        registration_radius=registration_radius,
        scales=scales,
        tolerance_px=tolerance_px,
        engine_version="v3",
        stroke_threshold=float(threshold_mm),
        positive_depth=True,
    )

    # If candidate strokes are predominantly Nyquist-undersampled and no positive support was found,
    # explicitly upgrade the verdict to `inconclusive_nyquist_undersampled` (never false intact-conflict).
    if cand_unres_frac > 0.50 and res["verdict"] in ("inconclusive_over_abraded", "rejected_intact_conflict"):
        res = dict(res)
        res["verdict"] = "inconclusive_nyquist_undersampled"
        res["verdict_reasons"] = list(res.get("verdict_reasons", [])) + ["nyquist_mesh_undersampled"]
        res["note"] = (
            f"Candidate stroke region is {cand_unres_frac*100:.1f}% Nyquist-undersampled "
            f"(s_local > w_min={min_stroke_width_mm:.2f} mm); absence of carved depth is not evidence of smooth stone."
        )

    res["engine_version"] = "v4_metrology"
    res["nyquist"] = {
        k: v for k, v in nyq.items() if not isinstance(v, np.ndarray)
    }
    res["nyquist"]["candidate_unresolved_fraction"] = round(cand_unres_frac, 4)
    res["surface_metrology"] = {
        "confirmed_pixels": ext["confirmed_pixels"],
        "confirmed_mm2": ext["confirmed_mm2"],
        "accepted_components": ext["accepted_components"],
        "rejected_components": ext["rejected_components"],
        "max_confirmed_wall_slope_p90": ext["max_confirmed_wall_slope_p90"],
        "min_wall_slope": float(min_wall_slope),
    }
    return res


@dataclass
class GeometricEvidenceBundle:
    """Unified intermediate geometric evidence schema bridging Stele3D (real mesh) and YD-Net (2D rubbing)."""

    schema_version: str
    source_modality: str  # "real_3d_mesh" | "yd_2d_inversion"
    asset_id: str
    unit: str  # "mm" | "normalized_yd"
    damage_state: str  # "damage" | "preserve" | "abstain"
    nyquist_resolvable_fraction: float
    preserve_stroke_fraction: float
    damage_fraction: float
    abstain_reason: str | None = None
    provenance_ledger: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
