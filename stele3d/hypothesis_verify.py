"""Closed-loop 3D geometric hypothesis verification & multi-round decision gate (v3).

Bridges text retrieval (local corpus or external search) back to the original 3D
detrended surface relief. Implements:
1. 4-zone physical partitioning with narrow-groove crack decoupling + 2px erosion-rim guard band.
2. Adaptive lower-70% median + MAD relief threshold for ultra-shallow (0.14mm) weathered carvings.
3. 3x3 neighborhood morphological de-pitting to strip isolated acid-rain honeycomb pits.
4. 5-scale + translation registration with 3D ridge-orientation alignment.
5. 4-branch adaptive loop decision gate:
   - Branch A: Single-peak commit (high recall, low conflict, clear margin)
   - Branch B: Discriminating-ROI active grazing-light re-sampling (when top-2 margin is tight)
   - Branch C: Variant re-query with negative intact-stone constraints (when corpus prior is falsified)
   - Branch D: Honest abstention on over-abraded / pitted-blank / missing-surface stone.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter, zoom


MIN_CARVED_PIXELS = 28


def _depit_mask_3x3(raw_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove isolated 1-2px acid-rain pits while preserving continuous carved stroke ridges."""
    mask_f = raw_mask.astype(np.float32)
    # 3x3 neighbor sum via uniform_filter * 9 (nearest/constant edge safe)
    nb_count = np.rint(uniform_filter(mask_f, size=3, mode="constant", cval=0.0) * 9.0)
    cleaned = raw_mask & (nb_count >= 4)
    removed = int(raw_mask.sum() - cleaned.sum())
    return cleaned, removed


def compute_adaptive_relief_threshold(obs_vals: np.ndarray, floor: float = 0.0031, ceil: float = 0.0064) -> float:
    """Estimate stone-background noise from the lower-70% depth quantile (median + 2.8 * 1.4826 * MAD)."""
    if obs_vals.size < 32:
        return 0.0052
    pos = np.sort(np.maximum(0.0, obs_vals))
    bg_cut = max(16, int(pos.size * 0.70))
    bg = pos[:bg_cut]
    med = float(np.median(bg))
    mad = float(np.median(np.abs(bg - med))) * 1.4826
    return float(np.clip(med + 2.8 * mad, floor, ceil))


def partition_slot_zones(
    local_relief: np.ndarray,
    hit_mask: np.ndarray,
    abraded_mask: np.ndarray | None = None,
    crack_mask: np.ndarray | None = None,
    stroke_threshold: float | None = None,
    engine_version: str = "v3",
    *,
    positive_depth: bool = False,
):
    """Partition a glyph slot into intact carved grooves, intact smooth stone, crack exclusions, erosion-rim guard band, and abraded/missing zones."""
    relief = np.asarray(local_relief, dtype=np.float64)
    hit = np.asarray(hit_mask, dtype=bool) & np.isfinite(relief)
    h, w = relief.shape
    total = max(1, h * w)

    if abraded_mask is not None:
        abraded = np.asarray(abraded_mask, dtype=bool) | (~hit)
    else:
        valid = relief[hit]
        if valid.size < 32:
            abraded = np.ones((h, w), dtype=bool)
        else:
            gy, gx = np.gradient(np.where(hit, relief, 0.0))
            grad_mag = np.hypot(gx, gy)
            win = max(5, min(h, w) // 8)
            local_grad = uniform_filter(np.where(hit, grad_mag, 0.0), size=win)
            local_mean = uniform_filter(np.where(hit, relief, 0.0), size=win)
            med_grad = float(np.median(local_grad[hit])) if hit.any() else 0.0
            q25_mean = float(np.percentile(local_mean[hit], 25)) if hit.any() else 0.0
            abraded = (~hit) | ((local_mean < q25_mean * 1.15) & (local_grad < med_grad * 0.42))

    crack = np.asarray(crack_mask, dtype=bool) if crack_mask is not None else np.zeros((h, w), dtype=bool)
    observable = hit & (~abraded) & (~crack)
    obs_vals = relief[observable]

    # Auto-detect sign convention (negative-carved vs positive-depth relief)
    carved_depth = np.where(np.nanmedian(obs_vals) < 0.0 if obs_vals.size else False, -relief, np.abs(relief)) if obs_vals.size and np.percentile(obs_vals, 5) < -0.02 else np.maximum(0.0, -relief if (obs_vals.size and np.percentile(obs_vals, 5) < -0.002) else relief)

    if positive_depth:
        carved_depth = np.maximum(0.,relief)

    if stroke_threshold is None:
        if engine_version == "v3":
            stroke_threshold = compute_adaptive_relief_threshold(carved_depth[observable])
        else:
            stroke_threshold = 0.0052

    raw_carved = observable & (carved_depth > stroke_threshold)
    if engine_version == "v3":
        intact_carved, depitted_pixels = _depit_mask_3x3(raw_carved)
        guard_struct = np.ones((5, 5), dtype=bool)
        damage_core = abraded | crack
        damage_guard_rim = observable & (~intact_carved) & binary_dilation(damage_core, structure=guard_struct)
    else:
        intact_carved = raw_carved
        depitted_pixels = 0
        damage_guard_rim = np.zeros((h, w), dtype=bool)

    intact_smooth = observable & (~intact_carved) & (~damage_guard_rim)

    return {
        "intact_carved": intact_carved,
        "intact_smooth": intact_smooth,
        "damage_guard_rim": damage_guard_rim,
        "abraded_or_missing": abraded,
        "crack_excluded": crack,
        "observable": observable,
        "stroke_threshold": float(stroke_threshold),
        "depitted_pixels": int(depitted_pixels),
        "guard_rim_pixels": int(damage_guard_rim.sum()),
        "engine_version": engine_version,
        "intact_carved_fraction": float(intact_carved.sum() / total),
        "intact_smooth_fraction": float(intact_smooth.sum() / total),
        "abraded_or_missing_fraction": float(abraded.sum() / total),
        "crack_excluded_fraction": float(crack.sum() / total),
        "observable_fraction": float(observable.sum() / total),
    }


def _scale_mask(mask: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-3:
        return mask
    h, w = mask.shape
    scaled = zoom(mask.astype(np.float32), zoom=scale, order=1) > 0.45
    sh, sw = scaled.shape
    out = np.zeros((h, w), dtype=bool)
    y0_dst = max(0, (h - sh) // 2)
    x0_dst = max(0, (w - sw) // 2)
    y0_src = max(0, (sh - h) // 2)
    x0_src = max(0, (sw - w) // 2)
    ch = min(h - y0_dst, sh - y0_src)
    cw = min(w - x0_dst, sw - x0_src)
    if ch > 0 and cw > 0:
        out[y0_dst : y0_dst + ch, x0_dst : x0_dst + cw] = scaled[y0_src : y0_src + ch, x0_src : x0_src + cw]
    return out


def _shift_mask(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    y0_src = max(0, -dy)
    y1_src = min(h, h - dy)
    x0_src = max(0, -dx)
    x1_src = min(w, w - dx)
    if y1_src > y0_src and x1_src > x0_src:
        out[y0_src + dy : y1_src + dy, x0_src + dx : x1_src + dx] = mask[y0_src:y1_src, x0_src:x1_src]
    return out


def _ridge_orientation_alignment(relief: np.ndarray, cand_mask: np.ndarray, overlap_mask: np.ndarray) -> float:
    """Measure directional alignment between 3D groove walls and candidate stroke edges (0..1)."""
    if not overlap_mask.any():
        return 0.0
    ry, rx = np.gradient(np.nan_to_num(relief, nan=0.0))
    cy, cx = np.gradient(cand_mask.astype(np.float64))
    rmag = np.hypot(rx, ry)
    cmag = np.hypot(cx, cy)
    valid = overlap_mask & (rmag > 1e-4) & (cmag > 1e-4)
    if valid.sum() < 8:
        return 0.5
    cos_sim = np.abs((rx[valid] * cx[valid] + ry[valid] * cy[valid]) / (rmag[valid] * cmag[valid]))
    return float(np.mean(cos_sim))


def verify_candidate_glyph(
    local_relief: np.ndarray,
    hit_mask: np.ndarray,
    candidate_mask: np.ndarray,
    abraded_mask: np.ndarray | None = None,
    crack_mask: np.ndarray | None = None,
    registration_radius: int = 2,
    scales: tuple[float, ...] | None = None,
    tolerance_px: int = 2,
    engine_version: str = "v3",
    *,
    stroke_threshold: float | None = None,
    positive_depth: bool = False,
):
    """Score a retrieved candidate character against surviving 3D strokes, ridge directions, and intact smooth stone."""
    zones = partition_slot_zones(
        local_relief,
        hit_mask,
        abraded_mask=abraded_mask,
        crack_mask=crack_mask,
        engine_version=engine_version,
        stroke_threshold=stroke_threshold, positive_depth=positive_depth,
    )
    carved = zones["intact_carved"]
    smooth = zones["intact_smooth"]
    guard_rim = zones["damage_guard_rim"]
    observable_eval = zones["observable"] & (~guard_rim)
    abraded = zones["abraded_or_missing"]

    cand = np.asarray(candidate_mask, dtype=bool)
    if cand.shape != carved.shape:
        raise ValueError(f"candidate_mask shape {cand.shape} != local_relief shape {carved.shape}")

    carved_count = int(carved.sum())
    insufficient = []
    if carved_count < MIN_CARVED_PIXELS:
        insufficient.append("insufficient_thresholded_residue")
    if zones["observable_fraction"] < 0.16:
        insufficient.append("insufficient_observable_area")
    if insufficient:
        return {
            "verdict": "inconclusive_over_abraded",
            "verdict_reasons": insufficient,
            "support_counts": None,
            "composite_score": 0.0,
            "residue_recall": 0.0,
            "stroke_precision_on_intact": 0.0,
            "intact_stone_conflict": 0.0,
            "ridge_alignment": 0.0,
            "abraded_fraction": float((cand & abraded).sum() / max(1, cand.sum())),
            "best_shift_px": [0, 0],
            "best_scale": 1.0,
            "observable_carved_pixels": carved_count,
            "observable_fraction": zones["observable_fraction"],
            "depitted_pixels": zones["depitted_pixels"],
            "guard_rim_pixels": zones["guard_rim_pixels"],
            "adaptive_threshold": round(zones["stroke_threshold"], 4),
            "engine_version": engine_version,
            "note": "Insufficient surviving 3D carved residue after de-pitting & crack decoupling; abstain instead of guessing.",
        }

    struct = np.ones((2 * tolerance_px + 1, 2 * tolerance_px + 1), dtype=bool)
    carved_tol = binary_dilation(carved, structure=struct)
    smooth_strict = smooth & (~carved_tol)

    active_scales = (
        scales
        if scales is not None
        else ((0.90, 0.95, 1.0, 1.05, 1.10) if engine_version == "v3" else (0.93, 1.0, 1.07))
    )

    best = None
    shifts = range(-registration_radius, registration_radius + 1)
    for sc in active_scales:
        scaled = _scale_mask(cand, sc)
        for dy in shifts:
            for dx in shifts:
                shifted = _shift_mask(scaled, dy, dx)
                cand_total = int(shifted.sum())
                if cand_total == 0:
                    continue
                shifted_tol = binary_dilation(shifted, structure=struct)
                cand_obs = shifted & observable_eval
                cand_obs_count = int(cand_obs.sum())
                if cand_obs_count == 0:
                    continue

                explained = int((carved & shifted_tol).sum())
                matched = int((cand_obs & carved_tol).sum())
                contradicted = int((cand_obs & smooth_strict).sum())
                residue_recall = explained / carved_count
                stroke_precision = matched / cand_obs_count
                intact_conflict = contradicted / cand_obs_count
                abraded_frac = float((shifted & abraded).sum() / cand_total)
                ridge_align = _ridge_orientation_alignment(local_relief, shifted, cand_obs & carved_tol)

                score = (
                    0.46 * residue_recall
                    + 0.36 * stroke_precision
                    + 0.18 * ridge_align
                    - 0.88 * intact_conflict
                )
                if best is None or score > best["composite_score"]:
                    best = {
                        "composite_score": round(float(score), 4),
                        "residue_recall": round(residue_recall, 4),
                        "stroke_precision_on_intact": round(stroke_precision, 4),
                        "intact_stone_conflict": round(intact_conflict, 4),
                        "ridge_alignment": round(ridge_align, 4),
                        "abraded_fraction": round(abraded_frac, 4),
                        "best_shift_px": [int(dx), int(dy)],
                        "best_scale": float(sc),
                        "support_counts": {
                            "slot_explained_residue": explained,
                            "slot_unexplained_residue": carved_count - explained,
                            "candidate_observed": cand_obs_count,
                            "candidate_near_thresholded_relief": matched,
                            "candidate_over_smooth": contradicted,
                        },
                    }

    if best is None:
        return {
            "verdict": "rejected_intact_conflict",
            "verdict_reasons": ["no_observable_candidate_alignment"],
            "support_counts": None,
            "composite_score": -1.0,
            "residue_recall": 0.0,
            "stroke_precision_on_intact": 0.0,
            "intact_stone_conflict": 1.0,
            "ridge_alignment": 0.0,
            "abraded_fraction": 0.0,
            "best_shift_px": [0, 0],
            "best_scale": 1.0,
            "observable_carved_pixels": carved_count,
            "observable_fraction": zones["observable_fraction"],
            "depitted_pixels": zones["depitted_pixels"],
            "guard_rim_pixels": zones["guard_rim_pixels"],
            "adaptive_threshold": round(zones["stroke_threshold"], 4),
            "engine_version": engine_version,
            "note": "Candidate has no observable stroke overlap.",
        }

    reasons = []
    if best["intact_stone_conflict"] > 0.32:
        reasons.append("candidate_over_smooth")
    if best["residue_recall"] < 0.44:
        reasons.append("low_explained_slot_residue")
    if reasons:
        verdict = "rejected_intact_conflict"  # retained for historical compatibility
        note = ("Candidate overlaps apparent smooth surface in this assay."
                if "candidate_over_smooth" in reasons else
                "Unexplained full-slot residue; not evidence of smooth-surface contradiction.")
    elif best["residue_recall"] >= 0.62 and best["intact_stone_conflict"] <= 0.24:
        verdict = "supported_partial_residue"
        reasons = ["partial_residue_supported"]
        note = "Consistent with surviving 3D carved residue and groove orientation; abraded/guard zones remain unpenalized."
    else:
        verdict = "weak_partial_match"
        reasons = ["intermediate_match"]
        note = "Partial geometric overlap; inspect margin against runner-up before committing."

    return {
        "verdict": verdict,
        "verdict_reasons": reasons,
        **best,
        "observable_carved_pixels": carved_count,
        "observable_fraction": round(zones["observable_fraction"], 4),
        "depitted_pixels": zones["depitted_pixels"],
        "guard_rim_pixels": zones["guard_rim_pixels"],
        "adaptive_threshold": round(zones["stroke_threshold"], 4),
        "engine_version": engine_version,
        "note": note,
    }


def _has_smooth_conflict(result):
    return (result.get("verdict") == "rejected_intact_conflict"
            and "candidate_over_smooth" in result.get("verdict_reasons", [])
            and result.get("intact_stone_conflict", 0.) > .32)


def plan_next_loop_action(
    ranked_results: list[dict],
    aligned_masks: dict[str, np.ndarray] | None = None,
    zones: dict | None = None,
    margin_threshold: float = 0.14,
    fragment_context: dict | None = None,
) -> dict:
    """4-branch adaptive multi-round decision gate for the Read-Retrieve-Verify loop.

    A smooth-surface diagnostic may suggest passage review, never source invalidation.
    Unexplained residue and no-overlap are abstentions, not physical contradictions.
    """
    if not ranked_results:
        return {"action": "abstain_over_abraded", "reason": "No candidates evaluated."}

    ordered = sorted(ranked_results, key=lambda r: -r.get("composite_score", -1.0))
    top1 = ordered[0]
    top2 = ordered[1] if len(ordered) > 1 else None

    if top1["verdict"] == "inconclusive_over_abraded":
        return {
            "action": "abstain_over_abraded",
            "margin": 0.0,
            "reason": "Observable carved residue below threshold; abstain honestly regardless of corpus confidence.",
        }

    if top1["verdict"] == "rejected_intact_conflict":
        if not _has_smooth_conflict(top1):
            return {"action": "abstain_candidate_conflict_unproven", "margin": 0.0,
                    "reason": "Legacy rejection alone does not demonstrate a smooth-surface conflict."}
        return {"action": "review_candidate_smooth_conflict", "margin": 0.0,
                "candidate": top1.get("candidate_text"),
                "invalidate_current_source": False,
                "reason": "Local diagnostic conflict is a review cue, not a source-attribution decision."}

    margin = round(float(top1["composite_score"] - (top2["composite_score"] if top2 else 0.0)), 4)

    if top2 is not None and margin < margin_threshold:
        m1 = (aligned_masks or {}).get(top1.get("candidate_text", ""))
        m2 = (aligned_masks or {}).get(top2.get("candidate_text", ""))
        discriminating_bbox = None
        recommended_azimuth = 42.0
        if m1 is not None and m2 is not None and zones is not None:
            diff = (m1 ^ m2) & zones["observable"]
            ys, xs = np.nonzero(diff)
            if len(xs) >= 6:
                h, w = diff.shape
                discriminating_bbox = [
                    round(float(xs.min() / w), 3),
                    round(float(ys.min() / h), 3),
                    round(float((xs.max() + 1) / w), 3),
                    round(float((ys.max() + 1) / h), 3),
                ]
                # Recommend grazing light orthogonal to the principal axis of the discriminating stroke set
                pts = np.column_stack([xs - xs.mean(), ys - ys.mean()])
                cov = np.cov(pts.T) if len(pts) > 2 else np.eye(2)
                eigvals, eigvecs = np.linalg.eigh(cov)
                principal = eigvecs[:, np.argmax(eigvals)]
                stroke_angle = math.degrees(math.atan2(principal[1], principal[0]))
                recommended_azimuth = round((stroke_angle + 90.0) % 360.0, 1)

        return {
            "action": "active_discriminating_resample",
            "margin": margin,
            "contenders": [top1.get("candidate_text"), top2.get("candidate_text")],
            "discriminating_bbox_rel": discriminating_bbox,
            "recommended_light": {"azimuth_deg": recommended_azimuth, "elevation_deg": 14.0},
            "reason": f"Top-2 geometric margin {margin:.3f} < {margin_threshold:.2f}; schedule Round-2 orthogonal grazing-light resample on discriminating stroke ROI.",
        }

    if top1["verdict"] != "supported_partial_residue":
        return {"action": "abstain_weak_match", "margin": margin,
                "reason": "No candidate reaches the diagnostic support threshold."}

    return {
        "action": "commit_supported_hypothesis",
        "margin": margin,
        "accepted_candidate": top1.get("candidate_text"),
        "reason": f"Single-peak geometric confirmation (margin {margin:.3f}, intact conflict {top1['intact_stone_conflict']:.3f}).",
    }


def verify_passage_attribution(
    slot_verifications: list[dict],
    target_slot_idx: int,
) -> dict:
    """Aggregate per-slot 3D back-test results across an entire re-attributed fragment passage."""
    confirmed = 0
    falsified = 0
    abraded = 0
    evaluated = 0
    surrounding_scores: list[float] = []
    target_res = None

    for idx, res in enumerate(slot_verifications):
        is_target = idx == target_slot_idx
        if is_target:
            target_res = res
        verdict = res.get("verdict")
        if verdict == "inconclusive_over_abraded":
            abraded += 1
            continue
        evaluated += 1
        if verdict == "supported_partial_residue":
            confirmed += 1
        elif _has_smooth_conflict(res):
            falsified += 1
        if not is_target:
            surrounding_scores.append(float(res.get("composite_score", 0.0)))

    target_score = float(target_res.get("composite_score", 0.0)) if target_res else 0.0
    agreement = confirmed / evaluated if evaluated > 0 else 0.0
    falsified_frac = falsified / evaluated if evaluated > 0 else 0.0
    surrounding_avg = float(sum(surrounding_scores) / len(surrounding_scores)) if surrounding_scores else target_score
    passage_score = max(0.0, min(1.0, 0.45 * target_score + 0.55 * surrounding_avg - 0.65 * falsified_frac))

    if (target_res and _has_smooth_conflict(target_res)) or falsified_frac > 0.25:
        verdict = "passage_falsified"
    elif target_res and target_res.get("verdict") == "supported_partial_residue" and agreement >= 0.80 and falsified == 0:
        verdict = "passage_confirmed"
    else:
        verdict = "passage_ambiguous"

    return {
        "verdict": verdict,
        "confirmed_slots": confirmed,
        "falsified_slots": falsified,
        "abraded_slots": abraded,
        "evaluated_slots": evaluated,
        "passage_agreement_rate": round(agreement, 4),
        "passage_score": round(passage_score, 4),
    }


def build_context_query(ordered_glyphs: list[dict], target_glyph_id: str, window: int = 4) -> dict:
    """Build an observed-only context template around an unresolved or partially abraded glyph."""
    idx = next((i for i, g in enumerate(ordered_glyphs) if g.get("id") == target_glyph_id), None)
    if idx is None:
        raise ValueError(f"Unknown target glyph: {target_glyph_id}")

    lo = max(0, idx - window)
    hi = min(len(ordered_glyphs), idx + window + 1)
    chars = []
    soft_anchors = []
    for i in range(lo, hi):
        if i == idx:
            chars.append("□")
        else:
            tx = ordered_glyphs[i].get("observed_text")
            chars.append(tx if tx else "□")
            if ordered_glyphs[i].get("condition") in ("weathered_shallow", "half_abraded"):
                soft_anchors.append(ordered_glyphs[i].get("id"))
    template = "".join(chars)

    anchors = [seg for seg in template.split("□") if len(seg) >= 2]
    primary_anchor = max(anchors, key=len) if anchors else ""
    return {
        "glyph_id": target_glyph_id,
        "context_template": template,
        "primary_anchor": primary_anchor,
        "anchors": anchors,
        "soft_anchor_slot_ids": soft_anchors,
    }
