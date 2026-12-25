"""Track 4.3: Unified Geometric Evidence Bridge (Stele3D Real-Mesh <-> YD-Net 2D Rubbing).

Provides a zero-branch intermediate physical evidence contract (`GeometricEvidenceBundle`)
so downstream epigraphic reading, variant-consistent alignment, and stroke-preserving
restoration consume the EXACT same schema regardless of whether the upstream asset is:
  1. A calibrated real 3D scan mesh (.ply / .glb / .obj) processed via Metrology v4, OR
  2. A single 2D historical rubbing processed via YD-Net geometric inversion + Three-State Gate.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .metrology import (
    GeometricEvidenceBundle,
    extract_multiscale_relief,
    local_mesh_spacing_map,
    nyquist_resolvability_gate,
    verify_relief_v4,
)


def from_real_mesh_slot(
    z_mm: np.ndarray,
    hit_mask: np.ndarray,
    pitch_mm: tuple[float, float] | list[float],
    asset_id: str,
    s_local_mm: np.ndarray | None = None,
    candidate_mask: np.ndarray | None = None,
    threshold_mm: float = 0.15,
    min_stroke_width_mm: float = 0.60,
    max_p_miss: float = 0.25,
    abraded_mask: np.ndarray | None = None,
    provenance_ledger: dict[str, Any] | None = None,
) -> GeometricEvidenceBundle:
    """Build a unified GeometricEvidenceBundle from a real 3D mesh viewport/slot."""
    hit = np.asarray(hit_mask, dtype=bool) & np.isfinite(z_mm)
    n_hit = max(1, int(hit.sum()))

    ext = extract_multiscale_relief(z_mm, pitch_mm=pitch_mm, threshold_mm=threshold_mm)
    confirmed = ext["confirmed_mask"]
    preserve_frac = float(confirmed.sum() / n_hit)

    if s_local_mm is not None:
        nyq = nyquist_resolvability_gate(
            s_local_mm, hit, min_stroke_width_mm=min_stroke_width_mm, max_p_miss=max_p_miss
        )
        nyq_resolvable = float(nyq["resolvable_fraction"])
        nyq_unresolved_mask = nyq["unresolved_mask"]
    else:
        nyq_resolvable = 1.0
        nyq_unresolved_mask = np.zeros_like(hit, dtype=bool)

    abr = np.asarray(abraded_mask, dtype=bool) if abraded_mask is not None else np.zeros_like(hit, dtype=bool)
    dmg_frac = float((abr & hit).sum() / n_hit)

    verdict_info = None
    if candidate_mask is not None:
        verdict_info = verify_relief_v4(
            z_mm,
            hit,
            candidate_mask,
            pitch_mm=pitch_mm,
            threshold_mm=threshold_mm,
            s_local_mm=s_local_mm,
            min_stroke_width_mm=min_stroke_width_mm,
            max_p_miss=max_p_miss,
            abraded_mask=abraded_mask,
        )

    # Three-state decision strictly grounded in physical sampling & relief
    abstain_reason: str | None = None
    if nyq_resolvable < 0.50 and preserve_frac < 0.02:
        damage_state = "abstain"
        abstain_reason = "nyquist_mesh_undersampled"
    elif (verdict_info is not None and verdict_info["verdict"] == "inconclusive_nyquist_undersampled"):
        damage_state = "abstain"
        abstain_reason = "nyquist_mesh_undersampled"
    elif dmg_frac >= 0.70 and preserve_frac < 0.03:
        damage_state = "abstain"
        abstain_reason = "physical_over_abraded_no_stroke_residue"
    elif dmg_frac >= 0.15:
        damage_state = "damage"
    else:
        damage_state = "preserve"

    ledger = dict(provenance_ledger or {})
    ledger.update({
        "metrology_version": "v4",
        "confirmed_carved_mm2": ext["confirmed_mm2"],
        "max_confirmed_wall_slope_p90": ext["max_confirmed_wall_slope_p90"],
        "nyquist_unresolved_pixels": int(nyq_unresolved_mask.sum()),
        "verification_verdict": verdict_info["verdict"] if verdict_info is not None else None,
    })

    return GeometricEvidenceBundle(
        schema_version="v1",
        source_modality="real_3d_mesh",
        asset_id=asset_id,
        unit="mm",
        damage_state=damage_state,
        nyquist_resolvable_fraction=round(nyq_resolvable, 4),
        preserve_stroke_fraction=round(preserve_frac, 4),
        damage_fraction=round(dmg_frac, 4),
        abstain_reason=abstain_reason,
        provenance_ledger=ledger,
    )


def from_yd_rubbing_slot(
    d_patch: np.ndarray,
    prv_patch: np.ndarray,
    drw_patch: np.ndarray | None,
    c4_damage_prob: float,
    asset_id: str,
    corpus_aligned: bool = False,
    ocr_p1: float | None = None,
    vlm_conf: float | None = None,
    reliability_score: float | None = None,
    provenance_ledger: dict[str, Any] | None = None,
) -> GeometricEvidenceBundle:
    """Build the IDENTICAL GeometricEvidenceBundle from a 2D rubbing YD-Net patch."""
    d_arr = np.clip(np.asarray(d_patch, dtype=np.float32), 0.0, 3.0)
    prv_arr = np.asarray(prv_patch, dtype=np.float32)
    if prv_arr.max() > 1.5:
        prv_arr = prv_arr / 255.0
    prv_frac = float((prv_arr >= 0.35).mean()) if prv_arr.size else 0.0
    drw_mean = 0.0
    if drw_patch is not None and np.asarray(drw_patch).size:
        drw_arr = np.asarray(drw_patch, dtype=np.float32)
        if drw_arr.max() > 1.5:
            drw_arr = drw_arr / 255.0
        drw_mean = float(drw_arr.mean())

    dmg_prob = float(np.clip(c4_damage_prob, 0.0, 1.0))

    # Effective 2D resolvability proxy: surviving stroke energy + absence of total chalk wipeout
    eff_resolvable = float(np.clip(1.0 - 0.75 * drw_mean * (1.0 - prv_frac), 0.0, 1.0))

    abstain_reason: str | None = None
    if not corpus_aligned:
        # Non-corpus epigraphy contract (Track 2.3B): abstain when joint reliability < 0.48
        # or physical stroke residue is obliterated without strong visual consensus.
        if reliability_score is not None and reliability_score < 0.48:
            damage_state = "abstain"
            abstain_reason = "non_corpus_low_joint_reliability"
        elif reliability_score is None and dmg_prob >= 0.85 and prv_frac < 0.08 and (ocr_p1 or 0.0) < 0.30:
            damage_state = "abstain"
            abstain_reason = "non_corpus_obliterated_void"
        elif dmg_prob >= 0.505:
            damage_state = "damage"
        else:
            damage_state = "preserve"
    else:
        damage_state = "damage" if dmg_prob >= 0.505 else "preserve"

    ledger = dict(provenance_ledger or {})
    ledger.update({
        "c4_damage_prob": round(dmg_prob, 4),
        "yd_depth_mean": round(float(d_arr.mean()), 4) if d_arr.size else 0.0,
        "yd_drw_mean": round(drw_mean, 4),
        "corpus_aligned": bool(corpus_aligned),
        "ocr_p1": round(float(ocr_p1), 4) if ocr_p1 is not None else None,
        "vlm_conf": round(float(vlm_conf), 4) if vlm_conf is not None else None,
        "reliability_score": round(float(reliability_score), 4) if reliability_score is not None else None,
        "inversion_caveat": "YD-Net 2D inversion prior; not direct physical 3D scan metrology",
    })

    return GeometricEvidenceBundle(
        schema_version="v1",
        source_modality="yd_2d_inversion",
        asset_id=asset_id,
        unit="normalized_yd",
        damage_state=damage_state,
        nyquist_resolvable_fraction=round(eff_resolvable, 4),
        preserve_stroke_fraction=round(prv_frac, 4),
        damage_fraction=round(dmg_prob, 4),
        abstain_reason=abstain_reason,
        provenance_ledger=ledger,
    )


def summarize_evidence_decision(bundle: GeometricEvidenceBundle) -> dict[str, Any]:
    """Modality-agnostic downstream policy consuming ANY GeometricEvidenceBundle (zero branch on 2D vs 3D!)."""
    if bundle.damage_state == "abstain":
        action = "abstain_no_hallucination"
        allow_generation = False
    elif bundle.damage_state == "damage":
        action = "repair_with_preserve_mask"
        allow_generation = True
    else:
        action = "preserve_commit"
        allow_generation = False

    return {
        "asset_id": bundle.asset_id,
        "source_modality": bundle.source_modality,
        "damage_state": bundle.damage_state,
        "action": action,
        "allow_generation": allow_generation,
        "protect_surviving_strokes": bundle.preserve_stroke_fraction > 0.05,
        "abstain_reason": bundle.abstain_reason,
        "nyquist_resolvable_fraction": bundle.nyquist_resolvable_fraction,
    }
