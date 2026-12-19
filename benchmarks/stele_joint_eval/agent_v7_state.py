"""Agent v7 decoupled cell state schema and native evidence-fusion decision maker.

Fixes v6 gaps:
1. Decouples cell state into 5 orthogonal variables:
     - occupancy:     occupied | blank_margin | unknown   (NEVER inferred from DGL alone!)
     - identity:      top_char, candidates, visual_support, aligned_char, offset, ambiguous
     - integrity:     intact | partial_stroke | severe_missing | unknown (decoupled from identity!)
     - contamination: clean | noisy_smeared | occluded | unknown
     - repairability: ready | needs_evidence | hold_no_evidence | blank
2. Separates 4 distinct evidence channels:
     - independent_obs:            unenhanced / neutral visual reads (safe for retrieval & alignment)
     - dgl_conditioned_obs:        views displaying DGL overlay (tagged DGL-conditioned, NOT independent!)
     - conditioned_verifications:  candidate-conditioned checks (compare_glyph / verify_recheck)
     - glyph_diagnosis:            same-stele consensus residual stroke diagnostics (B2)
3. Native v7 decision maker `decide_v7_ledger` reads v7 buckets exclusively (NOT legacy
   `observations`), uses `compare_glyph` compatibility evidence independently, treats DGL
   marking as investigation trigger rather than automatic submit trigger (except explicit
   baseline modes), and emits 5 actions: keep | bg_denoise | stroke_repair | full_rebuild | hold.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

from benchmarks.stele_joint_eval.agent_v6_evidence import _clean_char, _normalize_candidates
from benchmarks.stele_joint_eval.chinese_variants import (
    STELE_VARIANTS,
    canonical_char,
    is_same_char_cs,
    is_simplified_only,
    prefer_traditional_glyph,
)

# Evidence channel tags (strictly separated)
INDEPENDENT_CHANNELS = frozenset({
    "column_read",
    "local_crop",
    "inspect_cell",
    "inspect_context",
    "inspect_cells_batch",
    "compare_local_quality",
})
DGL_CONDITIONED_CHANNELS = frozenset({"inspect_damage"})
CANDIDATE_CONDITIONED_CHANNELS = frozenset({"verify_recheck", "compare_glyph", "g4_panel_verify"})

_SOURCE_WEIGHT = {
    "inspect_cell": 1.25,
    "inspect_cells_batch": 1.15,
    "compare_local_quality": 1.15,
    "inspect_context": 1.05,
    "local_crop": 1.10,
    "column_read": 0.85,
}
_RANK_DECAY = (1.0, 0.52, 0.28, 0.16, 0.10)

REPAIR_ACTIONS = ("keep", "bg_denoise", "stroke_repair", "full_rebuild", "hold")


def ensure_v7_state(cell: dict[str, Any]) -> None:
    cell.setdefault("independent_obs", [])
    cell.setdefault("dgl_conditioned_obs", [])
    cell.setdefault("conditioned_verifications", [])
    cell.setdefault("visual_candidates", [])
    cell.setdefault("glyph_diagnosis", None)
    cell.setdefault("local_quality", None)
    cell.setdefault("region_anomaly", 0.0)
    cell.setdefault("alignment_paths", [])
    cell.setdefault("text_hypotheses", [])
    cell.setdefault("alignment", None)
    cell.setdefault("alignment_ambiguous", False)
    cell.setdefault("v7_state", {
        "occupancy": "unknown",
        "identity": {},
        "integrity": "unknown",
        "contamination": "unknown",
        "repairability": "needs_evidence",
    })


def migrate_legacy_columns_to_v7(cells: list[dict[str, Any]]) -> None:
    """One-time safe import of candidate-agnostic column_read observations into v7 buckets."""
    for c in cells:
        ensure_v7_state(c)
        if not c["independent_obs"]:
            for o in c.get("observations") or []:
                src = o.get("source", "column_read")
                if src in INDEPENDENT_CHANNELS:
                    entry = {
                        "view_id": o.get("view_id", "legacy_col"),
                        "source": src,
                        "tool": o.get("tool"),
                        "observed_character": o.get("observed_character"),
                        "candidates": o.get("candidates") or _normalize_candidates(o),
                        "integrity": _map_legacy_status_to_integrity(o.get("status")),
                        "contamination": "unknown",
                        "conf": float(o.get("conf", 0.5) or 0.5),
                    }
                    c["independent_obs"].append(entry)


def _map_legacy_status_to_integrity(status: str | None) -> str:
    if status == "intact":
        return "intact"
    if status == "partial":
        return "partial_stroke"
    if status in ("erased", "obscured"):
        return "severe_missing"
    return "unknown"


def record_independent_obs(cell: dict[str, Any], view_id: str, source: str, raw: dict[str, Any]) -> dict[str, Any]:
    if source in DGL_CONDITIONED_CHANNELS:
        raise ValueError(f"{source!r} shows DGL overlay; use record_dgl_conditioned_obs()")
    if source in CANDIDATE_CONDITIONED_CHANNELS:
        raise ValueError(f"{source!r} shows candidates; use record_conditioned_verification()")
    ensure_v7_state(cell)
    cands = _normalize_candidates(raw)
    top_ch = cands[0]["char"] if cands else None
    integ = raw.get("integrity") or _map_legacy_status_to_integrity(raw.get("status"))
    contam = raw.get("contamination") or ("unknown" if raw.get("status") != "obscured" else "occluded")
    entry = {
        "view_id": view_id,
        "source": source,
        "tool": raw.get("_tool") or raw.get("tool"),
        "observed_character": top_ch,
        "candidates": cands,
        "visible_radicals": str(raw.get("visible_radicals") or "").strip(),
        "illegible_parts": str(raw.get("illegible_parts") or "").strip(),
        "integrity": integ,
        "contamination": contam,
        "occupancy_hint": raw.get("occupancy"),
        "conf": float(raw.get("conf", 0.5) or 0.5),
    }
    cell["independent_obs"].append(entry)
    return entry


def record_dgl_conditioned_obs(cell: dict[str, Any], view_id: str, source: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Explicitly segregated DGL-overlay observation (cannot masquerade as independent visual)."""
    ensure_v7_state(cell)
    entry = {
        "view_id": view_id,
        "source": source,
        "integrity": raw.get("integrity") or _map_legacy_status_to_integrity(raw.get("status")),
        "contamination": raw.get("contamination") or "unknown",
        "dgl_confirmed_damage": raw.get("dgl_confirmed_damage"),
        "conf": float(raw.get("conf", 0.5) or 0.5),
    }
    cell["dgl_conditioned_obs"].append(entry)
    return entry


def record_conditioned_verification(
    cell: dict[str, Any],
    view_id: str,
    source: str,
    candidates_shown: list[str],
    raw: dict[str, Any],
) -> dict[str, Any]:
    """Segregated candidate-conditioned compatibility evidence (NEVER mutates independent_obs)."""
    ensure_v7_state(cell)
    chosen = _clean_char(raw.get("char"))
    entry = {
        "view_id": view_id,
        "source": source,
        "candidates_shown": list(candidates_shown),
        "verified_character": chosen,
        "matches_candidate": bool(raw.get("matches_candidate", False)),
        "compatibility": raw.get("compatibility") or ("high" if raw.get("matches_candidate") else "low"),
        "integrity": raw.get("integrity") or _map_legacy_status_to_integrity(raw.get("status")),
        "contamination": raw.get("contamination") or "unknown",
        "conf": float(raw.get("conf", 0.5) or 0.5),
    }
    cell["conditioned_verifications"].append(entry)
    return entry


def update_v7_cell_states(cells: list[dict[str, Any]], *, use_stele_relative_glyph: bool = True) -> None:
    """Recompute all 5 orthogonal v7 state variables strictly from their proper channels."""
    # Precompute stele-relative baseline for glyph_diagnosis.missing_stroke_ratio so heavy-noise
    # rubbings (e.g. FS159 median=0.61) are normalized against their own intact distribution.
    miss_vals = []
    for c in cells:
        gd = c.get("glyph_diagnosis") or {}
        if gd.get("status") == "diagnosed" and gd.get("missing_stroke_ratio") is not None:
            ind_ok = any(o.get("integrity") == "intact" for o in (c.get("independent_obs") or []))
            if ind_ok:
                miss_vals.append(float(gd["missing_stroke_ratio"]))
    if len(miss_vals) >= 8:
        miss_vals_s = sorted(miss_vals)
        intact_miss_med = miss_vals_s[len(miss_vals_s) // 2]
        abs_devs = sorted(abs(v - intact_miss_med) for v in miss_vals_s)
        intact_miss_mad = max(0.06, abs_devs[len(abs_devs) // 2] * 1.4826)
    else:
        intact_miss_med = 0.25
        intact_miss_mad = 0.15

    for c in cells:
        ensure_v7_state(c)
        ind = c["independent_obs"]
        # 1. Identity (strictly from independent_obs!)
        canon_scores: dict[str, float] = defaultdict(float)
        canon_forms: dict[str, list[str]] = defaultdict(list)
        for o in ind:
            sw = _SOURCE_WEIGHT.get(o.get("source", "column_read"), 0.85)
            cm = 0.6 + 0.4 * max(0.0, min(1.0, float(o.get("conf", 0.5) or 0.5)))
            cands = o.get("candidates") or _normalize_candidates(o)
            for ri, cand in enumerate(cands):
                ck = cand.get("canon") or canonical_char(cand.get("char"))
                if not ck:
                    continue
                rd = _RANK_DECAY[min(ri, len(_RANK_DECAY) - 1)]
                rm = 0.7 + 0.3 * max(0.0, min(1.0, float(cand.get("raw_score", 1.0) or 1.0)))
                canon_scores[ck] += sw * rd * cm * rm
                ch = _clean_char(cand.get("char"))
                if ch and ch not in canon_forms[ck]:
                    canon_forms[ck].append(ch)
        tot = sum(canon_scores.values())
        ranked = []
        for ck, sc in sorted(canon_scores.items(), key=lambda kv: -kv[1]):
            forms = canon_forms[ck]
            stele_f = [f for f in forms if f in STELE_VARIANTS]
            best_f = stele_f[0] if stele_f else (prefer_traditional_glyph(forms, allow_unambiguous_s2t=False) or forms[0])
            ranked.append({
                "char": best_f,
                "canon": ck,
                "visual_support": round(sc, 4),
                "norm_share": round(sc / max(1e-6, tot), 4),
            })
        top_ch = ranked[0]["char"] if ranked else None
        vis_ambig = bool(len(ranked) >= 2 and ranked[1]["norm_share"] >= 0.25)
        entropy = 0.0
        if len(ranked) >= 2 and tot > 0:
            for item in ranked:
                p = item["visual_support"] / tot
                if p > 1e-9:
                    entropy -= p * math.log(p)
            entropy /= math.log(len(ranked))
        c["visual_candidates"] = ranked[:5]
        c["visual_char"] = top_ch
        c["visual_conf"] = round(ranked[0]["norm_share"], 4) if ranked else 0.0
        c["visual_ambiguous"] = vis_ambig
        c["visual_entropy"] = round(entropy, 4)

        # 2. Occupancy (strictly decoupled from DGL damage!)
        # Determined by ink, independent visual readings, layout rhythm, and explicit occupancy hints.
        ink = float(c.get("ink_fraction", 1.0))
        occ_hints = [o.get("occupancy_hint") for o in ind if o.get("occupancy_hint")]
        if top_ch is not None or ink >= 0.03:
            occupancy = "occupied"
        elif "blank_margin" in occ_hints:
            occupancy = "blank_margin"
        elif "occupied" in occ_hints:
            occupancy = "occupied"
        elif any(o.get("integrity") in ("partial_stroke", "severe_missing") for o in ind):
            # A reader saw physical damage / erased glyph in the lattice slot.
            occupancy = "occupied"
        elif ink < 0.015 and not c.get("region_anomaly", 0.0) >= 0.55:
            occupancy = "blank_margin"
        else:
            occupancy = "unknown"

        # 3. Integrity (strictly decoupled from Identity!)
        # Combines independent visual integrity + same-stele glyph diagnosis (B2) + local quality.
        integ_votes = defaultdict(float)
        for o in ind:
            ig = o.get("integrity")
            if ig and ig != "unknown":
                integ_votes[ig] += _SOURCE_WEIGHT.get(o.get("source", "column_read"), 0.85)
        gd = c.get("glyph_diagnosis") or {}
        if gd.get("status") == "diagnosed":
            miss_r = float(gd.get("missing_stroke_ratio", 0.0))
            if use_stele_relative_glyph:
                z_miss = (miss_r - intact_miss_med) / intact_miss_mad
                gd["missing_z"] = round(z_miss, 3)
                # Only treat as strong missing-stroke evidence when clearly above intact baseline!
                if z_miss >= 2.2:
                    integ_votes["severe_missing"] += 1.0
                elif z_miss >= 1.5:
                    integ_votes["partial_stroke"] += 0.9
                elif z_miss <= 0.3 and float(gd.get("extra_ink_ratio", 0.0)) < 0.25:
                    integ_votes["intact"] += 0.7
            else:
                if miss_r >= 0.42:
                    integ_votes["severe_missing"] += 1.1
                elif miss_r >= 0.22:
                    integ_votes["partial_stroke"] += 1.0
                elif miss_r < 0.12 and float(gd.get("extra_ink_ratio", 0.0)) < 0.20:
                    integ_votes["intact"] += 0.7
        lq = c.get("local_quality") or {}
        if lq.get("relative_contrast_drop", 0.0) >= 0.40:
            integ_votes["partial_stroke"] += 0.6
        if not integ_votes:
            integrity = "unknown"
        elif integ_votes.get("severe_missing", 0.0) >= max(integ_votes.get("partial_stroke", 0.0), integ_votes.get("intact", 0.0)):
            integrity = "severe_missing"
        elif integ_votes.get("partial_stroke", 0.0) >= integ_votes.get("intact", 0.0) * 0.75:
            integrity = "partial_stroke"
        else:
            integrity = "intact"

        # 4. Contamination (noise, smearing, occlusion)
        contam_vals = [o.get("contamination") for o in ind if o.get("contamination") not in (None, "unknown")]
        if gd.get("status") == "diagnosed" and float(gd.get("extra_ink_ratio", 0.0)) >= 0.30:
            contamination = "occluded"
        elif float(c.get("region_anomaly", 0.0)) >= 0.55 or float(lq.get("bg_noise_ratio", 0.0)) >= 1.8:
            contamination = "noisy_smeared"
        elif "occluded" in contam_vals:
            contamination = "occluded"
        elif "noisy_smeared" in contam_vals:
            contamination = "noisy_smeared"
        elif contam_vals:
            contamination = "clean"
        else:
            contamination = "unknown"

        # Keep legacy alias visual_status synchronized for display/debug.
        if occupancy == "blank_margin":
            c["visual_status"] = "empty"
        elif integrity == "severe_missing":
            c["visual_status"] = "erased"
        elif integrity == "partial_stroke":
            c["visual_status"] = "partial"
        elif integrity == "intact":
            c["visual_status"] = "intact"
        else:
            c["visual_status"] = "unknown"

        align = c.get("alignment") or {}
        c["v7_state"] = {
            "occupancy": occupancy,
            "identity": {
                "top_char": top_ch,
                "aligned_char": align.get("source_character") or align.get("character"),
                "offset": align.get("text_offset"),
                "ambiguous": vis_ambig or bool(c.get("alignment_ambiguous")),
                "entropy": c["visual_entropy"],
            },
            "integrity": integrity,
            "contamination": contamination,
            "repairability": "blank" if occupancy == "blank_margin" else (
                "ready" if (align.get("character") or top_ch) else "hold_no_evidence"
            ),
        }


def _compatibility_support(cell: dict[str, Any], target_char: str) -> tuple[str, int, int]:
    """Summarize independent conditioned_verifications + glyph_diagnosis support for target_char."""
    pos = neg = 0
    for v in cell.get("conditioned_verifications") or []:
        shown = v.get("candidates_shown") or []
        if not any(is_same_char_cs(s, target_char) for s in shown):
            continue
        ver_ch = v.get("verified_character")
        comp = v.get("compatibility", "low")
        if v.get("matches_candidate") and ver_ch and is_same_char_cs(ver_ch, target_char) and comp in ("high", "medium"):
            pos += 1
        elif comp == "low" or (ver_ch and not is_same_char_cs(ver_ch, target_char)):
            neg += 1
    gd = cell.get("glyph_diagnosis") or {}
    if gd.get("status") == "diagnosed" and gd.get("char") and is_same_char_cs(gd["char"], target_char):
        if float(gd.get("compatibility_score", 0.0)) >= 0.52:
            pos += 1
        elif float(gd.get("compatibility_score", 0.0)) <= 0.30:
            neg += 1
    if pos > neg:
        return ("support", pos, neg)
    if neg > pos:
        return ("oppose", pos, neg)
    return ("neutral", pos, neg)


def decide_v7_ledger(
    cells: list[dict[str, Any]],
    *,
    dgl_role: str = "inspect_only",
    image_size: tuple[int, int] | None = None,
    min_align_score: float = 10.0,
) -> dict[str, Any]:
    """Native Agent v7 decision maker producing 5 repair actions.

    dgl_role:
      - 'none':         A6 — completely DGL-independent decision.
      - 'inspect_only': A4/A5 — DGL NEVER directly triggers submit; requires independent
                        visual / local quality / glyph diagnosis / region anomaly evidence.
      - 'gate_and':     baseline comparison (DGL AND independent damage).
      - 'gate_or':      baseline comparison (DGL OR independent damage).
    """
    if dgl_role not in ("none", "inspect_only", "gate_and", "gate_or"):
        raise ValueError(f"Unknown dgl_role: {dgl_role!r}")

    update_v7_cell_states(cells)
    slots = []
    action_counts = defaultdict(int)

    for c in cells:
        st = c["v7_state"]
        occ = st["occupancy"]
        integ = st["integrity"]
        contam = st["contamination"]
        dgl_dmg = bool((c.get("dgl_draft") or {}).get("damaged"))
        dgl_cond_confirm = any(
            o.get("dgl_confirmed_damage") is True or o.get("integrity") in ("partial_stroke", "severe_missing")
            for o in (c.get("dgl_conditioned_obs") or [])
        )
        reg_anom = float(c.get("region_anomaly", 0.0))
        gd = c.get("glyph_diagnosis") or {}
        if "missing_z" in gd:
            gd_dmg = gd.get("status") == "diagnosed" and float(gd["missing_z"]) >= 1.5
        else:
            gd_dmg = gd.get("status") == "diagnosed" and float(gd.get("missing_stroke_ratio", 0.0)) >= 0.45
        ind_damaged = integ in ("partial_stroke", "severe_missing") or gd_dmg or reg_anom >= 0.65

        if occ == "blank_margin":
            action = "keep"
            c["disposition"] = "blank"
            c["recovered_character"] = None
            c["evidence_type"] = "blank_margin"
            c["repair_action"] = action
            action_counts[action] += 1
            slots.append(_build_v7_slot(c, action))
            continue

        # Decide whether repair is warranted under dgl_role
        if dgl_role == "none":
            wants_repair = ind_damaged
        elif dgl_role == "inspect_only":
            # DGL alone NEVER triggers repair! It may only contribute if corroborated by
            # independent damage OR explicit DGL-conditioned review + visual/local anomaly.
            lq = c.get("local_quality") or {}
            local_weak = float(lq.get("relative_contrast_drop", 0.0)) >= 0.30 or float(lq.get("bg_noise_ratio", 0.0)) >= 1.6
            wants_repair = ind_damaged or (dgl_dmg and dgl_cond_confirm and local_weak)
        elif dgl_role == "gate_and":
            wants_repair = dgl_dmg and (integ in ("partial_stroke", "severe_missing") or gd_dmg)
        else:  # gate_or
            wants_repair = dgl_dmg or ind_damaged

        if not wants_repair:
            if contam == "noisy_smeared" and integ == "intact":
                action = "bg_denoise"
                c["disposition"] = "intact"
                c["repair_action"] = action
                c["evidence_type"] = "bg_denoise_only"
            else:
                action = "keep"
                c["disposition"] = "intact"
                c["repair_action"] = action
                c["evidence_type"] = "intact_keep"
            c["recovered_character"] = None
            action_counts[action] += 1
            continue

        # Choose target character from alignment (with ambiguity & compatibility guards)
        align = c.get("alignment") or {}
        hyp = align.get("character")
        src_ch = align.get("source_character")
        hyps = c.get("text_hypotheses") or []
        alt_canons = {canonical_char(h.get("character")) for h in hyps if h.get("character")}
        align_score = float(align.get("alignment_score", 0.0))
        unique_ok = bool(hyp) and align_score >= min_align_score and len(alt_canons) <= 1

        if not unique_ok:
            action = "hold"
            c["disposition"] = "hold"
            c["recovered_character"] = None
            c["evidence_type"] = "no_unique_alignment" if hyp else "no_alignment"
            c["repair_action"] = action
            action_counts[action] += 1
            slots.append(_build_v7_slot(c, action))
            continue

        # Resolve preferred Traditional / stele variant glyph
        vis_ch = c.get("visual_char")
        vis_agree = vis_ch is not None and is_same_char_cs(vis_ch, hyp)
        if vis_ch and vis_ch in STELE_VARIANTS and vis_agree:
            target_glyph = vis_ch
        else:
            ordered = [src_ch, hyp, vis_ch] if vis_agree else [src_ch, hyp]
            same = [ch for ch in ordered if ch and is_same_char_cs(ch, hyp)]
            target_glyph = prefer_traditional_glyph(same or [hyp], allow_unambiguous_s2t=True)

        # Consult segregated conditioned_verifications & glyph compatibility as INDEPENDENT evidence!
        comp_verdict, pos_n, neg_n = _compatibility_support(c, target_glyph or hyp)
        # Veto only when independent visual did NOT strongly agree AND compatibility actively opposes!
        vis_top_share = float(c.get("visual_conf", 0.0))
        strong_vis_conflict = (
            vis_ch is not None
            and not vis_agree
            and not c.get("visual_ambiguous")
            and integ == "intact"
            and vis_top_share >= 0.70
        )
        if strong_vis_conflict or (comp_verdict == "oppose" and not (vis_agree and pos_n > 0)):
            action = "hold"
            c["disposition"] = "hold"
            c["recovered_character"] = None
            c["evidence_type"] = "vetoed_by_visual_or_glyph"
            c["repair_action"] = action
            action_counts[action] += 1
            slots.append(_build_v7_slot(c, action))
            continue

        action = "full_rebuild" if integ == "severe_missing" else "stroke_repair"
        c["disposition"] = "submit"
        c["recovered_character"] = target_glyph
        c["repair_action"] = action
        if vis_agree and comp_verdict == "support":
            c["evidence_type"] = "v7_visual_text_glyph_agree"
        elif vis_agree:
            c["evidence_type"] = "v7_visual_text_agree"
        elif integ == "severe_missing":
            c["evidence_type"] = "v7_erased_text_rebuild"
        else:
            c["evidence_type"] = f"v7_{dgl_role}_repair"
        action_counts[action] += 1
        slots.append(_build_v7_slot(c, action))

    return {
        "slots": slots,
        "cells": cells,
        "submit_count": sum(1 for s in slots if s["disposition"] == "submit"),
        "action_counts": dict(action_counts),
        "dgl_role": dgl_role,
    }


def _build_v7_slot(cell: dict[str, Any], action: str) -> dict[str, Any]:
    bbox = cell["bbox_px"]
    align = cell.get("alignment") or {}
    return {
        "cell_id": cell["cell_id"],
        "bbox": bbox,
        "cell_bbox": cell.get("cell_bbox_px") or bbox,
        "glyph_bbox": cell.get("glyph_bbox_px") or bbox,
        "damage_type": "erased" if cell["v7_state"]["integrity"] == "severe_missing" else "partial",
        "repair_action": action,
        "observed_character": cell.get("visual_char"),
        "recovered_character": cell.get("recovered_character"),
        "disposition": cell["disposition"],
        "evidence_type": cell.get("evidence_type", "v7"),
        "confidence": float(cell.get("visual_conf", 0.0)),
        "document_id": align.get("document_id"),
        "alignment_id": align.get("alignment_id"),
        "text_offset": align.get("text_offset"),
        "v7_state": cell["v7_state"],
        "glyph_diagnosis": cell.get("glyph_diagnosis"),
    }
