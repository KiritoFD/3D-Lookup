"""Agent v6 evidence layer: multi-candidate visual distribution & strict evidence separation.

Key design invariants:
1. Independent visual observations (column_read, local_crop, inspect_cell, inspect_context,
   inspect_damage) are stored separately from candidate-conditioned verifications
   (verify_recheck, compare_glyph).
2. Candidate-conditioned verifications NEVER overwrite visual_char or enter retrieval /
   sequence alignment, eliminating confirmation-bias self-reinforcement.
3. Character reading and physical damage status are decoupled: partial/damaged cells keep
   their Top-K visible candidates and visible/illegible stroke descriptors rather than being
   collapsed to null.
4. Model-reported confidence is used strictly as a ranking feature, never treated as a
   calibrated probability.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any

from benchmarks.stele_joint_eval.chinese_variants import (
    STELE_VARIANTS,
    canonical_char,
    is_ambiguous_s2t,
    is_same_char_cs,
    is_simplified_only,
    prefer_traditional_glyph,
)

INDEPENDENT_SOURCES = frozenset({
    "column_read",
    "local_crop",
    "inspect_cell",
    "inspect_context",
    "inspect_damage",
})

CONDITIONED_SOURCES = frozenset({
    "verify_recheck",
    "compare_glyph",
    "same_glyph_verify",
})

# Fixed ranking weights (heuristics for relative ordering, NOT calibrated probabilities).
_SOURCE_WEIGHT = {
    "inspect_cell": 1.25,
    "local_crop": 1.15,
    "inspect_context": 1.05,
    "inspect_damage": 0.90,
    "column_read": 0.85,
}
_RANK_DECAY = (1.0, 0.52, 0.28, 0.16, 0.10)


def _clean_char(ch: Any) -> str | None:
    if not isinstance(ch, str):
        return None
    s = ch.strip()
    if len(s) != 1 or s in ("□", "?", ""):
        return None
    return s


def _normalize_candidates(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract ordered Top-K character candidates from a VLM observation payload."""
    out: list[dict[str, Any]] = []
    seen_canon: set[str] = set()
    raw_cands = raw.get("candidates")
    if isinstance(raw_cands, list):
        for idx, item in enumerate(raw_cands[:5]):
            if isinstance(item, str):
                ch = _clean_char(item)
                rank_score = _RANK_DECAY[min(idx, len(_RANK_DECAY) - 1)]
            elif isinstance(item, dict):
                ch = _clean_char(item.get("char"))
                raw_s = item.get("score", item.get("conf"))
                if isinstance(raw_s, (int, float)):
                    rank_score = max(0.05, min(1.0, float(raw_s)))
                else:
                    rank_score = _RANK_DECAY[min(idx, len(_RANK_DECAY) - 1)]
            else:
                continue
            if not ch:
                continue
            ck = canonical_char(ch)
            if not ck or ck in seen_canon:
                continue
            seen_canon.add(ck)
            out.append({"char": ch, "canon": ck, "rank": len(out) + 1, "raw_score": round(rank_score, 4)})
    # Ensure legacy single 'char' field is included at rank 1 if missing.
    raw_single = raw.get("char")
    if raw_single in (None, "", "?", "null"):
        raw_single = raw.get("observed_character")
    legacy = _clean_char(raw_single)
    if legacy:
        ck = canonical_char(legacy)
        if ck and ck not in seen_canon:
            out.insert(0, {
                "char": legacy,
                "canon": ck,
                "rank": 1,
                "raw_score": round(max(0.05, min(1.0, float(raw.get("conf", 0.5) or 0.5))), 4),
            })
            for i, item in enumerate(out):
                item["rank"] = i + 1
    return out[:5]


def ensure_v6_buckets(cell: dict[str, Any]) -> None:
    """Initialize separated evidence buckets without erasing legacy fields."""
    cell.setdefault("independent_obs", [])
    cell.setdefault("conditioned_verifications", [])
    cell.setdefault("visual_candidates", [])
    cell.setdefault("glyph_matches", [])
    cell.setdefault("alignment_paths", [])
    # One-time migration from legacy mixed 'observations' list.
    if not cell["independent_obs"] and not cell["conditioned_verifications"] and cell.get("observations"):
        for obs in cell["observations"]:
            src = obs.get("source", "column_read")
            if src in CONDITIONED_SOURCES:
                cell["conditioned_verifications"].append(dict(obs))
            else:
                entry = dict(obs)
                if "candidates" not in entry:
                    entry["candidates"] = _normalize_candidates(entry)
                cell["independent_obs"].append(entry)


def add_independent_observation(cell: dict[str, Any], view_id: str, source: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Record a candidate-agnostic visual observation (safe to feed retrieval & alignment)."""
    if source in CONDITIONED_SOURCES:
        raise ValueError(f"Source {source!r} is candidate-conditioned; use add_conditioned_verification()")
    ensure_v6_buckets(cell)
    cands = _normalize_candidates(raw)
    top_ch = cands[0]["char"] if cands else None
    entry = {
        "view_id": view_id,
        "source": source,
        "tool": raw.get("_tool") or raw.get("tool"),
        "observed_character": top_ch,
        "candidates": cands,
        "visible_radicals": str(raw.get("visible_radicals") or "").strip(),
        "illegible_parts": str(raw.get("illegible_parts") or "").strip(),
        "status": raw.get("status") or ("erased" if top_ch is None else "intact"),
        "conf": float(raw.get("conf", 0.5) or 0.5),
    }
    cell["independent_obs"].append(entry)
    cell.setdefault("observations", []).append(entry)
    return entry


def add_conditioned_verification(
    cell: dict[str, Any],
    view_id: str,
    source: str,
    candidates_shown: list[str],
    raw: dict[str, Any],
) -> dict[str, Any]:
    """Record a candidate-conditioned verification strictly outside independent visual state."""
    ensure_v6_buckets(cell)
    chosen = _clean_char(raw.get("char"))
    entry = {
        "view_id": view_id,
        "source": source,
        "tool": raw.get("_tool") or raw.get("tool"),
        "candidates_shown": list(candidates_shown),
        "verified_character": chosen,
        "matches_candidate": bool(raw.get("matches_candidate", False)),
        "compatibility": raw.get("compatibility") or ("high" if raw.get("matches_candidate") else "low"),
        "status": raw.get("status") or "unknown",
        "conf": float(raw.get("conf", 0.5) or 0.5),
    }
    cell["conditioned_verifications"].append(entry)
    # Deliberately NOT appended to independent_obs or used by aggregate_independent_visual().
    return entry


def aggregate_independent_visual(cell: dict[str, Any]) -> dict[str, Any]:
    """Build Top-K visual candidate distribution strictly from independent visual observations.

    Decouples character hypothesis aggregation from damage status so partial characters
    retain their full candidate distribution (e.g. 觀 / 勸 / 歡).
    """
    ensure_v6_buckets(cell)
    obs = cell["independent_obs"]
    canon_scores: dict[str, float] = defaultdict(float)
    canon_forms: dict[str, list[str]] = defaultdict(list)
    canon_sources: dict[str, set[str]] = defaultdict(set)
    canon_views: dict[str, int] = defaultdict(int)

    for o in obs:
        src_w = _SOURCE_WEIGHT.get(o.get("source", "column_read"), 0.85)
        # Treat conf gently as a bounded ranking modifier [0.6, 1.0], never a raw probability.
        conf_mod = 0.6 + 0.4 * max(0.0, min(1.0, float(o.get("conf", 0.5) or 0.5)))
        cands = o.get("candidates") or _normalize_candidates(o)
        for rank_i, cand in enumerate(cands):
            ck = cand.get("canon") or canonical_char(cand.get("char"))
            if not ck:
                continue
            r_decay = _RANK_DECAY[min(rank_i, len(_RANK_DECAY) - 1)]
            # Combine rank decay and gentle raw score modifier.
            c_mod = 0.7 + 0.3 * max(0.0, min(1.0, float(cand.get("raw_score", 1.0) or 1.0)))
            canon_scores[ck] += src_w * r_decay * conf_mod * c_mod
            ch = _clean_char(cand.get("char"))
            if ch and ch not in canon_forms[ck]:
                canon_forms[ck].append(ch)
            canon_sources[ck].add(o.get("source", "column_read"))
            canon_views[ck] += 1

    ranked: list[dict[str, Any]] = []
    total_score = sum(canon_scores.values())
    for ck, sc in sorted(canon_scores.items(), key=lambda kv: (-kv[1], -canon_views[kv[0]])):
        forms = canon_forms[ck]
        # Prefer authentic carved stele variant or Traditional form within same canonical key.
        stele_forms = [f for f in forms if f in STELE_VARIANTS]
        best_form = stele_forms[0] if stele_forms else (prefer_traditional_glyph(forms, allow_unambiguous_s2t=False) or forms[0])
        ranked.append({
            "char": best_form,
            "canon": ck,
            "forms_seen": forms,
            "visual_support": round(sc, 4),
            "norm_share": round(sc / max(1e-6, total_score), 4),
            "view_count": canon_views[ck],
            "sources": sorted(canon_sources[ck]),
        })

    # Normalized entropy flags genuine visual ambiguity (e.g. 觀 vs 勸 vs 歡).
    entropy = 0.0
    if len(ranked) >= 2 and total_score > 0:
        for item in ranked:
            p = item["visual_support"] / total_score
            if p > 1e-9:
                entropy -= p * math.log(p)
        entropy /= math.log(len(ranked))

    # Determine independent damage status separately from char reading.
    statuses = [o.get("status") for o in obs if o.get("status")]
    ink = float(cell.get("ink_fraction", 1.0))
    top_char = ranked[0]["char"] if ranked else None
    if not obs:
        vis_status = "unknown"
    elif ink < 0.02 and not top_char:
        vis_status = "empty"
    elif top_char is None and any(s in ("erased", "obscured") for s in statuses):
        vis_status = "erased" if ink < 0.05 else "obscured"
    elif any(s == "partial" for s in statuses):
        vis_status = "partial"
    elif any(s in ("erased", "obscured") for s in statuses):
        vis_status = "partial" if top_char else "obscured"
    elif top_char is not None:
        vis_status = "intact"
    else:
        vis_status = "erased" if ink < 0.05 else "obscured"

    cell["visual_candidates"] = ranked[:5]
    cell["visual_char"] = top_char
    cell["visual_status"] = vis_status
    cell["visual_entropy"] = round(entropy, 4)
    cell["visual_ambiguous"] = bool(
        len(ranked) >= 2 and ranked[1]["norm_share"] >= 0.25
    )
    # Keep a scalar ranking score (NOT a calibrated probability) for downstream ordering.
    cell["visual_conf"] = round(ranked[0]["norm_share"], 4) if ranked else 0.0
    cell["visual_source"] = "independent_dist" if ranked else None
    cell["visual_radicals"] = next((o.get("visible_radicals") for o in reversed(obs) if o.get("visible_radicals")), "")
    cell["illegible_parts"] = next((o.get("illegible_parts") for o in reversed(obs) if o.get("illegible_parts")), "")
    return {
        "visual_char": top_char,
        "visual_status": vis_status,
        "visual_candidates": ranked[:5],
        "visual_entropy": round(entropy, 4),
        "visual_ambiguous": cell["visual_ambiguous"],
    }


def update_all_independent_visual(cells: list[dict[str, Any]]) -> None:
    for c in cells:
        aggregate_independent_visual(c)


def is_likely_erased_slot(cell: dict[str, Any]) -> bool:
    """Distinguish a physically erased character slot from an intentional blank layout margin."""
    dgl_damaged = bool((cell.get("dgl_draft") or {}).get("damaged"))
    if dgl_damaged:
        return True
    vis_st = cell.get("visual_status", "unknown")
    if vis_st in ("partial", "erased", "obscured", "conflict"):
        return True
    obs = cell.get("independent_obs") or cell.get("observations") or []
    if any(o.get("status") in ("partial", "erased", "obscured") for o in obs):
        return True
    return False


def classify_uncertainty(cell: dict[str, Any]) -> tuple[str, float]:
    """Identify the primary source of uncertainty and return (kind, priority_score)."""
    ensure_v6_buckets(cell)
    vis = cell.get("visual_char")
    vis_st = cell.get("visual_status", "unknown")
    vis_ambig = bool(cell.get("visual_ambiguous"))
    dgl_damaged = bool((cell.get("dgl_draft") or {}).get("damaged"))
    align = cell.get("alignment") or {}
    hyp = align.get("character")
    alt_hyps = {canonical_char(h.get("character")) for h in (cell.get("text_hypotheses") or []) if h.get("character")}
    paths_ambig = bool(cell.get("alignment_ambiguous")) or len(alt_hyps) > 1
    ink = float(cell.get("ink_fraction", 1.0))

    # 1. Alignment shift / multi-path ambiguity
    if paths_ambig and hyp is not None:
        if len(alt_hyps) > 1:
            return ("retrieval_multi_candidate", 0.90)
        return ("alignment_shift", 0.85)

    # 2. Script / Traditional-Simplified / stele variant ambiguity
    for ch in (vis, hyp):
        if ch and is_ambiguous_s2t(ch) and is_simplified_only(ch):
            return ("script_variant", 0.82)
    if vis and hyp and is_same_char_cs(vis, hyp) and vis != align.get("source_character"):
        if (vis in STELE_VARIANTS) or is_simplified_only(vis):
            return ("script_variant", 0.72)

    # 3. Direct conflict between independent visual distribution and alignment
    vis_canons = {c["canon"] for c in cell.get("visual_candidates", [])}
    if hyp and vis_canons and canonical_char(hyp) not in vis_canons:
        return ("glyph_blurry", 0.95 if dgl_damaged else 0.88)

    # 4. Blurry / ambiguous glyph (Top-2 candidates close)
    if vis_ambig or (vis_st == "partial" and cell.get("visual_conf", 0.0) < 0.75):
        return ("glyph_blurry", 0.84 if dgl_damaged else 0.70)

    # 5. Damage state uncertain (DGL disagrees with visual intact/erased or borderline ink)
    if (dgl_damaged and vis_st == "intact") or (not dgl_damaged and vis_st in ("erased", "obscured") and ink >= 0.04):
        return ("damage_uncertain", 0.78 if dgl_damaged else 0.62)

    # 6. No effective evidence yet
    if vis is None and hyp is None:
        if ink >= 0.03 or dgl_damaged:
            return ("glyph_blurry", 0.80)
        return ("no_evidence", 0.15)

    return ("resolved", 0.0)
