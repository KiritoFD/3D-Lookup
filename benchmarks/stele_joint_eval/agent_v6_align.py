"""Agent v6 evidence-aware, anchored, multi-path sequence alignment.

Direction 2 upgrades Smith-Waterman to use:
    S(i, j) = w_v * S_visual(i, j) + w_g * S_glyph(i, j) + w_p * S_position(i, j)

Key improvements over legacy smith_waterman:
1. Matches passage char t_j against the cell's full Top-K visual candidate distribution
   (not just top-1 forced OCR), preserving ambiguous observations like 觀/勸/歡.
2. Uses same-stele residual glyph compatibility (S_glyph) when available.
3. Distinguishes physically erased glyph slots (DGL-flagged or damaged reading) from
   intentional blank layout margins, so erased chars and column-head/tail chars are
   aligned instead of silently skipped.
4. Supports high-confidence anchor pinning + between-anchor interpolation.
5. Tracks Top-K alignment paths and clears stale alignment fields on every re-align.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from benchmarks.stele_joint_eval.agent_v5_core import reconstruct_documents, _sim
from benchmarks.stele_joint_eval.agent_v6_evidence import is_likely_erased_slot
from benchmarks.stele_joint_eval.chinese_variants import canonical_char
from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


@dataclass
class MultiAlignResult:
    score: float
    pairs: list[tuple[int, int]]
    text_offset: int
    doc_id: str
    chunk_ids: list[str] = field(default_factory=list)
    cell_to_text: dict[int, str] = field(default_factory=dict)
    cell_to_source: dict[int, str] = field(default_factory=dict)
    cell_to_reason: dict[int, str] = field(default_factory=dict)
    anchor_cells: list[int] = field(default_factory=list)


def _visual_match_score(cell: dict[str, Any], target_canon: str) -> float:
    """Visual evidence term S_visual(i, j) in [-2.0, +2.0] using Top-K candidate distribution."""
    cands = cell.get("visual_candidates") or []
    if not cands:
        vis = cell.get("visual_char")
        if vis:
            cands = [{"char": vis, "canon": _sim(vis), "norm_share": 1.0}]
    if not cands:
        return 0.0  # handled by position/erased term

    for rank_i, cand in enumerate(cands):
        ck = cand.get("canon") or _sim(cand.get("char"))
        if ck == target_canon:
            share = max(0.25, float(cand.get("norm_share", 1.0) if rank_i == 0 else cand.get("norm_share", 0.45)))
            if rank_i == 0:
                return 2.0 * min(1.0, 0.75 + 0.25 * share)
            # Rank 2/3 hit: strong partial positive evidence instead of -2.0 mismatch!
            return 1.35 * min(1.0, 0.55 + 0.45 * share)

    # Not in Top-K candidates: softer penalty for damaged/partial cells than crisp intact cells.
    if cell.get("visual_status") == "intact" and not cell.get("visual_ambiguous"):
        return -2.2
    return -1.1


def evidence_aware_align(
    cells: list[dict[str, Any]],
    text: str,
    *,
    w_v: float = 1.0,
    w_g: float = 0.8,
    w_p: float = 1.0,
    gap_cell_intact: float = -1.3,
    gap_cell_erased: float = -0.8,
    gap_cell_blank: float = 0.0,
    gap_text: float = -1.2,
    erased_diag_bonus: float = 0.35,
    anchor_bonus: float = 0.6,
    glyph_scorer: Callable[[dict[str, Any], str], float] | None = None,
    text_offset: int = 0,
    doc_id: str = "",
    chunk_ids: list[str] | None = None,
    source_text: str | None = None,
) -> MultiAlignResult:
    """Evidence-aware semi-global DP alignment with erased-slot physics and anchor bonus."""
    text_norm = to_simplified(compact(text))
    n, m = len(cells), len(text_norm)
    if n == 0 or m == 0:
        return MultiAlignResult(0.0, [], text_offset, doc_id, chunk_ids or [])
    source_chars = source_text if (source_text is not None and len(source_text) == m) else None
    cols = list(text_norm)

    # Precompute cell flags & candidate sets for fast DP.
    has_vis = [bool(c.get("visual_candidates") or c.get("visual_char")) for c in cells]
    is_erased = [is_likely_erased_slot(c) for c in cells]
    is_anchor = [
        has_vis[i]
        and cells[i].get("visual_status") == "intact"
        and not cells[i].get("visual_ambiguous")
        and not (cells[i].get("dgl_draft") or {}).get("damaged")
        for i in range(n)
    ]

    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    best_val, best_i, best_j = 0.0, 0, 0

    for i in range(1, n + 1):
        ci = cells[i - 1]
        hv = has_vis[i - 1]
        er = is_erased[i - 1]
        an = is_anchor[i - 1]
        srow = score[i]
        prow = score[i - 1]
        brow = back[i]
        # Physically erased cells should be ALIGNED (small bonus/neutral diag), NOT skipped freely.
        if hv:
            cgap_cost = gap_cell_erased if er else gap_cell_intact
        elif er:
            cgap_cost = gap_cell_erased
        else:
            # Genuine blank margin cell (low ink, no DGL damage, no damaged reading)
            cgap_cost = gap_cell_blank

        for j in range(1, m + 1):
            tj = cols[j - 1]
            if hv:
                sv = _visual_match_score(ci, tj)
                sp = anchor_bonus if (an and sv > 1.0) else 0.0
            elif er:
                sv = 0.0
                sp = erased_diag_bonus
            else:
                sv = 0.0
                sp = -0.25
            sg = 0.0
            if glyph_scorer is not None and (er or not an):
                sg = float(glyph_scorer(ci, tj))
            diag = prow[j - 1] + (w_v * sv + w_g * sg + w_p * sp)
            cgap = prow[j] + cgap_cost
            tgap = srow[j - 1] + gap_text
            val, direction = diag, 1
            if cgap > val:
                val, direction = cgap, 2
            if tgap > val:
                val, direction = tgap, 3
            if val <= 0.0:
                val, direction = 0.0, 0
            srow[j] = val
            brow[j] = direction
            if val > best_val:
                best_val, best_i, best_j = val, i, j

    pairs: list[tuple[int, int]] = []
    mapping: dict[int, str] = {}
    mapping_source: dict[int, str] = {}
    reasons: dict[int, str] = {}
    anchors_hit: list[int] = []
    i, j = best_i, best_j
    while i > 0 and j > 0 and back[i][j] != 0:
        d = back[i][j]
        if d == 1:
            ci_idx, tj_idx = i - 1, j - 1
            pairs.append((ci_idx, tj_idx))
            mapping[ci_idx] = cols[tj_idx]
            if source_chars is not None:
                mapping_source[ci_idx] = source_chars[tj_idx]
            if is_anchor[ci_idx] and _visual_match_score(cells[ci_idx], cols[tj_idx]) > 1.0:
                reasons[ci_idx] = "anchor_match"
                anchors_hit.append(ci_idx)
            elif not has_vis[ci_idx] and is_erased[ci_idx]:
                reasons[ci_idx] = "erased_slot_filled"
            elif has_vis[ci_idx]:
                cands = cells[ci_idx].get("visual_candidates") or []
                ck_list = [c.get("canon") or _sim(c.get("char")) for c in cands]
                if cols[tj_idx] in ck_list[1:]:
                    reasons[ci_idx] = "candidate_rank2plus_match"
                elif ck_list and cols[tj_idx] == ck_list[0]:
                    reasons[ci_idx] = "visual_top1_match"
                else:
                    reasons[ci_idx] = "text_override_conflict"
            else:
                reasons[ci_idx] = "blank_or_weak"
            i -= 1
            j -= 1
        elif d == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    anchors_hit.reverse()

    # Edge-anchor interpolation: if a cell immediately BEFORE the first matched anchor
    # (or AFTER the last matched anchor) is an erased slot and the passage has a character
    # right there, fill it directly instead of leaving column-head/tail gaps unrecovered!
    if pairs:
        first_ci, first_tj = pairs[0]
        k = 1
        while first_ci - k >= 0 and first_tj - k >= 0:
            pc = first_ci - k
            pt = first_tj - k
            if is_erased[pc] and not is_anchor[pc]:
                pairs.insert(0, (pc, pt))
                mapping[pc] = cols[pt]
                if source_chars is not None:
                    mapping_source[pc] = source_chars[pt]
                reasons[pc] = "head_anchor_extrapolated"
                k += 1
            else:
                break
        last_ci, last_tj = pairs[-1]
        k = 1
        while last_ci + k < n and last_tj + k < m:
            nc = last_ci + k
            nt = last_tj + k
            if is_erased[nc] and not is_anchor[nc]:
                pairs.append((nc, nt))
                mapping[nc] = cols[nt]
                if source_chars is not None:
                    mapping_source[nc] = source_chars[nt]
                reasons[nc] = "tail_anchor_extrapolated"
                k += 1
            else:
                break

    return MultiAlignResult(
        best_val, pairs, text_offset, doc_id, chunk_ids or [],
        mapping, mapping_source, reasons, anchors_hit,
    )


def clear_stale_alignments(cells: list[dict[str, Any]]) -> None:
    """Explicitly purge all prior alignment state before re-running alignment."""
    for c in cells:
        c["alignment"] = None
        c["text_hypotheses"] = []
        c["alignment_paths"] = []
        c["alignment_ambiguous"] = False


def retrieve_and_align_v6(
    cells: list[dict[str, Any]],
    retriever,
    *,
    top_k: int = 12,
    max_paths: int = 5,
    glyph_scorer: Callable[[dict[str, Any], str], float] | None = None,
) -> dict[str, Any]:
    """Retrieve using independent visual anchors only, then run multi-path anchored alignment."""
    clear_stale_alignments(cells)
    # Build retrieval query strictly from independent visual characters (never verifications).
    query_chars = []
    for c in cells:
        vc = c.get("visual_char")
        if vc:
            query_chars.append(vc)
    query = "".join(query_chars)
    if len(query) < 6:
        return {"hits": [], "docs": [], "best": None, "alignments": []}

    hits = retriever.search_text(query, top_k=top_k * 2)
    docs = reconstruct_documents(retriever, hits, max_docs=4)
    results: list[MultiAlignResult] = []
    chunk_by_id = {d["chunk_id"]: d for d in retriever.docs}
    for doc in docs:
        text = doc["norm_text"]
        source_text = doc.get("source_text") or ""
        span = doc["span"]
        windows: list[tuple[int, int]] = []
        if span:
            windows.append(span)
            windows.append((max(0, span[0] - 600), min(len(text), span[1] + 600)))
        else:
            windows.append((0, min(len(text), 2500)))
        for h in hits:
            if h["doc_id"] != doc["doc_id"]:
                continue
            d = chunk_by_id.get(h["chunk_id"])
            if not d:
                continue
            snip = (d.get("norm_text") or "")[:50]
            p = text.find(snip) if snip else -1
            if p >= 0:
                windows.append((max(0, p - 250), min(len(text), p + 700)))
        seen = set()
        for w0, w1 in windows:
            if (w0, w1) in seen or w1 - w0 < 40:
                continue
            seen.add((w0, w1))
            src_slice = source_text[w0:w1] if len(source_text) == len(text) else None
            res = evidence_aware_align(
                cells, text[w0:w1],
                glyph_scorer=glyph_scorer,
                text_offset=w0, doc_id=doc["doc_id"],
                chunk_ids=doc["hit_chunk_ids"], source_text=src_slice,
            )
            results.append(res)

    if not results:
        return {"hits": hits, "docs": docs, "best": None, "alignments": []}
    results.sort(key=lambda r: -r.score)
    best = results[0]

    # Deduplicate near-identical overlapping window paths keeping Top-K distinct paths.
    distinct: list[MultiAlignResult] = []
    seen_sigs: set[tuple] = set()
    for res in results:
        sig = (res.doc_id, tuple(sorted((ci, res.cell_to_text[ci]) for ci in res.cell_to_text)))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        if res.score >= max(1e-6, best.score * 0.55) or not distinct:
            distinct.append(res)
        if len(distinct) >= max_paths:
            break

    for rank, res in enumerate(distinct):
        aid = f"align_v6_{rank:02d}_{res.doc_id}_{res.text_offset}"
        for ci, ch in res.cell_to_text.items():
            cell = cells[ci]
            src_ch = res.cell_to_source.get(ci)
            cell["text_hypotheses"].append({
                "character": ch,
                "source_character": src_ch,
                "document_id": res.doc_id,
                "alignment_id": aid,
                "alignment_score": round(res.score, 2),
                "reason": res.cell_to_reason.get(ci, "aligned"),
            })
            cell["alignment_paths"].append({
                "rank": rank,
                "doc_id": res.doc_id,
                "score": round(res.score, 2),
                "char": src_ch or ch,
                "reason": res.cell_to_reason.get(ci, "aligned"),
            })

    for ci, ch in best.cell_to_text.items():
        cell = cells[ci]
        hyps = cell.get("text_hypotheses") or []
        alt_canons = {canonical_char(h["character"]) for h in hyps if h.get("character")}
        cell["alignment"] = {
            "character": ch,
            "source_character": best.cell_to_source.get(ci),
            "document_id": best.doc_id,
            "alignment_id": f"align_v6_00_{best.doc_id}_{best.text_offset}",
            "alignment_score": round(best.score, 2),
            "reason": best.cell_to_reason.get(ci, "aligned"),
        }
        cell["alignment_ambiguous"] = len(alt_canons) > 1
    return {"hits": hits, "docs": docs, "best": best, "alignments": distinct}
