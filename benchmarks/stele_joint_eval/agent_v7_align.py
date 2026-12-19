"""Agent v7 true anchored semi-global banded alignment & distinct Top-K path finder (C1).

Fixes all v6 alignment gaps:
1. True semi-global DP (free start/end offset in the passage, NO mid-sequence zero-reset!).
   Guarantees global monotonic consistency across anchors, eliminating fragmented local jumps.
2. Uses decoupled v7 `occupancy` & `integrity` (NEVER assumes DGL damage == erased!).
3. Pre-caches glyph compatibility scores outside the DP inner loop.
4. Returns genuinely distinct Top-K document positions & alternative competing paths,
   saving exact `text_offset` in the source document for every recovered character.
5. Rejects out-of-corpus / low-anchor-density alignments cleanly instead of fabricating matches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from benchmarks.stele_joint_eval.agent_v5_core import reconstruct_documents, _sim
from benchmarks.stele_joint_eval.agent_v7_state import update_v7_cell_states
from benchmarks.stele_joint_eval.chinese_variants import canonical_char
from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


@dataclass
class AnchoredPath:
    score: float
    anchor_matches: int
    anchor_ratio: float
    text_offset: int
    doc_id: str
    pairs: list[tuple[int, int]] = field(default_factory=list)
    cell_to_text: dict[int, str] = field(default_factory=dict)
    cell_to_source: dict[int, str] = field(default_factory=dict)
    cell_to_offset: dict[int, int] = field(default_factory=dict)
    cell_to_reason: dict[int, str] = field(default_factory=dict)


def _visual_score(cell: dict[str, Any], target_canon: str) -> tuple[float, str]:
    cands = cell.get("visual_candidates") or []
    if not cands and cell.get("visual_char"):
        cands = [{"char": cell["visual_char"], "canon": _sim(cell["visual_char"]), "norm_share": 1.0}]
    if not cands:
        return 0.0, "no_visual"
    for ri, cand in enumerate(cands):
        ck = cand.get("canon") or _sim(cand.get("char"))
        if ck == target_canon:
            sh = max(0.25, float(cand.get("norm_share", 1.0 if ri == 0 else 0.45)))
            if ri == 0:
                return 2.0 * (0.75 + 0.25 * sh), "top1_match"
            return 1.35 * (0.55 + 0.45 * sh), "rank2plus_match"
    integ = (cell.get("v7_state") or {}).get("integrity") or cell.get("visual_status")
    if integ == "intact" and not cell.get("visual_ambiguous"):
        return -2.4, "intact_mismatch"
    return -1.0, "damaged_mismatch"


def anchored_semiglobal_align(
    cells: list[dict[str, Any]],
    text: str,
    *,
    text_offset: int = 0,
    doc_id: str = "",
    source_text: str | None = None,
    glyph_score_cache: dict[tuple[str, str], float] | None = None,
    w_v: float = 1.0,
    w_g: float = 0.6,
    w_p: float = 1.0,
    gap_cell_occupied: float = -1.6,
    gap_cell_blank: float = -0.05,
    gap_text: float = -1.35,
    erased_diag_bonus: float = 0.30,
    anchor_bonus: float = 0.65,
    start_hint: int | None = None,
    band_width: int | None = None,
) -> AnchoredPath:
    """Semi-global DP: query (cells) aligns end-to-end inside a free slice of text[0..m].

    Unlike local Smith-Waterman, scores are NOT clamped to 0 mid-sequence — every cell
    is forced to align monotonically as either matched, erased, or blank-margin skip.
    """
    text_norm = to_simplified(compact(text))
    n, m = len(cells), len(text_norm)
    if n == 0 or m == 0:
        return AnchoredPath(-1e9, 0, 0.0, text_offset, doc_id)
    src_chars = source_text if (source_text is not None and len(source_text) == m) else None
    cols = list(text_norm)
    gcache = glyph_score_cache or {}

    occ_flags = []
    integ_flags = []
    has_vis = []
    is_anchor = []
    for c in cells:
        st = c.get("v7_state") or {}
        occ = st.get("occupancy")
        if not occ or occ == "unknown":
            occ = "blank_margin" if (float(c.get("ink_fraction", 1.0)) < 0.015 and not c.get("visual_char")) else "occupied"
        integ = st.get("integrity") or c.get("visual_status") or "unknown"
        hv = bool(c.get("visual_candidates") or c.get("visual_char"))
        occ_flags.append(occ)
        integ_flags.append(integ)
        has_vis.append(hv)
        is_anchor.append(hv and integ == "intact" and not c.get("visual_ambiguous"))

    NEG_INF = -1e9
    # Free start position in text (dp[0][j] = 0 for all j in 0..m)
    dp = [[NEG_INF] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        dp[0][j] = 0.0

    for i in range(1, n + 1):
        ci = cells[i - 1]
        cid = ci.get("cell_id", "")
        hv = has_vis[i - 1]
        occ = occ_flags[i - 1]
        integ = integ_flags[i - 1]
        an = is_anchor[i - 1]
        prow = dp[i - 1]
        crow = dp[i]
        brow = back[i]

        # Banded search when start_hint is supplied (fast for 1024-4096 char long windows!)
        if start_hint is not None and band_width is not None:
            j_lo = max(1, start_hint + i - band_width)
            j_hi = min(m, start_hint + i + band_width)
        else:
            j_lo, j_hi = 1, m

        cgap_cost = gap_cell_blank if (occ == "blank_margin" and not hv) else gap_cell_occupied
        for j in range(j_lo, j_hi + 1):
            tj = cols[j - 1]
            if hv:
                sv, _ = _visual_score(ci, tj)
                sp = anchor_bonus if (an and sv > 1.0) else 0.0
            elif occ == "occupied" or integ in ("partial_stroke", "severe_missing", "erased", "partial"):
                sv = 0.0
                sp = erased_diag_bonus
            else:
                sv = 0.0
                sp = -0.35
            sg = gcache.get((cid, tj), 0.0) if gcache else 0.0
            diag = prow[j - 1] + (w_v * sv + w_g * sg + w_p * sp)
            cgap = prow[j] + cgap_cost
            tgap = crow[j - 1] + gap_text
            val, d = diag, 1
            if cgap > val:
                val, d = cgap, 2
            if tgap > val:
                val, d = tgap, 3
            crow[j] = val
            brow[j] = d

    # Free end position in text (maximize dp[n][j] over j in 0..m)
    best_j = max(range(m + 1), key=lambda j: dp[n][j])
    best_val = dp[n][best_j]
    if best_val <= NEG_INF / 2:
        return AnchoredPath(0.0, 0, 0.0, text_offset, doc_id)

    pairs: list[tuple[int, int]] = []
    mapping: dict[int, str] = {}
    mapping_src: dict[int, str] = {}
    mapping_off: dict[int, int] = {}
    reasons: dict[int, str] = {}
    anchor_matches = 0
    total_anchors = max(1, sum(1 for a in is_anchor if a))

    i, j = n, best_j
    while i > 0 and j >= 0:
        d = back[i][j]
        if d == 1 and j > 0:
            ci_idx, tj_idx = i - 1, j - 1
            pairs.append((ci_idx, tj_idx))
            mapping[ci_idx] = cols[tj_idx]
            mapping_off[ci_idx] = text_offset + tj_idx
            if src_chars is not None:
                mapping_src[ci_idx] = src_chars[tj_idx]
            _, vr = _visual_score(cells[ci_idx], cols[tj_idx])
            if is_anchor[ci_idx] and vr == "top1_match":
                anchor_matches += 1
                reasons[ci_idx] = "anchor_match"
            elif not has_vis[ci_idx] and occ_flags[ci_idx] == "occupied":
                reasons[ci_idx] = "erased_slot_filled"
            else:
                reasons[ci_idx] = vr
            i -= 1
            j -= 1
        elif d == 2:
            i -= 1
        elif d == 3 and j > 0:
            j -= 1
        else:
            break
    pairs.reverse()
    anchor_ratio = anchor_matches / total_anchors
    return AnchoredPath(
        round(best_val, 3), anchor_matches, round(anchor_ratio, 4),
        text_offset, doc_id, pairs, mapping, mapping_src, mapping_off, reasons,
    )


def find_topk_distinct_paths(
    cells: list[dict[str, Any]],
    text: str,
    *,
    doc_id: str = "",
    text_offset: int = 0,
    source_text: str | None = None,
    glyph_score_cache: dict[tuple[str, str], float] | None = None,
    k: int = 4,
    min_separation: int = 12,
    band_width: int = 24,
) -> list[AnchoredPath]:
    """Locate genuinely distinct starting offsets via anchor k-mer hits + banded semi-global DP."""
    text_norm = to_simplified(compact(text))
    n, m = len(cells), len(text_norm)
    if n == 0 or m == 0:
        return []
    # Gather seed offsets using 3-gram anchor hits from high-conf visible chars.
    seed_votes: dict[int, int] = {}
    idx_chars = [(i, canonical_char(c.get("visual_char"))) for i, c in enumerate(cells) if c.get("visual_char")]
    for a in range(len(idx_chars) - 2):
        i0, ch0 = idx_chars[a]
        i1, ch1 = idx_chars[a + 1]
        i2, ch2 = idx_chars[a + 2]
        if i1 - i0 == 1 and i2 - i1 == 1 and ch0 and ch1 and ch2:
            gram = ch0 + ch1 + ch2
            pos = text_norm.find(gram)
            hits = 0
            while pos >= 0 and hits < 25:
                est_start = max(0, pos - i0)
                bucket = (est_start // 4) * 4
                seed_votes[bucket] = seed_votes.get(bucket, 0) + 1
                pos = text_norm.find(gram, pos + 1)
                hits += 1

    # Always include full unbanded pass if text is short or seeds are scarce.
    if m <= 320 or not seed_votes:
        p = anchored_semiglobal_align(
            cells, text_norm, text_offset=text_offset, doc_id=doc_id,
            source_text=source_text, glyph_score_cache=glyph_score_cache,
        )
        return [p] if p.pairs else []

    # Rank distinct candidate start clusters.
    ranked_seeds = sorted(seed_votes.items(), key=lambda kv: -kv[1])
    chosen_starts: list[int] = []
    for st, _ in ranked_seeds:
        if all(abs(st - prev) >= min_separation for prev in chosen_starts):
            chosen_starts.append(st)
        if len(chosen_starts) >= k * 2:
            break

    paths: list[AnchoredPath] = []
    for st in chosen_starts:
        p = anchored_semiglobal_align(
            cells, text_norm, text_offset=text_offset, doc_id=doc_id,
            source_text=source_text, glyph_score_cache=glyph_score_cache,
            start_hint=st, band_width=band_width,
        )
        if p.pairs:
            paths.append(p)
    paths.sort(key=lambda x: -x.score)
    # Deduplicate by start offset of first aligned pair.
    distinct: list[AnchoredPath] = []
    for p in paths:
        first_off = p.cell_to_offset.get(p.pairs[0][0], -9999)
        if all(abs(first_off - d.cell_to_offset.get(d.pairs[0][0], -9999)) >= min_separation for d in distinct):
            distinct.append(p)
        if len(distinct) >= k:
            break
    return distinct


def retrieve_and_align_v7(
    cells: list[dict[str, Any]],
    retriever,
    *,
    top_k: int = 12,
    max_docs: int = 4,
    max_paths: int = 6,
    glyph_score_cache: dict[tuple[str, str], float] | None = None,
    min_anchor_ratio: float = 0.25,
    min_score_per_cell: float = 0.35,
) -> dict[str, Any]:
    """Closed-loop v7 retrieval + multi-path anchored semi-global alignment with OOC rejection."""
    update_v7_cell_states(cells)
    for c in cells:
        c["alignment"] = None
        c["text_hypotheses"] = []
        c["alignment_paths"] = []
        c["alignment_ambiguous"] = False

    query = "".join(c["visual_char"] for c in cells if c.get("visual_char"))
    if len(query) < 6:
        return {"hits": [], "docs": [], "best": None, "alignments": [], "rejected_ooc": True}

    hits = retriever.search_text(query, top_k=top_k * 2)
    docs = reconstruct_documents(retriever, hits, max_docs=max_docs)
    all_paths: list[AnchoredPath] = []
    for doc in docs:
        text = doc["norm_text"]
        src_text = doc.get("source_text") or ""
        span = doc["span"]
        w0, w1 = (max(0, span[0] - 800), min(len(text), span[1] + 800)) if span else (0, min(len(text), 4096))
        if w1 - w0 < 40:
            continue
        src_slice = src_text[w0:w1] if len(src_text) == len(text) else None
        dp_paths = find_topk_distinct_paths(
            cells, text[w0:w1], doc_id=doc["doc_id"], text_offset=w0,
            source_text=src_slice, glyph_score_cache=glyph_score_cache,
            k=3, min_separation=16, band_width=32,
        )
        all_paths.extend(dp_paths)

    if not all_paths:
        return {"hits": hits, "docs": docs, "best": None, "alignments": [], "rejected_ooc": True}
    all_paths.sort(key=lambda p: -p.score)
    best = all_paths[0]

    # Out-of-corpus / low-anchor rejection gate!
    n_occ = max(1, sum(1 for c in cells if (c.get("v7_state") or {}).get("occupancy") != "blank_margin"))
    if best.anchor_ratio < min_anchor_ratio or (best.score / n_occ) < min_score_per_cell:
        return {"hits": hits, "docs": docs, "best": best, "alignments": all_paths[:max_paths], "rejected_ooc": True}

    kept = [p for i, p in enumerate(all_paths[:max_paths]) if i == 0 or p.score >= max(1e-6, best.score * 0.65)]
    for rank, p in enumerate(kept):
        aid = f"align_v7_{rank:02d}_{p.doc_id}_{p.text_offset}"
        for ci, ch in p.cell_to_text.items():
            cell = cells[ci]
            src_ch = p.cell_to_source.get(ci)
            cell["text_hypotheses"].append({
                "character": ch,
                "source_character": src_ch,
                "document_id": p.doc_id,
                "alignment_id": aid,
                "text_offset": p.cell_to_offset.get(ci),
                "alignment_score": round(p.score, 2),
                "reason": p.cell_to_reason.get(ci, "aligned"),
            })
            cell["alignment_paths"].append({
                "rank": rank,
                "doc_id": p.doc_id,
                "text_offset": p.cell_to_offset.get(ci),
                "score": round(p.score, 2),
                "char": src_ch or ch,
            })

    for ci, ch in best.cell_to_text.items():
        cell = cells[ci]
        alt_canons = {canonical_char(h["character"]) for h in cell["text_hypotheses"] if h.get("character")}
        cell["alignment"] = {
            "character": ch,
            "source_character": best.cell_to_source.get(ci),
            "document_id": best.doc_id,
            "alignment_id": f"align_v7_00_{best.doc_id}_{best.text_offset}",
            "text_offset": best.cell_to_offset.get(ci),
            "alignment_score": round(best.score, 2),
            "anchor_ratio": best.anchor_ratio,
            "reason": best.cell_to_reason.get(ci, "aligned"),
        }
        cell["alignment_ambiguous"] = len(alt_canons) > 1
    return {"hits": hits, "docs": docs, "best": best, "alignments": kept, "rejected_ooc": False}
