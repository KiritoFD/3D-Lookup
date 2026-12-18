"""Upgraded CPU retrieval with multi-gap wildcards, full-candidate uniqueness check, and evidence states."""

from __future__ import annotations

import re
from pathlib import Path

from benchmarks.stele_joint_eval.chinese_variants import prefer_traditional_glyph
from benchmarks.text_recovery.corpus_builder import to_simplified
from benchmarks.text_recovery.retriever import BM25GramRetriever, parse_wildcard_query
from stele3d.retrieval import compact


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def parse_multi_gap_query(query: str) -> tuple[list[str], list[int]]:
    """Split query containing one or more □ runs into (literal_segments, gap_lengths)."""
    q = to_simplified(query.strip())
    parts = re.split(r"(□+)", q)
    segments: list[str] = []
    gaps: list[int] = []
    buf = ""
    for part in parts:
        if not part:
            continue
        if set(part) == {"□"}:
            segments.append(compact(buf))
            gaps.append(len(part))
            buf = ""
        else:
            buf += part
    segments.append(compact(buf))
    return segments, gaps


def _build_multi_gap_regex(segments: list[str], gaps: list[int], target_idx: int = 0) -> re.Pattern | None:
    if not gaps:
        return None
    parts = [re.escape(segments[0])]
    for i, g in enumerate(gaps):
        group_name = f"g{i}"
        parts.append(f"(?P<{group_name}>[\\u4e00-\\u9fff]{{{g}}})")
        parts.append(re.escape(segments[i + 1]))
    pat = "".join(parts)
    if not any(segments):
        return None
    return re.compile(pat)


class JointRetriever(BM25GramRetriever):
    """CPU 2/3/4-gram + BM25 + multi-gap wildcard + full-corpus uniqueness & edit-distance rerank."""

    def _exact_candidate_ids(self, segments: list[str]) -> set[int] | None:
        """Return docs containing the rarest gram of every literal segment.

        Any exact multi-gap match must contain every literal segment verbatim,
        so intersecting the rarest-gram postings of all segments is a complete
        candidate set for exact matches. This avoids missing a unique answer
        outside an arbitrary BM25 top-k cutoff while keeping the set small.
        """
        candidate_sets: list[set[int]] = []
        for segment in segments:
            grams: list[str] = []
            for size in (4, 3, 2):
                grams = [segment[i:i + size] for i in range(len(segment) - size + 1)]
                if grams:
                    break
            if not grams:
                continue
            rarest = min(grams, key=lambda gram: len(self.postings.get(gram, [])))
            candidate_sets.append({doc_idx for doc_idx, _ in self.postings.get(rarest, [])})
        if not candidate_sets:
            return None
        result = candidate_sets[0]
        for other in candidate_sets[1:]:
            result &= other
            if not result:
                break
        return result

    def _collect_all_candidate_chunks(self, query: str, limit: int = 60) -> list[dict]:
        """Use n-gram postings to retrieve a bounded candidate set, then BM25 score."""
        return self.search_text(query, top_k=limit)

    def search_with_status(self, query: str, top_k: int = 5, target_gap_index: int = 0) -> dict:
        segments, gaps = parse_multi_gap_query(query)
        if not gaps:
            return {
                "status": "no_match",
                "unique_answer": None,
                "candidates": [],
                "source_ids": [],
                "hits": [],
            }

        exact_ids = self._exact_candidate_ids(segments)
        hits = self._collect_all_candidate_chunks(query, limit=max(60, top_k * 12))
        if exact_ids:
            known = {h["chunk_id"] for h in hits}
            bm25_scores = {h["chunk_id"]: h["score"] for h in hits}
            for doc_idx in sorted(exact_ids):
                doc = self.docs[doc_idx]
                if doc["chunk_id"] in known:
                    continue
                hits.append({
                    "chunk_id": doc["chunk_id"],
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "juan": doc["juan"],
                    "edition": doc["edition"],
                    "score": bm25_scores.get(doc["chunk_id"], 0.0),
                    "matched_fill": "",
                    "snippet": doc["text"][:112],
                    "_doc_idx": doc_idx,
                })
        if not hits:
            return {
                "status": "no_match",
                "unique_answer": None,
                "candidates": [],
                "source_ids": [],
                "hits": [],
            }

        pat = _build_multi_gap_regex(segments, gaps, target_idx=target_gap_index)
        left = segments[target_gap_index] if target_gap_index < len(segments) else ""
        right = segments[target_gap_index + 1] if target_gap_index + 1 < len(segments) else ""
        gap_len = gaps[target_gap_index] if target_gap_index < len(gaps) else 0

        for h in hits:
            doc_idx = h.get("_doc_idx")
            if doc_idx is not None:
                doc = self.docs[doc_idx]
                norm_snip = doc["norm_text"]
                orig_compact = compact(doc.get("text") or "")
            else:
                norm_snip = to_simplified(compact(h["snippet"]))
                orig_compact = compact(h["snippet"])
            m = pat.search(norm_snip) if pat is not None else None
            if m is not None and f"g{target_gap_index}" in m.groupdict():
                h["exact_flank"] = True
                h["edit_dist"] = 0
                h["matched_fill"] = m.group(f"g{target_gap_index}")
                span_start, span_end = m.span(f"g{target_gap_index}")
                if len(orig_compact) == len(norm_snip) and span_end <= len(orig_compact):
                    h["matched_fill_original"] = orig_compact[span_start:span_end]
                else:
                    h["matched_fill_original"] = h["matched_fill"]
                h["all_fills"] = [m.group(f"g{i}") for i in range(len(gaps))]
                h["match_span"] = [m.start(), m.end()]
                if doc_idx is not None:
                    doc = self.docs[h.pop("_doc_idx")]
                    start = max(0, m.start() - 16)
                    h["snippet"] = doc["text"][start:start + 112]
            else:
                h["exact_flank"] = False
                dist = 0
                if left and left not in norm_snip:
                    dist += _levenshtein(left[-4:], norm_snip[: min(len(norm_snip), 8)])
                if right and right not in norm_snip:
                    dist += _levenshtein(right[:4], norm_snip[-min(len(norm_snip), 8) :])
                h["edit_dist"] = dist

        hits.sort(key=lambda x: (not x.get("exact_flank", False), x.get("edit_dist", 99), -x["score"]))
        for h in hits:
            h.pop("_doc_idx", None)

        # Traverse ALL exact-flank matches before deciding uniqueness (never stop at top-15!)
        exact_fills: list[str] = []
        exact_sources: list[str] = []
        orig_by_canon: dict[str, list[str]] = {}
        seen_exact: set[str] = set()
        for h in hits:
            if h.get("exact_flank") and h.get("matched_fill"):
                fill = to_simplified(compact(h["matched_fill"]))
                if fill:
                    exact_sources.append(h["doc_id"])
                    orig = compact(h.get("matched_fill_original") or "") or fill
                    orig_by_canon.setdefault(fill, []).append(orig)
                    if fill not in seen_exact:
                        seen_exact.add(fill)
                        exact_fills.append(fill)

        def _pick_orig(canon_fill: str) -> str:
            cands = orig_by_canon.get(canon_fill) or [canon_fill]
            if len(canon_fill) == 1:
                return prefer_traditional_glyph(cands) or canon_fill
            for item in cands:
                if to_simplified(item) != item:
                    return item
            return cands[0]

        orig_candidates = [_pick_orig(f) for f in exact_fills]
        top_hits = hits[:top_k]
        if len(exact_fills) == 1:
            return {
                "status": "unique",
                "unique_answer": exact_fills[0],
                "original_answer": orig_candidates[0],
                "candidates": exact_fills,
                "original_candidates": orig_candidates,
                "source_ids": list(dict.fromkeys(exact_sources))[:10],
                "hits": top_hits,
            }
        if len(exact_fills) > 1:
            return {
                "status": "ambiguous",
                "unique_answer": None,
                "original_answer": None,
                "candidates": exact_fills,
                "original_candidates": orig_candidates,
                "source_ids": list(dict.fromkeys(exact_sources))[:10],
                "hits": top_hits,
            }

        cand_fills = []
        cand_origs = []
        for h in top_hits:
            f = to_simplified(compact(h.get("matched_fill", "")))
            if f and f not in cand_fills:
                cand_fills.append(f)
                orig = compact(h.get("matched_fill_original") or "") or f
                cand_origs.append(prefer_traditional_glyph([orig]) if len(f) == 1 else orig)
        if cand_fills and top_hits[0]["score"] >= 3.0:
            return {
                "status": "approximate",
                "unique_answer": None,
                "original_answer": None,
                "candidates": cand_fills,
                "original_candidates": cand_origs,
                "source_ids": [h["doc_id"] for h in top_hits[:3]],
                "hits": top_hits,
            }
        return {
            "status": "no_match",
            "unique_answer": None,
            "original_answer": None,
            "candidates": cand_fills,
            "original_candidates": cand_origs,
            "source_ids": [],
            "hits": top_hits,
        }
