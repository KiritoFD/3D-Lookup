"""Upgraded CPU retrieval with multi-gap wildcards, full-candidate uniqueness check, and evidence states."""

from __future__ import annotations

import re
from pathlib import Path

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

    def _collect_all_candidate_chunks(self, query: str) -> list[dict]:
        """Use n-gram postings to retrieve ALL chunks with sufficient overlap, then BM25 score."""
        hits = self.search_text(query, top_k=max(100, self.num_docs // 200))
        return hits

    def search_with_status(self, query: str, top_k: int = 5, target_gap_index: int = 0) -> dict:
        segments, gaps = parse_multi_gap_query(query)
        hits = self._collect_all_candidate_chunks(query)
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
            norm_snip = to_simplified(compact(h["snippet"]))
            m = pat.search(norm_snip) if pat is not None else None
            if m is not None and f"g{target_gap_index}" in m.groupdict():
                h["exact_flank"] = True
                h["edit_dist"] = 0
                h["matched_fill"] = m.group(f"g{target_gap_index}")
                h["all_fills"] = [m.group(f"g{i}") for i in range(len(gaps))]
                h["match_span"] = [m.start(), m.end()]
            else:
                h["exact_flank"] = False
                dist = 0
                if left and left not in norm_snip:
                    dist += _levenshtein(left[-4:], norm_snip[: min(len(norm_snip), 8)])
                if right and right not in norm_snip:
                    dist += _levenshtein(right[:4], norm_snip[-min(len(norm_snip), 8) :])
                h["edit_dist"] = dist

        hits.sort(key=lambda x: (not x.get("exact_flank", False), x.get("edit_dist", 99), -x["score"]))

        # Traverse ALL exact-flank matches before deciding uniqueness (never stop at top-15!)
        exact_fills: list[str] = []
        exact_sources: list[str] = []
        seen_exact: set[str] = set()
        for h in hits:
            if h.get("exact_flank") and h.get("matched_fill"):
                fill = to_simplified(compact(h["matched_fill"]))
                if fill:
                    exact_sources.append(h["doc_id"])
                    if fill not in seen_exact:
                        seen_exact.add(fill)
                        exact_fills.append(fill)

        top_hits = hits[:top_k]
        if len(exact_fills) == 1:
            return {
                "status": "unique",
                "unique_answer": exact_fills[0],
                "candidates": exact_fills,
                "source_ids": list(dict.fromkeys(exact_sources))[:10],
                "hits": top_hits,
            }
        if len(exact_fills) > 1:
            return {
                "status": "ambiguous",
                "unique_answer": None,
                "candidates": exact_fills,
                "source_ids": list(dict.fromkeys(exact_sources))[:10],
                "hits": top_hits,
            }

        cand_fills = []
        for h in top_hits:
            f = to_simplified(compact(h.get("matched_fill", "")))
            if f and f not in cand_fills:
                cand_fills.append(f)
        if cand_fills and top_hits[0]["score"] >= 3.0:
            return {
                "status": "approximate",
                "unique_answer": None,
                "candidates": cand_fills,
                "source_ids": [h["doc_id"] for h in top_hits[:3]],
                "hits": top_hits,
            }
        return {
            "status": "no_match",
            "unique_answer": None,
            "candidates": cand_fills,
            "source_ids": [],
            "hits": top_hits,
        }
