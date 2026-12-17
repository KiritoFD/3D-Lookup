"""Upgraded CPU retrieval with unique / ambiguous / no_match state classification."""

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


class JointRetriever(BM25GramRetriever):
    """CPU 2/3/4-gram + BM25 + flank + gap-length + edit-distance reranking retriever."""

    def search_with_status(self, query: str, top_k: int = 5) -> dict:
        parsed = parse_wildcard_query(query)
        left, right, gap_len = parsed if parsed is not None else ("", "", 0)
        hits = self.search_text(query, top_k=max(top_k, 15))
        if not hits:
            return {"status": "no_match", "unique_answer": None, "candidates": [], "hits": []}

        # Re-rank with flanking edit distance when wildcard flanks exist
        if gap_len > 0 and (left or right):
            for h in hits:
                norm_snip = to_simplified(compact(h["snippet"]))
                pat = re.escape(left) + r"([\u4e00-\u9fff]{" + str(gap_len) + r"})" + re.escape(right)
                exact_m = re.search(pat, norm_snip)
                if exact_m:
                    h["exact_flank"] = True
                    h["edit_dist"] = 0
                    h["matched_fill"] = exact_m.group(1)
                else:
                    h["exact_flank"] = False
                    # Approximate flank distance
                    dist = 0
                    if left and left not in norm_snip:
                        dist += _levenshtein(left[-4:], norm_snip[: min(len(norm_snip), 8)])
                    if right and right not in norm_snip:
                        dist += _levenshtein(right[:4], norm_snip[-min(len(norm_snip), 8) :])
                    h["edit_dist"] = dist
            hits.sort(key=lambda x: (not x.get("exact_flank", False), x.get("edit_dist", 99), -x["score"]))

        # Inspect ALL exact-flank matches across top candidates (do not stop at top-1!)
        exact_fills: list[str] = []
        seen_exact: set[str] = set()
        for h in hits:
            if h.get("exact_flank") and h.get("matched_fill"):
                fill = to_simplified(compact(h["matched_fill"]))
                if fill and fill not in seen_exact:
                    seen_exact.add(fill)
                    exact_fills.append(fill)

        top_hits = hits[:top_k]
        if len(exact_fills) == 1:
            return {
                "status": "unique",
                "unique_answer": exact_fills[0],
                "candidates": exact_fills,
                "hits": top_hits,
            }
        if len(exact_fills) > 1:
            return {
                "status": "ambiguous",
                "unique_answer": None,
                "candidates": exact_fills,
                "hits": top_hits,
            }

        # Fallback: check if any non-exact candidates exist with decent score
        cand_fills = []
        for h in top_hits:
            f = to_simplified(compact(h.get("matched_fill", "")))
            if f and f not in cand_fills:
                cand_fills.append(f)
        if cand_fills and top_hits[0]["score"] >= 3.0:
            return {
                "status": "ambiguous",
                "unique_answer": None,
                "candidates": cand_fills,
                "hits": top_hits,
            }
        return {
            "status": "no_match",
            "unique_answer": None,
            "candidates": cand_fills,
            "hits": top_hits,
        }
