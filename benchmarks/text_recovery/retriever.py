"""CPU-only 2/3/4-gram inverted index + BM25 + wildcard context-flank reranker."""

from collections import Counter, defaultdict
import json
import math
import re
from pathlib import Path

from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


WILDCARD_RE = re.compile(r"[□?]+")


def _extract_grams(norm_text: str) -> Counter:
    return Counter(
        norm_text[i : i + n]
        for n in (2, 3, 4)
        for i in range(len(norm_text) - n + 1)
    )


def parse_wildcard_query(query: str) -> tuple[str, str, int] | None:
    """Parse 'left□□□right' into (norm_left, norm_right, gap_len), or None if no wildcard."""
    m = WILDCARD_RE.search(query)
    if not m:
        return None
    left = to_simplified(compact(query[: m.start()]))
    right = to_simplified(compact(query[m.end() :]))
    gap_len = m.end() - m.start()
    return left, right, gap_len


class BM25GramRetriever:
    """In-memory CPU inverted n-gram BM25 retriever with wildcard flank reranking."""

    def __init__(self, chunks_path: Path, k1: float = 1.5, b: float = 0.75, max_chunks: int = 0):
        self.k1 = k1
        self.b = b
        self.docs: list[dict] = []
        self.doc_lens: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        with chunks_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                if max_chunks > 0 and len(self.docs) >= max_chunks:
                    break
                row = json.loads(line)
                raw_text = row.get("text") or ""
                # Re-canonicalize from source text when present so legacy chunk files
                # gain full Traditional/Simplified/stele-variant coverage on load.
                norm_text = to_simplified(compact(raw_text)) if raw_text else to_simplified(row.get("norm_text") or "")
                row["norm_text"] = norm_text
                g_counts = _extract_grams(norm_text)
                doc_id = len(self.docs)
                self.docs.append(row)
                self.doc_lens.append(max(1, len(norm_text)))
                for gram, tf in g_counts.items():
                    self.postings[gram].append((doc_id, tf))

        self.num_docs = len(self.docs)
        self.avg_dl = sum(self.doc_lens) / max(1, self.num_docs)

    def _idf(self, df: int) -> float:
        return math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)

    def _bm25_candidates(self, query_texts: list[str], top_cands: int = 60) -> list[tuple[int, float]]:
        q_grams: Counter = Counter()
        for qt in query_texts:
            if qt:
                q_grams.update(_extract_grams(qt))
        if not q_grams:
            return []

        scores: dict[int, float] = defaultdict(float)
        for gram, qtf in q_grams.items():
            plist = self.postings.get(gram)
            if not plist:
                continue
            # Skip ultra-common 2-grams (>25% of corpus) for speed
            if len(plist) > max(200, int(0.25 * self.num_docs)) and len(gram) == 2:
                continue
            idf = self._idf(len(plist))
            weight = idf * (len(gram) ** 1.5) * min(qtf, 3)
            for doc_idx, tf in plist:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avg_dl)
                scores[doc_idx] += weight * (tf * (self.k1 + 1.0)) / denom

        return sorted(scores.items(), key=lambda x: -x[1])[:top_cands]

    def _flank_rerank(
        self, doc: dict, base_score: float, left: str, right: str, gap_len: int
    ) -> tuple[float, str, int]:
        """Score exact flank + wildcard match on normalized text, returning (score, original_fill, pos)."""
        norm = doc["norm_text"]
        orig_compact = compact(doc["text"])
        if len(orig_compact) != len(norm):
            orig_compact = doc["text"]

        # Try progressively shorter flanks from longest (up to 8) down to 2
        best_bonus = 0.0
        best_fill = ""
        best_pos = 0
        for flank_len in (8, 5, 3, 2):
            l_sub = left[-flank_len:] if left else ""
            r_sub = right[:flank_len] if right else ""
            if not l_sub and not r_sub:
                continue
            if l_sub and r_sub:
                pat = re.escape(l_sub) + f"(.{{{gap_len}}})" + re.escape(r_sub)
                m = re.search(pat, norm)
                if m:
                    bonus = 50.0 * (len(l_sub) + len(r_sub))
                    start, end = m.span(1)
                    fill = orig_compact[start:end] if end <= len(orig_compact) else m.group(1)
                    return base_score + bonus, fill, m.start()
            elif l_sub:
                pat = re.escape(l_sub) + f"(.{{{gap_len}}})"
                m = re.search(pat, norm)
                if m:
                    bonus = 20.0 * len(l_sub)
                    start, end = m.span(1)
                    fill = orig_compact[start:end] if end <= len(orig_compact) else m.group(1)
                    if bonus > best_bonus:
                        best_bonus, best_fill, best_pos = bonus, fill, m.start()
            elif r_sub:
                pat = f"(.{{{gap_len}}})" + re.escape(r_sub)
                m = re.search(pat, norm)
                if m:
                    bonus = 20.0 * len(r_sub)
                    start, end = m.span(1)
                    fill = orig_compact[start:end] if end <= len(orig_compact) else m.group(1)
                    if bonus > best_bonus:
                        best_bonus, best_fill, best_pos = bonus, fill, m.start()

        return base_score + best_bonus, best_fill, best_pos

    def search_text(self, query: str, top_k: int = 5) -> list[dict]:
        if not query or top_k <= 0 or self.num_docs == 0:
            return []
        parsed = parse_wildcard_query(query)
        if parsed is not None:
            left, right, gap_len = parsed
            cands = self._bm25_candidates([left, right], top_cands=max(60, top_k * 12))
            ranked = []
            for doc_idx, bscore in cands:
                doc = self.docs[doc_idx]
                total_score, fill, pos = self._flank_rerank(doc, bscore, left, right, gap_len)
                ranked.append((total_score, doc_idx, fill, pos))
            ranked.sort(key=lambda x: (-x[0], x[1]))
            out = []
            for total_score, doc_idx, fill, pos in ranked[:top_k]:
                doc = self.docs[doc_idx]
                snip_start = max(0, pos - 16)
                out.append({
                    "chunk_id": doc["chunk_id"],
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "juan": doc["juan"],
                    "edition": doc["edition"],
                    "score": round(total_score, 3),
                    "matched_fill": fill,
                    "snippet": doc["text"][snip_start : pos + 96],
                })
            return out

        norm_q = to_simplified(compact(query))
        cands = self._bm25_candidates([norm_q], top_cands=max(30, top_k * 6))
        out = []
        for doc_idx, bscore in cands[:top_k]:
            doc = self.docs[doc_idx]
            out.append({
                "chunk_id": doc["chunk_id"],
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "juan": doc["juan"],
                "edition": doc["edition"],
                "score": round(bscore, 3),
                "matched_fill": "",
                "snippet": doc["text"][:112],
            })
        return out
