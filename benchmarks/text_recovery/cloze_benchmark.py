"""Build 1-char and 3-char cloze benchmark questions (in-corpus and out-of-corpus)."""

import argparse
import json
from pathlib import Path

import numpy as np

from stele3d.retrieval import compact


def _sample_from_texts(
    items: list[dict],
    split_name: str,
    gap_len: int,
    target_count: int,
    seed: int,
    ctx_chars: int = 16,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    questions = []
    seen_queries = set()
    if not items:
        return questions

    order = rng.permutation(len(items))
    attempts = 0
    max_attempts = max(target_count * 12, len(items) * 4)
    while len(questions) < target_count and attempts < max_attempts:
        item = items[int(order[attempts % len(order)])]
        attempts += 1
        text = compact(item["text"])
        if len(text) < ctx_chars * 2 + gap_len + 4:
            continue
        pos = int(rng.integers(ctx_chars, len(text) - ctx_chars - gap_len))
        left = text[pos - ctx_chars : pos]
        answer = text[pos : pos + gap_len]
        right = text[pos + gap_len : pos + gap_len + ctx_chars]
        query = f"{left}{'□' * gap_len}{right}"
        if query in seen_queries:
            continue
        seen_queries.add(query)
        questions.append({
            "qid": f"{split_name}_g{gap_len}_{len(questions):04d}",
            "split": split_name,
            "gap_len": gap_len,
            "query": query,
            "answer": answer,
            "doc_id": item["doc_id"],
            "title": item["title"],
        })
    return questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-chunks", required=True)
    parser.add_argument("--holdout-docs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-per-gap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_rows = [json.loads(l) for l in Path(args.in_chunks).read_text(encoding="utf-8").splitlines() if l.strip()]
    hold_rows = [json.loads(l) for l in Path(args.holdout_docs).read_text(encoding="utf-8").splitlines() if l.strip()]

    half = args.n_per_gap // 2
    questions = []
    questions.extend(_sample_from_texts(in_rows, "in_corpus", 1, half, args.seed))
    questions.extend(_sample_from_texts(hold_rows, "out_of_corpus", 1, args.n_per_gap - half, args.seed + 1))
    questions.extend(_sample_from_texts(in_rows, "in_corpus", 3, half, args.seed + 2))
    questions.extend(_sample_from_texts(hold_rows, "out_of_corpus", 3, args.n_per_gap - half, args.seed + 3))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"Generated {len(questions)} cloze questions -> {out}", flush=True)


if __name__ == "__main__":
    main()
