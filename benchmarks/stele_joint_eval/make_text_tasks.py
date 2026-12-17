"""Generate 360 Layer-1 text tasks (180 passages x {gap=1, gap=3}) across unique/ambiguous/out_of_corpus."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import random
import re
from pathlib import Path

from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


def _extract_cjk_span(text: str, min_len: int = 24) -> str:
    clean = compact(text)
    if len(clean) < min_len:
        return ""
    if not all("\u4e00" <= ch <= "\u9fff" for ch in clean[:min_len]):
        # Filter to CJK-only string
        clean = "".join(ch for ch in clean if "\u4e00" <= ch <= "\u9fff")
    return clean if len(clean) >= min_len else ""


def _make_pair(passage_id: str, item: dict, span: str, split: str, pos: int, is_synthetic_variant: bool = False) -> list[dict]:
    tasks = []
    for gap_len in (1, 3):
        left = span[max(0, pos - 10) : pos]
        ans = span[pos : pos + gap_len]
        right = span[pos + gap_len : pos + gap_len + 10]
        tasks.append({
            "qid": f"{passage_id}_g{gap_len}",
            "passage_id": passage_id,
            "split": split,
            "gap_len": gap_len,
            "query": f"{left}{'□' * gap_len}{right}",
            "answer": ans,
            "doc_id": item["doc_id"],
            "title": item["title"],
            "is_synthetic_variant": is_synthetic_variant,
        })
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-chunks", required=True)
    parser.add_argument("--holdout-docs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-per-split", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    in_rows = [json.loads(l) for l in Path(args.in_chunks).read_text(encoding="utf-8").splitlines() if l.strip()]
    hold_rows = [json.loads(l) for l in Path(args.holdout_docs).read_text(encoding="utf-8").splitlines() if l.strip()]

    # Index 5-char left + 5-char right flanks in in_rows to discover real ambiguous passages
    flank_map: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    flank_item: dict[tuple[str, str, int], tuple[dict, str, int]] = {}
    rng.shuffle(in_rows)
    for item in in_rows[:40000]:
        span = _extract_cjk_span(item["text"], min_len=28)
        if not span:
            continue
        pos = len(span) // 2
        for g in (1, 3):
            key = (to_simplified(span[pos - 5 : pos]), to_simplified(span[pos + g : pos + g + 5]), g)
            ans = to_simplified(span[pos : pos + g])
            flank_map[key].add(ans)
            flank_item.setdefault(key, (item, span, pos))

    # 1. unique_in_corpus (60 passages)
    unique_tasks = []
    used_docs = set()
    for item in in_rows:
        if len(unique_tasks) >= args.n_per_split * 2:
            break
        if item["doc_id"] in used_docs:
            continue
        span = _extract_cjk_span(item["text"], min_len=28)
        if not span:
            continue
        pos = len(span) // 2
        k1 = (to_simplified(span[pos - 5 : pos]), to_simplified(span[pos + 1 : pos + 6]), 1)
        k3 = (to_simplified(span[pos - 5 : pos]), to_simplified(span[pos + 3 : pos + 8]), 3)
        if len(flank_map.get(k1, set())) <= 1 and len(flank_map.get(k3, set())) <= 1:
            used_docs.add(item["doc_id"])
            pid = f"u_{len(unique_tasks) // 2:03d}"
            unique_tasks.extend(_make_pair(pid, item, span, "unique_in_corpus", pos, False))

    # 2. ambiguous (60 passages: real multi-variant first, then controlled synthetic variants marked explicitly)
    ambig_tasks = []
    ambig_variants_meta = []
    for key, fills in flank_map.items():
        if len(ambig_tasks) >= args.n_per_split * 2:
            break
        if len(fills) > 1 and key[2] == 1:
            item, span, pos = flank_item[key]
            if item["doc_id"] in used_docs:
                continue
            used_docs.add(item["doc_id"])
            pid = f"a_{len(ambig_tasks) // 2:03d}"
            ambig_tasks.extend(_make_pair(pid, item, span, "ambiguous", pos, False))

    # Fill remainder with controlled ambiguous variants (strictly marked is_synthetic_variant=True)
    alt_chars = "明朋光景德仁義禮智信忠孝文武元亨利貞"
    for item in in_rows:
        if len(ambig_tasks) >= args.n_per_split * 2:
            break
        if item["doc_id"] in used_docs:
            continue
        span = _extract_cjk_span(item["text"], min_len=28)
        if not span:
            continue
        pos = len(span) // 2
        used_docs.add(item["doc_id"])
        pid = f"a_{len(ambig_tasks) // 2:03d}"
        # Create a controlled variant chunk that shares the exact same 10-char flanks with a 1-char/3-char swap
        orig_c = span[pos]
        alt_c = next((c for c in alt_chars if c != orig_c), "之")
        variant_text = span[:pos] + alt_c + span[pos + 1 :]
        ambig_variants_meta.append({
            "chunk_id": f"synvar_{pid}",
            "doc_id": f"synvar_{item['doc_id']}",
            "title": f"{item['title']}(异本对照)",
            "juan": item.get("juan", ""),
            "edition": "controlled_variant",
            "url": "",
            "text": variant_text,
            "norm_text": to_simplified(variant_text),
        })
        ambig_tasks.extend(_make_pair(pid, item, span, "ambiguous", pos, True))

    # 3. out_of_corpus (60 passages)
    out_tasks = []
    rng.shuffle(hold_rows)
    for item in hold_rows:
        if len(out_tasks) >= args.n_per_split * 2:
            break
        span = _extract_cjk_span(item["text"], min_len=28)
        if not span:
            continue
        pos = len(span) // 2
        pid = f"o_{len(out_tasks) // 2:03d}"
        out_tasks.extend(_make_pair(pid, item, span, "out_of_corpus", pos, False))

    all_tasks = unique_tasks + ambig_tasks + out_tasks
    # Mark 120 hard tasks for T3 (20 per split x gap_len)
    counts = defaultdict(int)
    for t in all_tasks:
        key = (t["split"], t["gap_len"])
        if counts[key] < 20:
            t["is_hard_t3"] = True
            counts[key] += 1
        else:
            t["is_hard_t3"] = False

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in all_tasks) + "\n", encoding="utf-8")
    if ambig_variants_meta:
        var_path = out_path.with_name("controlled_variants.jsonl")
        var_path.write_text(
            "\n".join(json.dumps(v, ensure_ascii=False) for v in ambig_variants_meta) + "\n",
            encoding="utf-8",
        )
    print(f"Generated {len(all_tasks)} Layer-1 tasks ({len(ambig_variants_meta)} controlled variants) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
