"""Freeze complete-work/duplicate splits, then cache exactly aligned raw evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from contracts import dump, sha256
from geometry import cache_one


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def grouped_split(master, versions, eval_ids, seed):
    parent = {r["img_id"]: r["img_id"] for r in master}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    keys = {}
    strict_ids = set()
    for row in master:
        identity = row["img_id"]
        if row["source_work"]:
            strict_ids.add(identity)
        tokens = [("source_group", row["source_group_id"])] if row["source_group_id"] else []
        if row["source_work"]:
            tokens.append(("source_work_exact", row["source_work"]))
        # A known source work is already the stronger grouping key. Work hashes
        # are only useful for rows whose work provenance is absent.
        if not row["source_work"] and row["work_hash"] and not row["work_hash"].startswith("flux:"):
            tokens.append(("work_hash", row["work_hash"]))
        tokens.extend((name, row[name]) for name in ("source_pixel_sha256", "pixel_sha256") if row[name])
        for key in tokens:
            if key in keys:
                join(identity, keys[key])
            else:
                keys[key] = identity
    # `near_duplicate_of` is a nearest-neighbour proposal, not a verified
    # duplicate cluster; keeping it out of the union-find avoids giant chains.
    known_roots = {root(key) for key in strict_ids}
    excluded = {root(key) for key in eval_ids if key in parent}
    groups = defaultdict(list)
    for row in master:
        groups[root(row["img_id"])].append(row)
    strict = sorted(set(groups) & known_roots - excluded)
    slots = sorted({r["slot_name"] for r in master if r["script"] != "草"})
    total = Counter(r["slot_name"] for k in strict for r in groups[k])
    best = None
    # Choose a split using metadata counts only, before reading candidates/scores.
    for attempt in range(400):
        rng = np.random.default_rng(seed + attempt)
        shuffled = rng.permutation(strict)
        n = max(1, round(len(strict) * 0.15))
        dev, test = set(shuffled[:n]), set(shuffled[n:2 * n])
        counts = [Counter(r["slot_name"] for k in selected for r in groups[k]) for selected in (dev, test)]
        score = sum(abs(c[s] / max(total[s], 1) - 0.15) for c in counts for s in slots)
        score += sum(20 for c in counts for s in slots if c[s] < min(30, total[s] * 0.05))
        if best is None or score < best[0]:
            best = score, dev, test
    _, dev, test = best
    result = {}
    for identity in parent:
        group = root(identity)
        split = "dev" if group in dev else "test" if group in test else "train"
        if group in excluded:
            split = "excluded_eval200"
        if identity not in strict_ids and group not in known_roots:
            split = "train_weak_source"
        result[identity] = {"group_id": group, "split": split,
                            "strict_source": group in known_roots and identity in strict_ids}
    return result


def stratified(rows, count, seed):
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["slot_name"]].append(row)
    for values in buckets.values():
        rng.shuffle(values)
    chosen = []
    while len(chosen) < count and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(chosen) < count:
                chosen.append(buckets[key].pop())
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--train", type=int, default=6000)
    parser.add_argument("--dev", type=int, default=384)
    parser.add_argument("--test", type=int, default=512)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    master_path = args.data_root / "data_audit/manifests/master.csv"
    master = csv_rows(master_path)
    versions = csv_rows(args.data_root / "data_audit/manifests_v2/master_v2.csv")
    clean = {r["img_id"]: r for r in csv_rows(args.data_root / "assets/clean7/train.csv")}
    raw = {r["img_id"]: r for r in csv_rows(args.data_root / "runs/pred_bias_1212/raw_binary_v2/train_corrected.csv")}
    eval_ids = {r["img_id"] for r in csv_rows(args.data_root / "assets/remote96_eval_20261121/eval/eval_test200.csv")}
    eval_ids.update(r["img_id"] for r in master if r["eval200_id_overlap"] == "1")
    split_path = args.out / "split_manifest.json"
    if split_path.exists():
        splits = json.loads(split_path.read_text())
    else:
        splits = grouped_split(master, versions, eval_ids, 90)
        dump(split_path, splits)
    by_id = {r["img_id"]: r for r in master}
    version_by_id = {r["img_id"]: r for r in versions}
    eligible = []
    for identity, item in by_id.items():
        if item["script"] == "草" or identity not in clean or splits[identity]["split"].startswith("excluded"):
            continue
        if not splits[identity]["strict_source"]:
            continue
        version = version_by_id[identity]
        if raw[identity]["character"] != clean[identity]["character"]:
            continue
        # Versions are candidate evidence; none is a real full-image target.
        high_base = version["v2_quality_tier"] in ("Gold", "Silver")
        eligible.append(dict(item, **splits[identity], binary_path=raw[identity]["image_path"],
                             target_path=clean[identity]["image_path"],
                             reference_path=version["image_path"], synthetic_base=high_base,
                             literal=raw[identity]["character"]))
    cached_path = args.out / "aligned_manifest.json"
    if cached_path.exists():
        cached = json.loads(cached_path.read_text())
    else:
        selected = []
        for index, (split, count) in enumerate((("train", args.train), ("dev", args.dev), ("test", args.test))):
            selected.extend(stratified([r for r in eligible if r["split"] == split], count, 190 + index))
        cache_root = args.out / "cache"
        cache_root.mkdir(exist_ok=True)
        tasks = [(r, str(args.data_root), str(cache_root)) for r in selected]
        with mp.Pool(args.workers) as pool:
            cached = list(pool.imap(cache_one, tasks, chunksize=8))
        dump(cached_path, cached)
    good = [r for r in cached if r["alignment_status"] == "exact_shared_crop"]
    # Unknown-source images can never silently enter an independent-work test.
    group_sets = {s: {r["group_id"] for r in good if r["split"] == s} for s in ("train", "dev", "test")}
    assert not group_sets["train"] & group_sets["test"]
    assert not group_sets["train"] & group_sets["dev"]
    assert not group_sets["dev"] & group_sets["test"]
    work_splits = defaultdict(set)
    for row in good:
        if row["source_work"]:
            work_splits[row["source_work"]].add(row["split"])
    summary = {"master_rows": len(master), "master_sha256": sha256(master_path),
               "split_sha256": sha256(split_path), "cached_manifest_sha256": sha256(cached_path),
               "eligible": len(eligible), "alignment": dict(Counter(r["alignment_status"] for r in cached)),
               "counts": {s: dict(Counter(r["slot_name"] for r in good if r["split"] == s)) for s in group_sets},
               "groups": {s: len(v) for s, v in group_sets.items()},
               "source_work_overlap": sum(len(splits) > 1 for splits in work_splits.values()),
               "source_work_count": len(work_splits),
               "eval200_excluded_ids": len(eval_ids), "strict_source_only": True,
               "split_contract": "source_work_exact + source_group_id + weak work_hash + exact pixel hashes; near_duplicate_of diagnostic-only"}
    summary["manifest_identity"] = hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()
    dump(args.out / "data_contract.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
