"""Immutable evaluation manifests and physical checks. Only audit exemplars persist in FP32."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .common import ROOT, SEED, VERSION, digest, dump, key, read
from .pool import Pool


def recipes(count=2000, split="val"):
    for suite in ("iid", "cross_font", "cross_operator", "siblings", "ambiguity"):
        n = {"siblings": 256, "ambiguity": 128}.get(suite, count)
        for i in range(n):
            a = {
                "scene_id": f"{suite}/{i}",
                "split": split,
                "kind": "ttf",
                "glyph_split": split if suite == "cross_font" else "train",
            }
            if suite == "cross_font" and i % 2:
                a["kind"] = "proxy"
            if suite == "cross_operator":
                a["operator"] = "holdout"
                a["mode"] = "spall"
            if suite == "ambiguity":
                a.update(
                    background=False,
                    mode="spall",
                    overrides={"edge": 0.0, "rough": 0.0},
                )
                for d in (0.0, 0.24, 1.55):
                    yield {**a, "overrides": {**a["overrides"], "depth": d}}
            else:
                yield a


def freeze(path, workers, size, count, split):
    target = path / "manifests" / f"{split}.jsonl"
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    real = read(path / "bank/real.json")
    real_ids = []
    for k in ("intact", "partial", "severe", "background"):
        candidates = [
            i for i, v in enumerate(real) if v["split"] == split and v["kind"] == k
        ]
        real_ids.extend(sorted(candidates, key=lambda i: key(SEED, split, i))[:75])
    dump(path / "seeds" / f"real_{split}.json", real_ids)
    requests = list(recipes(count, split))
    tmp = target.with_suffix(".building")
    checks = Counter()
    fp16_error = 0.0
    t = time.perf_counter()
    with (
        Pool(workers, size, bank=path / "bank", audit=True) as pool,
        tmp.open("w", encoding="utf8") as f,
    ):
        for i, (a, m, _) in enumerate(pool.stream(requests)):
            suite = m["scene_id"].split("/")[0]
            assert (
                a.dtype == np.float32 and np.isfinite(a).all() and (a[0] <= a[1]).all()
            )
            if m["theta_g"]["mode"] in ("clean", "ink_only"):
                assert np.array_equal(a[0], a[1])
            if suite == "ambiguity":
                if checks[suite] % 3 == 0:
                    original = a[1].copy()
                assert np.array_equal(a[1], original)
            if checks[suite] < 8:
                np.savez(
                    path / "golden_fixtures" / f"{split}_{suite}_{checks[suite]}.npz",
                    Hd=a[0],
                    H0=a[1],
                )
            fp16_error = max(
                fp16_error, float(np.max(np.abs(a[0] - a[0].astype("f2").astype("f4"))))
            )
            rec = {
                "request": requests[i],
                "meta": m,
                "sha256": hashlib.sha256(memoryview(a)).hexdigest(),
                "views": [0, 1] if suite == "siblings" else [0],
                "loss_mean": float((a[1] - a[0]).mean()),
            }
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
            checks[suite] += 1
            if i % 500 == 0:
                print(
                    split,
                    i,
                    len(requests),
                    round(time.perf_counter() - t, 2),
                    flush=True,
                )
    if sum(checks.values()) != len(requests) or fp16_error > 0.004:
        raise ValueError("geometry cache audit failed")
    tmp.replace(target)
    report = {
        "counts": checks,
        "real": len(real_ids),
        "seed": SEED,
        "size": size,
        "version": VERSION,
        "seconds": time.perf_counter() - t,
        "fp16_max": fp16_error,
        "manifest": digest(target),
        "bank": digest(path / "bank/manifest.json"),
        "geometry": digest(Path(__file__).with_name("geometry.py")),
    }
    dump(target.with_suffix(".json"), report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--count", type=int, default=2000)
    p.add_argument("--split", choices=["val", "test"], default="val")
    args = p.parse_args()
    freeze(ROOT, args.workers, args.size, args.count, args.split)
