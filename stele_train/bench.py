import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from .common import ROOT, digest, dump
from .pool import Pool
from .system import topology


def geometry(args):
    records = []
    reference = None
    info = {
        "size": args.size,
        "bank": digest(args.bank / "manifest.json"),
        "runs": records,
        "unit": "ms",
        "notes": "CPU consumer only; queue_wait is demand without GPU compute",
    }
    for policy in args.policy.split(","):
        for workers in map(int, args.workers.split(",")):
            if policy == "single" and workers > max(map(len, topology()[0].values())):
                records.append(
                    {
                        "policy": policy,
                        "workers": workers,
                        "skip": "more workers than physical cores on one node",
                    }
                )
                dump(args.out.with_suffix(".progress.json"), info)
                continue
            start = time.perf_counter()
            with Pool(workers, args.size, bank=args.bank, policy=policy) as pool:
                ready = time.perf_counter()
                times = []
                h = hashlib.sha256()
                count = 0
                recipe = (
                    {"scene_id": i}
                    for i in range(args.scenes if not args.minutes else 10**8)
                )
                last = ready
                for block, meta, timing in pool.stream(recipe):
                    if meta["scene_id"] != count or not np.isfinite(block).all():
                        raise ValueError("scene order or finite check")
                    if not args.minutes:
                        h.update(memoryview(block))
                    times.append(list(timing.values()))
                    count += 1
                    now = time.perf_counter()
                    if now - last > 30:
                        print(
                            policy,
                            workers,
                            count,
                            round(count / (now - ready), 2),
                            "scenes/s",
                            flush=True,
                        )
                        last = now
                    if args.minutes and now - ready >= 60 * args.minutes:
                        break
                elapsed = time.perf_counter() - ready
                arr = np.array(times)
                if reference is None:
                    reference = h.hexdigest()
                if not args.minutes and reference != h.hexdigest():
                    raise RuntimeError(f"worker count {workers} changed geometry")
                row = {
                    "policy": policy,
                    "workers": workers,
                    "cpus": pool.cpus,
                    "scenes": count,
                    "seconds": elapsed,
                    "init_s": ready - start,
                    "scenes_s": count / elapsed,
                    "hash": None if args.minutes else h.hexdigest(),
                    "timings": {
                        k: {"p50": a, "p95": b}
                        for k, (a, b) in zip(
                            timing, np.percentile(arr, [50, 95], axis=0).T
                        )
                    },
                    "max_quantization": arr[:, -1].max(),
                    "pool_bytes": pool.nbytes,
                    "memory": pool.poll_log,
                }
                records.append(row)
                print(
                    policy,
                    workers,
                    count,
                    round(row["scenes_s"], 2),
                    row["timings"],
                    row["hash"],
                    flush=True,
                )
                dump(args.out.with_suffix(".progress.json"), info)
    dump(args.out, info)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode", choices=["geometry", "renderer", "pipeline"], default="geometry"
    )
    p.add_argument("--workers", default="1,8,16,32,48")
    p.add_argument("--policy", default="single,dual")
    p.add_argument("--scenes", type=int, default=500)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--minutes", type=float, default=0)
    p.add_argument("--batch", default="4,8,16,32")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", type=Path, default=ROOT / "bank")
    p.add_argument("--gpu-uuid")
    args = p.parse_args()
    if args.mode == "geometry":
        geometry(args)
    else:
        from .run import gpu_benchmark

        gpu_benchmark(args)


if __name__ == "__main__":
    main()
