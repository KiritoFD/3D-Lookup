"""Explicit one-arm launcher. No auto-selection, scheduling or polling of GPUs."""

import argparse
import hashlib
import os
import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

from .common import ROOT, digest, dump, parent, read


def pipeline_complete(root):
    root = Path(root)
    status = read(root / "status.json")
    if "complete" not in (status.get("gpu2"), status.get("gpu0")) or not all(
        status.get(k) == 490 for k in ("dgl", "text", "verified", "rendered")
    ):
        return False
    ids = {i["page_id"] for i in read(root / "inputs.json")}
    index = read(root / "image_inputs/index.json")
    return (
        len(ids) == 490
        and len(index["pages"]) == 490
        and {x["page_id"] for x in index["pages"]} == ids
        and all(
            {p.parent.name for p in (root / "pages").glob("*/" + m)} == ids
            for m in ("stage12_done.json", "stage3_done.json", "stage4_done.json")
        )
    )


def training_device_ready(root, uuid, assigned):
    if assigned and assigned != uuid:
        return False
    s = read(Path(root) / "status.json")
    if s.get("mode") == "serial_gpu0":
        return bool(
            assigned
            and assigned == uuid
            and s.get("gpu2") == "reserved_v61"
            and s.get("dgl") == 490
        )
    return pipeline_complete(root)


def code_hash():
    return hashlib.sha256(
        "".join(digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))).encode()
    ).hexdigest()


@contextmanager
def accelerator(config, uuid):
    if not uuid or not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid):
        raise RuntimeError("No GPU selected. Explicit --gpu-uuid is required.")
    if not training_device_ready(
        config["hardware"]["pipeline"], uuid, config["hardware"].get("gpu_uuid")
    ):
        raise RuntimeError("Training GPU not released by real490")
    import fcntl

    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "single_gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cmd = [
            "nvidia-smi",
            "-i",
            uuid,
            "--query-gpu=uuid,name,memory.free",
            "--format=csv,noheader,nounits",
        ]
        info = subprocess.check_output(cmd, text=True, timeout=15).strip()
        actual, name, free = map(str.strip, info.split(","))
        if (
            actual != uuid
            or "4090" not in name
            or int(free) < config["hardware"]["gpu_memory_target_gib"] * 1024
        ):
            raise RuntimeError("requested device unavailable or insufficient memory")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError("expected exactly one GPU")
        dump(
            ROOT / "preflight/gpu.json",
            {
                "gpu": info,
                "topology": subprocess.check_output(
                    ["nvidia-smi", "topo", "-m"], timeout=15, text=True
                ),
                "timestamp": time.time(),
            },
        )
        yield torch.device("cuda:0")


def gpu_benchmark(args):
    cfg = yaml.safe_load(Path("configs/v61_single4090.yaml").read_text())
    with accelerator(cfg, args.gpu_uuid) as device:
        import torch

        from .audit import audit
        from .inverse import Inverse
        from .losses import pair, real
        from .pool import Pool, Staging
        from .rubbing_torch import Renderer
        from .train_pair import recipes, synthetic

        audit(device.type, ROOT / "p0/gpu_audit")
        setup = cfg["hardware"]
        pipeline = args.mode == "pipeline"
        batches = (
            [cfg["training"]["microbatch"]]
            if pipeline
            else list(map(int, args.batch.split(",")))
        )
        results = []
        for b in batches:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            elapsed = []
            try:
                model = Inverse().to(device)
                renderer = Renderer().to(device).eval().requires_grad_(False)
                staging = Staging((b, 1, parent(args.size), parent(args.size)))
                with Pool(
                    setup["producer_workers"] if pipeline else 2,
                    args.size,
                    slots=max(b * 3, 32),
                ) as pool:
                    source = pool.stream(recipes(0, 10**9))
                    duration = 60 * (args.minutes or 10) if pipeline else 0
                    t0 = time.monotonic()
                    while len(elapsed) < 6 or time.monotonic() - t0 < duration:
                        model.zero_grad(set_to_none=True)
                        t = time.monotonic()
                        arrays, metas, _ = zip(*(next(source) for _ in range(b)))
                        v = time.monotonic()
                        h = staging.put(np.stack(arrays))
                        torch.cuda.synchronize()
                        w = time.monotonic()
                        data = synthetic(h, metas, renderer, device, 0.0)
                        torch.cuda.synchronize()
                        x = time.monotonic()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred = model(data["image"])
                        loss, _ = pair(
                            pred, data["target"], data["valid"], data["spacing"]
                        )
                        loss.backward()
                        torch.cuda.synchronize()
                        y = time.monotonic()
                        pred = model(data["image"])
                        obs, _ = real(pred, data["image"], data["valid"], renderer)
                        obs.backward()
                        torch.cuda.synchronize()
                        z = time.monotonic()
                        if not torch.isfinite(loss + obs):
                            raise FloatingPointError("non-finite benchmark")
                        elapsed.append([v - t, w - v, x - w, y - x, z - y, z - t])
                        if (
                            torch.cuda.memory_reserved()
                            > setup["gpu_memory_target_gib"] * 2**30
                        ):
                            raise MemoryError("reserved memory gate")
                    dist = np.array(elapsed[1:])
                    metrics = {
                        k: {"p50": a, "p95": c}
                        for k, (a, c) in zip(
                            (
                                "queue_wait",
                                "H2D",
                                "R_fwd",
                                "E_fwd_bwd",
                                "E_real_R_bwd",
                                "step",
                            ),
                            np.percentile(dist, [50, 95], axis=0).T,
                        )
                    }
                    results.append(
                        {
                            "batch": b,
                            "metrics_s": metrics,
                            "steps": len(dist),
                            "memory": pool.poll_log,
                            "starvation": dist[:, 0].sum() / dist[:, -1].sum(),
                            "wall": time.monotonic() - start,
                        }
                    )
                del model, staging, renderer, data, pred, obs, loss, h
            except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
                results.append({"batch": b, "error": str(exc)})
            results[-1].update(
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
            dump(args.out, results)
            if "error" in results[-1]:
                break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/v61_single4090.yaml"))
    p.add_argument("--gpu-uuid")
    p.add_argument("--arm", required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--minutes", type=float)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--intervention", action="store_true")
    p.add_argument("--evaluate", choices=["val", "test"])
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    spec = cfg["arms"][args.arm]
    if args.arm == "A0":
        if not args.evaluate:
            raise ValueError("A0 is a fixed evaluation baseline")
        from .validation import evaluate

        evaluate(cfg, args.arm, args.evaluate, args.limit, "cpu")
        return
    with accelerator(cfg, args.gpu_uuid) as device:
        if args.evaluate:
            from .validation import evaluate

            evaluate(cfg, args.arm, args.evaluate, args.limit, device)
            return
        if not args.steps or args.steps < 1 or not args.minutes or args.minutes <= 0:
            raise ValueError("specify --steps and --minutes from measured throughput")
        from .train_joint import train

        duration = min(args.minutes * 60, cfg["stage_hours"][spec["stage"]] * 3600)
        train(
            cfg,
            args.arm,
            args.steps,
            time.monotonic() + duration,
            device,
            code_hash(),
            args.resume,
            args.intervention,
        )


if __name__ == "__main__":
    main()
