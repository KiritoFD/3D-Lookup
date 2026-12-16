"""Run the traditional/BAGEL-fixed/BAGEL-caption background-repair matrix."""

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from background_repair import load_background_manifest, run_background_repair
from utils import UniHIRInferencer, invert_image, load_model


def _task_quality(output, ground_truth, tasks):
    if ground_truth is None:
        return {"masked_psnr": None, "masked_ssim": None}
    prediction = np.asarray(output.convert("RGB"))
    target = np.asarray(ground_truth.convert("RGB"))
    union = np.zeros(prediction.shape[:2], dtype=bool)
    for task in tasks:
        x, y, _, _ = task.crop_xyxy
        mask = np.asarray(task.mask) > 0
        h = min(mask.shape[0], union.shape[0] - y)
        w = min(mask.shape[1], union.shape[1] - x)
        union[y:y + h, x:x + w] |= mask[:h, :w]
    if not union.any():
        return {"masked_psnr": None, "masked_ssim": None}
    delta = prediction.astype(np.float32) - target.astype(np.float32)
    mse = float(np.square(delta[union]).mean())
    psnr = float("inf") if mse == 0 else float(10 * np.log10((255.0 ** 2) / mse))
    _, ssim_map = structural_similarity(
        target, prediction, channel_axis=2, data_range=255, full=True
    )
    if ssim_map.ndim == 3:
        ssim_map = ssim_map.mean(axis=2)
    return {"masked_psnr": psnr, "masked_ssim": float(ssim_map[union].mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", nargs="+", choices=["traditional", "bagel_fixed", "bagel_caption"], default=["traditional", "bagel_fixed", "bagel_caption"])
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if any(method.startswith("bagel_") for method in args.methods) and args.num_timesteps != 50:
        raise ValueError("background BAGEL comparison is locked to 50 timesteps")

    source_path = Path(args.image)
    source = Image.open(source_path).convert("RGB")
    source_internal = invert_image(source)
    manifest_path = Path(args.manifest)
    tasks, protection = load_background_manifest(manifest_path, source.size)
    if not 1 <= len(tasks) <= 20:
        raise ValueError(f"paired background experiment requires 1..20 tasks, got {len(tasks)}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ground_truth = None
    if manifest.get("ground_truth"):
        ground_truth = Image.open(manifest_path.parent / manifest["ground_truth"]).convert("RGB")
        if ground_truth.size != source.size:
            raise ValueError("ground_truth dimensions do not match source image")
    if ground_truth is None:
        raise ValueError("paired background quality benchmark requires a ground_truth image")
    for task in tasks:
        x1, y1, x2, y2 = task.crop_xyxy
        if x1 < 0 or y1 < 0 or x2 > source.width or y2 > source.height:
            raise ValueError(f"task {task.task_id} requires explicit source-edge padding")

    inferencer = None
    if any(method.startswith("bagel_") for method in args.methods):
        model, tokenizer, vae, vae_transform, gen_transform, vit_transform, token_ids = load_model(
            args.model, residency="expert"
        )
        inferencer = UniHIRInferencer(
            model, vae, tokenizer, vae_transform, gen_transform, vit_transform, token_ids
        )

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in args.methods:
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        composite_internal, report = run_background_repair(
            inferencer,
            source_internal,
            tasks,
            protection,
            method=method,
            output_dir=output_root / method,
            num_timesteps=args.num_timesteps,
            seed=args.seed,
        )
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        composite = invert_image(composite_internal)
        composite.save(output_root / f"{method}.png")
        protected_changes = int((
            np.any(np.asarray(composite_internal) != np.asarray(source_internal), axis=2)
            & (np.asarray(protection) > 0)
        ).sum())
        quality = _task_quality(composite, ground_truth, tasks)
        row = {
            "method": method,
            "seconds": round(time.perf_counter() - started, 3),
            "tasks": len(tasks),
            "num_timesteps": args.num_timesteps if method.startswith("bagel_") else 0,
            "protected_changed_pixels": protected_changes,
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1 << 30), 3) if torch.cuda.is_available() else 0,
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1 << 30), 3) if torch.cuda.is_available() else 0,
            **quality,
        }
        rows.append(row)
        with (output_root / "summary.csv").open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    (output_root / "experiment.json").write_text(json.dumps({
        "source": str(source_path.resolve()),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "manifest": str(manifest_path.resolve()),
        "methods": args.methods,
        "results": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
    main()
