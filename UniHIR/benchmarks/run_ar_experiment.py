"""Run matched Full AR box-color ablation and Phase A/B local AR experiments."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from local_ar import run_cached_ar
from utils import UniHIRInferencer, invert_image, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--arm",
        required=True,
        choices=["full_blue", "full_black_fill", "full_black_outline", "local_phase_a", "local_phase_b"],
    )
    parser.add_argument("--roi-size", type=int, default=768)
    parser.add_argument("--context", type=int, default=96)
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    source_path = Path(args.image)
    source = Image.open(source_path).convert("RGB")
    source.save(root / "before.png")
    text_merge = Path(args.annotations).read_text(encoding="utf-8")

    model, tokenizer, vae, vae_transform, gen_transform, vit_transform, token_ids = load_model(
        args.model, residency="expert"
    )
    inferencer = UniHIRInferencer(
        model, vae, tokenizer, vae_transform, gen_transform, vit_transform, token_ids
    )
    internal = invert_image(source)

    if args.arm.startswith("full_"):
        hint_style = args.arm.removeprefix("full_")
        mode = "full"
        latent_inpaint = False
    else:
        hint_style = "blue"
        mode = "local"
        latent_inpaint = args.arm == "local_phase_b"

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    kwargs = {
        "output_dir": str(root / f"{args.arm}_debug"),
        "mode": mode,
        "roi_size": args.roi_size,
        "num_timesteps": args.num_timesteps,
        "seed": args.seed,
        "context": args.context,
        "tone_align": True,
        "hint_style": hint_style,
    }
    if latent_inpaint:
        kwargs["latent_inpaint"] = True
    generated, plan = run_cached_ar(inferencer, internal, text_merge, **kwargs)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started

    result = invert_image(generated)
    if result.size != source.size:
        result = result.resize(source.size, Image.Resampling.LANCZOS)
    result.save(root / f"{args.arm}.png")

    row = {
        "arm": args.arm,
        "source": str(source_path),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "annotations_sha256": hashlib.sha256(Path(args.annotations).read_bytes()).hexdigest(),
        "num_timesteps": args.num_timesteps,
        "seed": args.seed,
        "roi_size": args.roi_size,
        "context": args.context,
        "seconds": round(seconds, 3),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1 << 30), 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1 << 30), 3),
        "boxes": len(plan.boxes),
        "roi_count": len(plan.tasks),
        "estimated_tokens": plan.estimated_tokens,
        "generated_size": list(generated.size),
        "changed_pixels": int(np.any(np.asarray(result) != np.asarray(source), axis=2).sum()),
    }
    (root / f"{args.arm}_summary.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
    main()
