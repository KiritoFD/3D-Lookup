import argparse
import csv
import importlib.util
import os
import re
import time
from pathlib import Path

import torch
from PIL import Image

from local_ar import plan_rois, run_ar
from utils import UniHIRInferencer, invert_image, load_model


BOX_PATTERN = re.compile(r"<\|box_start\|>\d+,\d+,\d+,\d+,.+?<\|box_end\|>")


def main():
    parser = argparse.ArgumentParser(description="Profile one identical cached annotation at each local AR size")
    parser.add_argument("--img-path", required=True)
    parser.add_argument("--annotations-file", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--roi-sizes", nargs="+", type=int, default=[512, 768])
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-mem-per-gpu", default="22GiB")
    parser.add_argument("--include-full", action="store_true")
    args = parser.parse_args()

    text_merge = Path(args.annotations_file).read_text(encoding="utf-8")
    final_start = text_merge.rfind("这张古籍图像")
    if final_start >= 0:
        text_merge = text_merge[final_start:]
    match = BOX_PATTERN.search(text_merge)
    if match is None:
        raise ValueError("cached annotations contain no complete character box")
    one_box = match.group(0)

    model, tokenizer, vae_model, vae_transform, vae_transform_gen, vit_transform, new_token_ids = load_model(
        args.model_path,
        max_mem_per_gpu=args.max_mem_per_gpu,
        residency="expert",
    )
    inferencer = UniHIRInferencer(
        model=model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        vae_transform=vae_transform,
        vae_transform_gen=vae_transform_gen,
        vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )
    inferencer._timing = False
    image = invert_image(Image.open(args.img_path).convert("RGB"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    def write_profile():
        with (output_dir / "profile.csv").open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def profile(label, tokens, generate):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        generated = generate()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        output_path = output_dir / f"roi_{label}.png"
        generated.save(output_path)
        row = {
            "roi_size": label,
            "roi_count": 1,
            "flow_tokens": tokens,
            "timesteps": args.num_timesteps,
            "seed": args.seed,
            "generated_size": f"{generated.width}x{generated.height}",
            "ar_seconds": round(elapsed, 3),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1 << 30), 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1 << 30), 3),
            "output": str(output_path),
        }
        rows.append(row)
        print(row, flush=True)
        write_profile()

    for size in args.roi_sizes:
        plan = plan_rois(
            image.size,
            one_box,
            roi_size=size,
            mode="local",
            annotation_renderer=inferencer.anno_render,
        )
        task = plan.tasks[0]
        profile(
            str(size),
            size * size // 256,
            lambda task=task, size=size: run_ar(
                inferencer,
                image,
                one_box,
                roi=task,
                generation_size=(size, size),
                num_timesteps=args.num_timesteps,
                seed=args.seed,
            ),
        )

    if args.include_full:
        full = inferencer.vae_transform_gen.resize_transform(image).size
        profile(
            "full",
            full[0] * full[1] // 256,
            lambda: run_ar(inferencer, image, one_box, num_timesteps=args.num_timesteps, seed=args.seed),
        )
    print(
        f"torch={torch.__version__} cuda={torch.version.cuda} "
        f"gpu={torch.cuda.get_device_name(0)} "
        f"flash_attn_package={importlib.util.find_spec('flash_attn') is not None}",
        flush=True,
    )


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "512")
    main()
