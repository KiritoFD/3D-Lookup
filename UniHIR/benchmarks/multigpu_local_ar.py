"""Shard a single page's local AR ROIs across multiple single-GPU workers.

Each worker gets its own CUDA_VISIBLE_DEVICES and loads the frozen UniHIR model
on that GPU. ROI tasks are cost-balanced across workers, then merged with the
same exclusive edit masks used by the single-GPU path.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _task_from_dict(item):
    from local_ar import ROIBox, ROITask

    return ROITask(
        roi_id=item["roi_id"],
        original_size=tuple(item["original_size"]),
        crop_xyxy=tuple(item["crop_xyxy"]),
        generation_size=tuple(item["generation_size"]),
        boxes_global_px=tuple(ROIBox(*box) for box in item["boxes_global_px"]),
        boxes_local_px=tuple(ROIBox(*box) for box in item["boxes_local_px"]),
    )


def run_worker(args):
    import torch

    from local_ar import _generate_roi
    from utils import UniHIRInferencer, load_model

    tasks = json.loads(Path(args.tasks_file).read_text(encoding="utf-8"))
    source = ImageOps.invert(Image.open(args.image).convert("RGB"))
    model, tokenizer, vae, vae_transform, gen_transform, vit_transform, token_ids = load_model(
        args.model_path,
        max_mem_per_gpu=args.max_mem_per_gpu,
        residency="expert",
    )
    inferencer = UniHIRInferencer(
        model=model,
        vae_model=vae,
        tokenizer=tokenizer,
        vae_transform=vae_transform,
        vae_transform_gen=gen_transform,
        vit_transform=vit_transform,
        new_token_ids=token_ids,
    )
    inferencer._timing = False
    out_root = Path(args.output_dir)
    for entry in tasks:
        index = int(entry["index"])
        task = _task_from_dict(entry["task"])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        crop, condition, generated, palette = _generate_roi(
            inferencer,
            source,
            task,
            args.num_timesteps,
            args.seed + index,
            mask_hint=entry["hint"],
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        out_dir = out_root / entry["subdir"] / task.roi_id
        out_dir.mkdir(parents=True, exist_ok=True)
        crop.save(out_dir / "original.png")
        condition.save(out_dir / "condition.png")
        generated.save(out_dir / "generated.png")
        palette.save(out_dir / "palette.png")
        stats = json.dumps(dict(
            gpu=os.environ["CUDA_VISIBLE_DEVICES"], roi=task.roi_id, hint=entry["hint"],
            seconds=round(seconds, 3), seed=args.seed + index, steps=args.num_timesteps,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        ))
        (out_dir / "stats.json").write_text(stats)
        print(stats, flush=True)
    torch.cuda.synchronize()


def run_master(args):
    from local_ar import _exclusive_edit_masks, plan_rois
    from modeling.infer import AnnotationRenderer

    source = Image.open(args.image).convert("RGB")
    source_internal = ImageOps.invert(source)
    text_merge = Path(args.annotations_file).read_text(encoding="utf-8")
    plan = plan_rois(
        source.size,
        text_merge,
        roi_size=args.roi_size,
        mode="local",
        annotation_renderer=AnnotationRenderer(),
    )
    masks = _exclusive_edit_masks(plan.tasks, source.size, args.mask_border, args.mask_feather)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    workers_dir = output_root / "workers"
    workers_dir.mkdir(exist_ok=True)
    (output_root / "roi_plan.json").write_text(
        json.dumps(plan.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    task_dict = plan.to_dict()["tasks"]
    hints = args.hints or [not args.no_mask_hint]
    arms = {hint: hint if args.hints else "" for hint in hints}
    if not args.merge_only:
        gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
        if not gpus:
            raise ValueError("--gpus must contain at least one GPU index")
        if len(set(hints)) != len(hints) or len(set(gpus)) != len(gpus):
            raise ValueError("Duplicate hint or GPU")
        loads = [0] * len(gpus)
        shards = [[] for _ in gpus]
        costs = [task["generation_size"][0] * task["generation_size"][1] for task in task_dict]
        for index in range(len(task_dict)):
            for hint, subdir in arms.items():
                slot = min(range(len(gpus)), key=lambda i: (loads[i], i))
                shards[slot].append({
                    "index": index, "task": task_dict[index], "hint": hint,
                    "subdir": subdir, "seed": args.seed + index,
                })
                loads[slot] += costs[index]

        procs = []
        for slot, gpu in enumerate(gpus):
            if not shards[slot]:
                continue
            tasks_file = workers_dir / f"worker_{slot}.json"
            tasks_file.write_text(json.dumps(shards[slot], ensure_ascii=False), encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
            env.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--tasks-file", str(tasks_file),
                "--image", args.image,
                "--model-path", args.model_path,
                "--output-dir", str(output_root),
                "--num-timesteps", str(args.num_timesteps),
                "--seed", str(args.seed),
                "--max-mem-per-gpu", args.max_mem_per_gpu,
            ]
            print(f"[multigpu] gpu={gpu} tasks={len(shards[slot])} load={loads[slot]}", flush=True)
            procs.append((gpu, subprocess.Popen(cmd, env=env)))
        for gpu, proc in procs:
            code = proc.wait()
            if code != 0:
                raise RuntimeError(f"worker on GPU {gpu} failed with exit code {code}")

    for subdir in arms.values():
        root = output_root / subdir
        root.mkdir(exist_ok=True)
        composite = source_internal.copy()
        for task in plan.tasks:
            directory = root / task.roi_id
            palette = Image.open(directory / "palette.png").convert("RGB")
            masks[task.roi_id].save(directory / "edit_mask.png")
            composite.paste(palette, task.crop_xyxy[:2], masks[task.roi_id])
        composite.save(root / "full_composite.png")
        ImageOps.invert(composite).save(root / "final.png")
    print(f"[multigpu] complete: rois={len(plan.tasks)} output={output_root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--tasks-file", default=None)
    parser.add_argument("--image", required=True)
    parser.add_argument("--annotations-file", default=None)
    parser.add_argument("--model-path", default="UniHIR")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--roi-size", type=int, default=512)
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-border", type=int, default=2)
    parser.add_argument("--mask-feather", type=int, default=6)
    parser.add_argument("--max-mem-per-gpu", default="22GiB")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-mask-hint", action="store_true")
    group.add_argument("--hints", nargs="+", choices=["blue", "black", "black_fill", "blue_line", "unmarked"])
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        if not args.tasks_file:
            raise ValueError("--tasks-file is required for worker mode")
        run_worker(args)
    else:
        if not args.annotations_file:
            raise ValueError("--annotations-file is required for master mode")
        run_master(args)


if __name__ == "__main__":
    main()
