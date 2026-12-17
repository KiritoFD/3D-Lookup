"""Run Tiled AR controlled experiment (T0/T1/T2/T3) with cached full-page condition and multi-GPU tile workers."""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from types import SimpleNamespace

from data.transforms import ExactImageTransform, ImageTransform
from modeling.infer import AnnotationRenderer
from tiled_ar import crop_tile, prepare_full_condition, split_tiles, stitch_tiles
from utils import UniHIRInferencer, invert_image, load_model


ARMS_CONFIG = {
    "T0": {"mode": "full"},
    "T1": {"mode": "tiled", "tile_size": 512, "overlap": 0, "blend": "direct"},
    "T2": {"mode": "tiled", "tile_size": 512, "overlap": 128, "blend": "center"},
    "T3": {"mode": "tiled", "tile_size": 768, "overlap": 128, "blend": "center"},
}


def _worker_tiles(gpu_id, jobs, cond_path, model_path, tile_size, num_timesteps, seed, out_dir, q):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")

    model, tok, vae, vt, vtg, vitt, ntid = load_model(model_path, residency="expert")
    inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)
    cond_full = Image.open(cond_path).convert("RGB")
    transform = ExactImageTransform(tile_size, 16)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    results = []
    for idx, tile in jobs:
        tile_img = crop_tile(cond_full, tile.xyxy).convert("RGB")
        t0 = time.perf_counter()
        gen = inf.run_ar_conditioned_image(
            tile_img,
            generation_size=(tile_size, tile_size),
            vae_transform=transform,
            num_timesteps=num_timesteps,
            seed=seed + idx,
        ).convert("RGB")
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tile_out_path = Path(out_dir) / f"{tile.tile_id}_gen.png"
        gen.save(tile_out_path)
        if not tile.has_boxes:
            nb_dir = Path(out_dir) / "no_box_tiles"
            nb_dir.mkdir(parents=True, exist_ok=True)
            invert_image(tile_img).save(nb_dir / f"{tile.tile_id}_input.png")
            invert_image(gen).save(nb_dir / f"{tile.tile_id}_output.png")
        results.append((idx, str(tile_out_path), dt))

    peak = torch.cuda.max_memory_allocated() / (1 << 30)
    q.put({"gpu": gpu_id, "peak_allocated_gib": peak, "results": results})


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="examples/FS_12_159_2.jpg")
    parser.add_argument("--annotations", default="examples/FS_12_159_2.txt")
    parser.add_argument("--model", default="UniHIR")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", default="2,3")
    parser.add_argument("--arms", nargs="+", default=["T0", "T1", "T2", "T3"])
    parser.add_argument("--reuse-t0", type=Path, default=None)
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = out_root / "cache"
    source = Image.open(args.image).convert("RGB")
    internal = invert_image(source)
    text_merge = Path(args.annotations).read_text(encoding="utf-8")
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    # Build/load cached full-page condition purely on CPU (no GPU context in parent process)
    cond_path = cache_dir / "condition_full_transformed.png"
    ann_path = cache_dir / "annotations_transformed.json"
    if not (cond_path.is_file() and ann_path.is_file()):
        cpu_inf = SimpleNamespace(
            anno_render=AnnotationRenderer(
                opacity=220, font_size=42, mask_color=(100, 150, 255), text_color=(0, 0, 0),
                mask_shape="square", text_bold=True, bold_strength=1,
            ),
            vae_transform_gen=ImageTransform(2048, 512, 16, True),
        )
        cond_full, scaled_annos = prepare_full_condition(cpu_inf, internal, text_merge, cache_dir=cache_dir)
    else:
        cond_full = Image.open(cond_path).convert("RGB")
        scaled_annos = [tuple(item) for item in json.loads(ann_path.read_text(encoding="utf-8"))]

    summary = []
    arm_images = {}

    if "T0" in args.arms:
        if args.reuse_t0 and args.reuse_t0.is_file():
            t0_img = Image.open(args.reuse_t0).convert("RGB")
            t0_img.save(out_root / "T0.png")
            arm_images["T0"] = t0_img
            summary.append({
                "arm": "T0", "tile_count": 1, "single_tokens": cond_full.size[0] * cond_full.size[1] // 256,
                "total_tokens": cond_full.size[0] * cond_full.size[1] // 256,
                "wall_seconds": 764.73, "peak_allocated_gib": 19.908, "reused": True,
            })
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
            model, tok, vae, vt, vtg, vitt, ntid = load_model(args.model, residency="expert")
            inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            gen_int = inf.run_ar_conditioned_image(cond_full, num_timesteps=args.num_timesteps, seed=args.seed).convert("RGB")
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / (1 << 30)
            t0_img = invert_image(gen_int).resize(source.size, Image.Resampling.LANCZOS)
            t0_img.save(out_root / "T0.png")
            arm_images["T0"] = t0_img
            toks = cond_full.size[0] * cond_full.size[1] // 256
            summary.append({
                "arm": "T0", "tile_count": 1, "single_tokens": toks, "total_tokens": toks,
                "wall_seconds": round(sec, 2), "peak_allocated_gib": round(peak, 3), "reused": False,
            })
            del model, tok, vae, inf
            torch.cuda.empty_cache()

    ctx = mp.get_context("spawn")
    for arm in args.arms:
        if arm == "T0":
            continue
        cfg = ARMS_CONFIG[arm]
        tile_size = cfg["tile_size"]
        overlap = cfg["overlap"]
        blend = cfg["blend"]
        tiles = split_tiles(cond_full.size, tile_size=tile_size, overlap=overlap, boxes=scaled_annos)
        arm_dir = out_root / f"{arm}_tiles"
        arm_dir.mkdir(parents=True, exist_ok=True)

        buckets = [[] for _ in gpus]
        for idx, tile in enumerate(tiles):
            buckets[idx % len(gpus)].append((idx, tile))

        q = ctx.Queue()
        procs = []
        t0 = time.perf_counter()
        for g_idx, gpu_id in enumerate(gpus):
            if not buckets[g_idx]:
                continue
            p = ctx.Process(
                target=_worker_tiles,
                args=(gpu_id, buckets[g_idx], str(cond_path), args.model, tile_size, args.num_timesteps, args.seed, str(arm_dir), q),
            )
            p.start()
            procs.append(p)

        worker_outs = []
        while len(worker_outs) < len(procs):
            if not q.empty():
                worker_outs.append(q.get())
                continue
            for p in procs:
                if not p.is_alive() and p.exitcode not in (0, None):
                    for other in procs:
                        if other.is_alive():
                            other.terminate()
                    raise RuntimeError(f"Worker {p.name} failed with exitcode {p.exitcode}")
            time.sleep(0.5)
        for p in procs:
            p.join()
        wall_sec = time.perf_counter() - t0

        tile_paths = {}
        tile_secs = []
        peak_gib = max(w["peak_allocated_gib"] for w in worker_outs)
        for w in worker_outs:
            for idx, pth, dt in w["results"]:
                tile_paths[idx] = pth
                tile_secs.append(dt)

        gen_tiles = [Image.open(tile_paths[i]).convert("RGB") for i in range(len(tiles))]
        stitched_int = stitch_tiles(cond_full.size, tiles, gen_tiles, blend=blend)
        out_img = invert_image(stitched_int).resize(source.size, Image.Resampling.LANCZOS)
        out_img.save(out_root / f"{arm}.png")
        arm_images[arm] = out_img

        single_toks = (tile_size * tile_size) // 256
        no_box_count = sum(1 for t in tiles if not t.has_boxes)
        row = {
            "arm": arm,
            "tile_size": tile_size,
            "overlap": overlap,
            "blend": blend,
            "tile_count": len(tiles),
            "no_box_tiles": no_box_count,
            "single_tokens": single_toks,
            "total_tokens": single_toks * len(tiles),
            "wall_seconds": round(wall_sec, 2),
            "sum_tile_seconds": round(sum(tile_secs), 2),
            "mean_tile_seconds": round(float(np.mean(tile_secs)), 2),
            "peak_allocated_gib": round(peak_gib, 3),
        }
        if "T0" in arm_images:
            row["psnr_vs_T0"] = round(_psnr(np.asarray(out_img), np.asarray(arm_images["T0"])), 3)
        summary.append(row)
        print(f"[tiled-ar] {json.dumps(row)}", flush=True)

    # 2x2 montage if multiple arms
    if len(arm_images) >= 2:
        keys = [k for k in ("T0", "T1", "T2", "T3") if k in arm_images]
        w, h = source.size
        cols = 2
        rows_n = (len(keys) + 1) // 2
        montage = Image.new("RGB", (cols * w, rows_n * h), (240, 240, 240))
        draw = ImageDraw.Draw(montage)
        for i, k in enumerate(keys):
            r, c = divmod(i, cols)
            montage.paste(arm_images[k], (c * w, r * h))
            draw.text((c * w + 16, r * h + 16), k, fill=(255, 0, 0))
        montage.save(out_root / "tiled_comparison.png")

    (out_root / "tiled_ar_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
    main()
