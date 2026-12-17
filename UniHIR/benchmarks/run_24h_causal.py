"""24h causal ablations (R1-R5, bg_only) and Global-KV + Tiled-Flow (R6) + z0_hat trajectory."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from data.transforms import ExactImageTransform, ImageTransform
from utils import UniHIRInferencer, invert_image, load_model


def _blue_removal_metrics(
    gen_internal: Image.Image,
    cond_internal: Image.Image,
    src_internal: Image.Image,
    boxes: list[tuple[int, int, int, int, str]],
) -> dict:
    """Measure blue-box removal rate in internal RGB space before any grayscale conversion."""
    g = np.asarray(gen_internal.convert("RGB"), dtype=np.float32)
    c = np.asarray(cond_internal.convert("RGB"), dtype=np.float32)
    s = np.asarray(src_internal.convert("RGB"), dtype=np.float32)
    w, h = gen_internal.size

    box_mask = np.zeros((h, w), dtype=bool)
    removed = 0
    total = 0
    res_chromas = []
    for x1, y1, x2, y2, _ in boxes:
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)
        if x2c <= x1c or y2c <= y1c:
            continue
        box_mask[y1c:y2c, x1c:x2c] = True
        total += 1
        g_blue = np.maximum(0.0, g[y1c:y2c, x1c:x2c, 2] - g[y1c:y2c, x1c:x2c, 0]).mean()
        c_blue = np.maximum(0.0, c[y1c:y2c, x1c:x2c, 2] - c[y1c:y2c, x1c:x2c, 0]).mean()
        res_chromas.append(float(g_blue))
        if g_blue < 15.0 and (c_blue < 1.0 or g_blue <= 0.25 * c_blue):
            removed += 1

    intact_mask = ~box_mask
    intact_mae = float(np.abs(g[intact_mask] - s[intact_mask]).mean()) if intact_mask.any() else 0.0
    return {
        "boxes": total,
        "blue_removed_boxes": removed,
        "blue_box_removal_rate": round(removed / total, 4) if total else 1.0,
        "mean_blue_chroma_residual": round(float(np.mean(res_chromas)), 3) if res_chromas else 0.0,
        "intact_mae": round(intact_mae, 3),
    }


def _boxes_in_region(boxes, xyxy):
    rx1, ry1, rx2, ry2 = xyxy
    out = []
    for x1, y1, x2, y2, ch in boxes:
        if not (x2 <= rx1 or x1 >= rx2 or y2 <= ry1 or y1 >= ry2):
            out.append((max(0, x1 - rx1), max(0, y1 - ry1), min(rx2 - rx1, x2 - rx1), min(ry2 - ry1, y2 - ry1), ch))
    return out


def _scale_boxes(boxes, src_size, dst_size):
    sx = dst_size[0] / src_size[0]
    sy = dst_size[1] / src_size[1]
    return [
        (int(round(x1 * sx)), int(round(y1 * sy)), int(round(x2 * sx)), int(round(y2 * sy)), ch)
        for x1, y1, x2, y2, ch in boxes
    ]


def _run_timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, round(time.perf_counter() - t0, 2), round(torch.cuda.max_memory_allocated() / (1 << 30), 3)


def run_r1_r5(inf, cond_full, src_full, annos, out_dir: Path, num_timesteps: int, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # R1 (1024x576) & R2 (1536x864) Full AR
    for name, sz in (("R1_1024x576", (1024, 576)), ("R2_1536x864", (1536, 864))):
        tr = ImageTransform(sz[0], 512, 16, True)
        c_res = cond_full.resize(sz, Image.Resampling.BICUBIC)
        s_res = src_full.resize(sz, Image.Resampling.BICUBIC)
        b_res = _scale_boxes(annos, cond_full.size, sz)
        gen, sec, peak = _run_timed(
            lambda: inf.run_ar_conditioned_image(c_res, generation_size=sz, vae_transform=tr, num_timesteps=num_timesteps, seed=seed).convert("RGB")
        )
        m = _blue_removal_metrics(gen, c_res, s_res, b_res)
        m.update({"arm": name, "size": list(sz), "seconds": sec, "peak_allocated_gib": peak})
        rows.append(m)
        invert_image(gen).save(out_dir / f"{name}.png")
        print(f"[causal] {json.dumps(m)}", flush=True)

    # Representative 512x512 regions on 2048x1152
    dense_xyxy = (0, 640, 512, 1152)
    dense_cond = cond_full.crop(dense_xyxy)
    dense_src = src_full.crop(dense_xyxy)
    dense_boxes = _boxes_in_region(annos, dense_xyxy)

    # R3: dense_bl 512 -> 1024 -> generate -> 512
    c1024 = dense_cond.resize((1024, 1024), Image.Resampling.BICUBIC)
    tr1024 = ExactImageTransform(1024, 16)
    gen1024, sec, peak = _run_timed(
        lambda: inf.run_ar_conditioned_image(c1024, generation_size=(1024, 1024), vae_transform=tr1024, num_timesteps=num_timesteps, seed=seed).convert("RGB")
    )
    gen512 = gen1024.resize((512, 512), Image.Resampling.LANCZOS)
    m = _blue_removal_metrics(gen512, dense_cond, dense_src, dense_boxes)
    m.update({"arm": "R3_upscale_1024", "size": [1024, 1024], "seconds": sec, "peak_allocated_gib": peak})
    rows.append(m)
    invert_image(gen512).save(out_dir / "R3_upscale_1024.png")
    print(f"[causal] {json.dumps(m)}", flush=True)

    # R4: dense_bl with only 4 boxes
    r4_boxes = dense_boxes[:4]
    r4_cond = inf.anno_render.create_comparison_image(dense_src, r4_boxes)
    tr512 = ExactImageTransform(512, 16)
    gen_r4, sec, peak = _run_timed(
        lambda: inf.run_ar_conditioned_image(r4_cond, generation_size=(512, 512), vae_transform=tr512, num_timesteps=num_timesteps, seed=seed).convert("RGB")
    )
    m = _blue_removal_metrics(gen_r4, r4_cond, dense_src, r4_boxes)
    m.update({"arm": "R4_dense_4boxes", "size": [512, 512], "seconds": sec, "peak_allocated_gib": peak})
    rows.append(m)
    invert_image(gen_r4).save(out_dir / "R4_dense_4boxes.png")
    print(f"[causal] {json.dumps(m)}", flush=True)

    # R5: dense_bl 512 + full-page 384px ViT-only reference
    vit_tr = ImageTransform(384, 224, 16, True)
    gen_r5, sec, peak = _run_timed(
        lambda: inf.run_ar_conditioned_image(
            dense_cond, generation_size=(512, 512), vae_transform=tr512,
            num_timesteps=num_timesteps, seed=seed,
            reference_image=cond_full, reference_vae_transform=vit_tr, reference_vit_only=True,
        ).convert("RGB")
    )
    m = _blue_removal_metrics(gen_r5, dense_cond, dense_src, dense_boxes)
    m.update({"arm": "R5_vit_ref", "size": [512, 512], "seconds": sec, "peak_allocated_gib": peak})
    rows.append(m)
    invert_image(gen_r5).save(out_dir / "R5_vit_ref.png")
    print(f"[causal] {json.dumps(m)}", flush=True)

    # bg_only: 512x512 upper-right intact/noisy region with zero boxes
    bg_crop = src_full.crop((1536, 0, 2048, 512))
    gen_bg, sec, peak = _run_timed(
        lambda: inf.run_ar_conditioned_image(bg_crop, generation_size=(512, 512), vae_transform=tr512, num_timesteps=num_timesteps, seed=seed).convert("RGB")
    )
    bg_diff = float(np.abs(np.asarray(gen_bg, dtype=np.float32) - np.asarray(bg_crop, dtype=np.float32)).mean())
    m_bg = {"arm": "bg_only_no_box", "boxes": 0, "mean_abs_change": round(bg_diff, 3), "seconds": sec, "peak_allocated_gib": peak}
    rows.append(m_bg)
    invert_image(bg_crop).save(out_dir / "bg_only_input.png")
    invert_image(gen_bg).save(out_dir / "bg_only_output.png")
    print(f"[causal] {json.dumps(m_bg)}", flush=True)

    (out_dir / "r1_r5_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def run_r6_traj(inf, cond_full, src_full, annos, out_dir: Path, num_timesteps: int, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # R6: Full 2048x1152 condition KV + 512x512 region output latent
    for name, xyxy in (("R6_dense_bl", (0, 640, 512, 1152)), ("R6_sparse_tr", (1536, 0, 2048, 512))):
        gen_reg, sec, peak = _run_timed(
            lambda: inf.run_ar_conditioned_image(
                cond_full, generation_size=cond_full.size,
                num_timesteps=num_timesteps, seed=seed, region_xyxy=xyxy,
            ).convert("RGB")
        )
        reg_cond = cond_full.crop(xyxy)
        reg_src = src_full.crop(xyxy)
        reg_boxes = _boxes_in_region(annos, xyxy)
        m = _blue_removal_metrics(gen_reg, reg_cond, reg_src, reg_boxes)
        m.update({"arm": name, "region_xyxy": list(xyxy), "seconds": sec, "peak_allocated_gib": peak})
        rows.append(m)
        invert_image(reg_cond).save(out_dir / f"{name}_cond.png")
        invert_image(gen_reg).save(out_dir / f"{name}.png")
        print(f"[causal] {json.dumps(m)}", flush=True)

    # Full AR z0_hat trajectory at steps 10, 20, 30, 40, 49
    z0_traj = {}
    gen_full, sec, peak = _run_timed(
        lambda: inf.run_ar_conditioned_image(
            cond_full, generation_size=cond_full.size, num_timesteps=num_timesteps, seed=seed,
            record_z0_steps={10, 20, 30, 40, 49}, z0_trajectory=z0_traj,
        ).convert("RGB")
    )
    invert_image(gen_full).save(out_dir / "Traj_step50.png")
    for s_idx, lat in sorted(z0_traj.items()):
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            dec = inf.decode_image(lat, cond_full.size[::-1]).convert("RGB")
        m = _blue_removal_metrics(dec, cond_full, src_full, annos)
        m.update({"arm": f"z0_hat_step{s_idx}", "seconds": sec, "peak_allocated_gib": peak})
        rows.append(m)
        invert_image(dec).save(out_dir / f"Traj_z0hat_step{s_idx:02d}.png")
        print(f"[causal] {json.dumps(m)}", flush=True)

    (out_dir / "r6_traj_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=["r1_r5", "r6_traj"])
    parser.add_argument("--source-image", default="examples/FS_12_159_2.jpg")
    parser.add_argument("--cond-full", required=True)
    parser.add_argument("--annos-json", required=True)
    parser.add_argument("--model", default="UniHIR")
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cond_full = Image.open(args.cond_full).convert("RGB")
    src_full = invert_image(Image.open(args.source_image).convert("RGB")).resize(cond_full.size, Image.Resampling.LANCZOS)
    annos = [tuple(item) for item in json.loads(Path(args.annos_json).read_text(encoding="utf-8"))]

    model, tok, vae, vt, vtg, vitt, ntid = load_model(args.model, residency="expert")
    inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)

    if args.suite == "r1_r5":
        run_r1_r5(inf, cond_full, src_full, annos, Path(args.output), args.num_timesteps, args.seed)
    else:
        run_r6_traj(inf, cond_full, src_full, annos, Path(args.output), args.num_timesteps, args.seed)


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
    main()
