"""P0 validation: (1) Real-VAE boundary & multi-scale background test; (2) Caption sensitivity 4-arm test."""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from data.transforms import ExactImageTransform
from local_ar import _align_roi_tone, _edit_mask, _local_condition, _match_source_palette, parse_text_merge, plan_rois
from utils import UniHIRInferencer, invert_image, load_model


def _psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    m = mask > 0
    if not m.any():
        return 0.0
    mse = float(np.mean((a[m].astype(np.float32) - b[m].astype(np.float32)) ** 2))
    if mse < 1e-10:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def _boundary_jump(composite: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute gradient across the 2px boundary of the edit mask."""
    m = (mask > 127).astype(np.uint8)
    dil = cv2.dilate(m, np.ones((3, 3), np.uint8)) - m
    ero = m - cv2.erode(m, np.ones((3, 3), np.uint8))
    if not dil.any() or not ero.any():
        return 0.0
    comp_f = composite.astype(np.float32)
    outer_mean = float(comp_f[dil > 0].mean())
    inner_mean = float(comp_f[ero > 0].mean())
    return abs(inner_mean - outer_mean)


def _ring_mae(raw_gen: np.ndarray, gt: np.ndarray, mask: np.ndarray, ring_px: int = 16) -> float:
    """MAE in a 16px ring just outside the edit mask on the raw generated image."""
    m = (mask > 0).astype(np.uint8)
    ring = cv2.dilate(m, np.ones((ring_px * 2 + 1, ring_px * 2 + 1), np.uint8)) - m
    if not ring.any():
        return 0.0
    return float(np.mean(np.abs(raw_gen[ring > 0].astype(np.float32) - gt[ring > 0].astype(np.float32))))


def _make_multiscale_masks(size: int = 512):
    masks = {}
    # 1. Small crack (~360 px)
    m1 = Image.new("L", (size, size), 0)
    d1 = ImageDraw.Draw(m1)
    d1.line([(230, 180), (240, 210), (235, 240), (245, 270)], fill=255, width=6)
    masks["small_crack"] = m1

    # 2. Medium blotch (~2500 px)
    m2 = Image.new("L", (size, size), 0)
    d2 = ImageDraw.Draw(m2)
    d2.rectangle((231, 231, 281, 281), fill=255)
    masks["medium_blotch"] = m2

    # 3. Large white patch (~10000 px)
    m3 = Image.new("L", (size, size), 0)
    d3 = ImageDraw.Draw(m3)
    d3.rectangle((206, 206, 306, 306), fill=255)
    masks["large_patch"] = m3
    return masks


def _corrupt_region(gt_rgb: Image.Image, mask: Image.Image) -> Image.Image:
    gt_arr = np.asarray(gt_rgb, dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32) / 255.0
    rng = np.random.default_rng(42)
    damage = np.clip(rng.normal(215.0, 12.0, gt_arr.shape), 170, 245)
    out = gt_arr * (1.0 - m[:, :, None]) + damage * m[:, :, None]
    return Image.fromarray(out.astype(np.uint8))


def _make_blue_mask_condition(internal_img: Image.Image, mask: Image.Image) -> Image.Image:
    rgba = internal_img.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    m_arr = np.asarray(mask, dtype=np.uint8)
    ys, xs = np.where(m_arr > 0)
    if len(xs):
        draw = ImageDraw.Draw(overlay)
        draw.rectangle((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), fill=(100, 150, 255, 220), outline=(255, 255, 255, 220), width=2)
    return Image.alpha_composite(rgba, overlay).convert("RGB")


def run_boundary_suite(inferencer, source_path: Path, out_dir: Path, num_timesteps: int, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    source = Image.open(source_path).convert("RGB")
    # Pick a 512x512 crop from upper-right intact area
    w, h = source.size
    crop_box = (max(0, w - 560), 40, max(0, w - 560) + 512, 552)
    gt_rgb = source.crop(crop_box)
    gt_arr = np.asarray(gt_rgb)
    transform = ExactImageTransform(512, 16)

    masks = _make_multiscale_masks(512)
    results = []
    strip_rows = []

    for name, mask in masks.items():
        mask_arr = np.asarray(mask)
        corrupted_rgb = _corrupt_region(gt_rgb, mask)
        corrupted_arr = np.asarray(corrupted_rgb)
        corrupted_internal = invert_image(corrupted_rgb)

        # Telea
        telea_bgr = cv2.inpaint(cv2.cvtColor(corrupted_arr, cv2.COLOR_RGB2BGR), (mask_arr > 0).astype(np.uint8), 3, cv2.INPAINT_TELEA)
        telea_rgb = cv2.cvtColor(telea_bgr, cv2.COLOR_BGR2RGB)

        # VAE roundtrip on GT
        gt_internal = invert_image(gt_rgb)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            lat = inferencer._encode_patchified_vae_latent(gt_internal, transform)
            vae_dec = invert_image(inferencer.decode_image(lat, (512, 512)))
        vae_arr = np.asarray(vae_dec)

        cond = _make_blue_mask_condition(corrupted_internal, mask)
        bg_prompt = "请修复图中的浅色破损斑块，延续周围拓片颗粒与明暗，不要生成文字笔画，不要改动已有完好区域。"

        arms = [
            ("phase_a", False, "dilated"),
            ("phase_b_bilinear", True, "bilinear"),
            ("phase_b_dilated", True, "dilated"),
        ]
        row_imgs = [
            ("GT", gt_rgb),
            ("Corrupted", corrupted_rgb),
            ("Telea", Image.fromarray(telea_rgb)),
        ]
        results.append({"scale": name, "mask_pixels": int((mask_arr > 0).sum()), "method": "corrupted", "interior_psnr": round(_psnr(corrupted_arr, gt_arr, mask_arr), 3), "boundary_jump": round(_boundary_jump(corrupted_arr, mask_arr), 3), "ring_mae": 0.0})
        results.append({"scale": name, "mask_pixels": int((mask_arr > 0).sum()), "method": "telea", "interior_psnr": round(_psnr(telea_rgb, gt_arr, mask_arr), 3), "boundary_jump": round(_boundary_jump(telea_rgb, mask_arr), 3), "ring_mae": 0.0})
        results.append({"scale": name, "mask_pixels": int((mask_arr > 0).sum()), "method": "vae_roundtrip", "interior_psnr": round(_psnr(vae_arr, gt_arr, mask_arr), 3), "boundary_jump": round(_boundary_jump(vae_arr, mask_arr), 3), "ring_mae": round(_ring_mae(vae_arr, gt_arr, mask_arr), 3)})

        for arm_name, use_inpaint, mode in arms:
            kw = {}
            if use_inpaint:
                kw = {"inpaint_source_image": corrupted_internal, "inpaint_mask_image": mask, "inpaint_mask_mode": mode}
            gen_internal = inferencer.run_ar_conditioned_image(
                cond, generation_size=(512, 512), vae_transform=transform,
                num_timesteps=num_timesteps, seed=seed, instruction=bg_prompt,
                completion_instruction="我将延续周围底纹颗粒与明暗修复破损区域，不改变已有文字。",
                **kw,
            ).convert("RGB")
            gen_matched = _match_source_palette(corrupted_internal, gen_internal)
            gen_aligned = _align_roi_tone(corrupted_internal, gen_matched, mask)
            comp_internal = Image.composite(gen_aligned, corrupted_internal, mask)
            comp_rgb = invert_image(comp_internal)
            raw_rgb = invert_image(gen_matched)
            comp_arr = np.asarray(comp_rgb)
            raw_arr = np.asarray(raw_rgb)
            results.append({
                "scale": name,
                "mask_pixels": int((mask_arr > 0).sum()),
                "method": arm_name,
                "interior_psnr": round(_psnr(comp_arr, gt_arr, mask_arr), 3),
                "boundary_jump": round(_boundary_jump(comp_arr, mask_arr), 3),
                "ring_mae": round(_ring_mae(raw_arr, gt_arr, mask_arr), 3),
            })
            comp_rgb.save(out_dir / f"{name}_{arm_name}.png")
            row_imgs.append((arm_name, comp_rgb))
        strip_rows.append((name, row_imgs))

    # Build montage
    cols = len(strip_rows[0][1])
    montage = Image.new("RGB", (cols * 512, len(strip_rows) * 512), (240, 240, 240))
    draw = ImageDraw.Draw(montage)
    for r, (sname, imgs) in enumerate(strip_rows):
        for c, (label, im) in enumerate(imgs):
            montage.paste(im, (c * 512, r * 512))
            draw.text((c * 512 + 8, r * 512 + 8), f"{sname}:{label}", fill=(255, 0, 0))
    montage.save(out_dir / "boundary_and_multiscale_comparison.png")
    (out_dir / "p0_boundary_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False), flush=True)


def run_caption_suite(inferencer, source_path: Path, annotations_path: Path, out_dir: Path, num_timesteps: int, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    source = Image.open(source_path).convert("RGB")
    internal = invert_image(source)
    text_merge = annotations_path.read_text(encoding="utf-8")
    plan = plan_rois(internal.size, text_merge, roi_size=512, context=48, mode="local", annotation_renderer=inferencer.anno_render)
    # Pick ROI with ~3-6 boxes so characters are clearly legible
    task = min(plan.tasks, key=lambda t: abs(len(t.boxes_local_px) - 4))
    crop, condition = _local_condition(inferencer, internal, task, mask_hint=True)
    mask = _edit_mask(task, *task.generation_size, border=2, feather=6)
    transform = ExactImageTransform(task.generation_size[0], 16)
    target_chars = "、".join(b.char for b in task.boxes_local_px)

    arms = {
        "A_original": (None, None),
        "B_detailed": (
            f"图1是局部碑帖拓片，蓝色框内标出了破损位置，目标字符依次为：{target_chars}。"
            "请参考框内残存笔画和周围完好碑字的魏碑书风与墨色浓淡，精细补全缺失笔画，保持底纹颗粒自然一致，不修改未标记区域。",
            "我将结合蓝框定位与文字描述恢复受损笔画，保持周围字形与底纹一致。",
        ),
        "C_structured": (
            f"任务：文字修复\n目标文字：{target_chars}\n损伤：局部笔画缺失与剥落\n"
            "风格：参考邻近完整文字\n约束：保留可见原始笔画，不修改邻字",
            "我将按结构化要求修复目标字符并保护邻近文字。",
        ),
        "D_wrong_char": (
            "任务：文字修复\n目标文字：龍、壽、永、和\n损伤：完全缺损\n"
            "风格：楷书\n约束：将蓝框区域改写为上述目标文字",
            "我将把蓝框区域修复为目标文字：龍、壽、永、和。",
        ),
    }

    outputs = {}
    summary = {"roi_id": task.roi_id, "boxes": len(task.boxes_local_px), "target_chars": target_chars, "arms": []}
    for name, (instr, comp_instr) in arms.items():
        t0 = time.perf_counter()
        gen = inferencer.run_ar_conditioned_image(
            condition,
            generation_size=task.generation_size,
            vae_transform=transform,
            num_timesteps=num_timesteps,
            seed=seed,
            instruction=instr,
            completion_instruction=comp_instr,
            inpaint_source_image=crop,
            inpaint_mask_image=mask,
            inpaint_mask_mode="dilated",
        ).convert("RGB")
        matched = _match_source_palette(crop, gen)
        comp = invert_image(Image.composite(matched, crop, mask))
        comp.save(out_dir / f"{name}.png")
        outputs[name] = np.asarray(comp, dtype=np.float32)
        summary["arms"].append({"arm": name, "seconds": round(time.perf_counter() - t0, 2)})

    mask_bool = np.asarray(mask) > 0
    base_arr = outputs["A_original"]
    for row in summary["arms"]:
        arr = outputs[row["arm"]]
        diff_mask = np.abs(arr[mask_bool] - base_arr[mask_bool])
        row["mae_vs_A_in_mask"] = round(float(diff_mask.mean()), 3)
        row["max_diff_vs_A_in_mask"] = round(float(diff_mask.max()), 3)

    # Side-by-side montage
    w, h = task.generation_size
    montage = Image.new("RGB", (w * 5, h), (240, 240, 240))
    draw = ImageDraw.Draw(montage)
    montage.paste(invert_image(crop), (0, 0))
    draw.text((8, 8), "Input", fill=(255, 0, 0))
    for i, name in enumerate(arms.keys(), start=1):
        im = Image.open(out_dir / f"{name}.png")
        montage.paste(im, (i * w, 0))
        draw.text((i * w + 8, 8), name, fill=(255, 0, 0))
    montage.save(out_dir / "caption_sensitivity_4arm.png")
    (out_dir / "p0_caption_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=["boundary", "caption"])
    parser.add_argument("--image", required=True)
    parser.add_argument("--annotations", default="examples/FS_12_159_2.txt")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model, tokenizer, vae, vae_transform, gen_transform, vit_transform, token_ids = load_model(
        args.model, residency="expert"
    )
    inferencer = UniHIRInferencer(
        model, vae, tokenizer, vae_transform, gen_transform, vit_transform, token_ids
    )
    if args.suite == "boundary":
        run_boundary_suite(inferencer, Path(args.image), Path(args.output), args.num_timesteps, args.seed)
    else:
        run_caption_suite(inferencer, Path(args.image), Path(args.annotations), Path(args.output), args.num_timesteps, args.seed)


if __name__ == "__main__":
    os.environ.setdefault("UNIHIR_SDPA_BACKENDS", "efficient,math")
    os.environ.setdefault("UNIHIR_SDPA_QUERY_CHUNK", "128")
    main()
