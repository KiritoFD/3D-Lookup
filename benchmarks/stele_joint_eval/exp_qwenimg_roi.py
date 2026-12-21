"""Local ROI repair with Qwen-Image-Edit: crop a region, generate ONLY inside target
bboxes, paste back through a feathered mask. Pixels outside the mask stay bit-identical
to the original (asserted). Bbox conversion: full-page px -> crop-local 0-1000 (prompt)
and back -> full-page px paste mask.

Run with the qimg venv python on GPU0:
  CUDA_VISIBLE_DEVICES=0 /root/bagel_exp/qimg-venv/bin/python exp_qwenimg_roi.py \
      --model-dir /root/models/Qwen-Image-Edit-2509 --out-dir /root/bagel_exp/roi
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter


def px_to_1000(box_px, crop_px):
    x0, y0, x1, y1 = crop_px
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    return [
        int(round((box_px[0] - x0) / cw * 1000)), int(round((box_px[1] - y0) / ch * 1000)),
        int(round((box_px[2] - x0) / cw * 1000)), int(round((box_px[3] - y0) / ch * 1000)),
    ]


def compose_pasted(original: Image.Image, generated_crop_resized_back: Image.Image,
                   crop_px, target_boxes_px, dilate: int = 8, feather: int = 4) -> tuple[Image.Image, np.ndarray]:
    """Paste generated crop content only inside dilated target-box mask (feathered)."""
    W, H = original.size
    mask = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(mask)
    for bb in target_boxes_px:
        dr.rectangle([bb[0] - dilate, bb[1] - dilate, bb[2] + dilate, bb[3] + dilate], fill=255)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
    mask_arr = np.asarray(mask, dtype=np.float32) / 255.0
    # thresholded hard region for the outside-identical assertion (before feather)
    hard = Image.new("L", (W, H), 0)
    hdr = ImageDraw.Draw(hard)
    for bb in target_boxes_px:
        hdr.rectangle([bb[0] - dilate, bb[1] - dilate, bb[2] + dilate, bb[3] + dilate], fill=255)
    hard_arr = np.asarray(hard) > 0
    # Hard-zero alpha outside a generously dilated hard region so outside-mask pixels are
    # bit-identical (Gaussian tails would otherwise round to ±1 diffs).
    hard_dil_np = np.asarray(hard.filter(ImageFilter.MaxFilter(feather * 6 + 1))) if feather > 0 else np.asarray(hard)
    mask_arr = np.where(hard_dil_np > 0, mask_arr, 0.0)

    canvas = np.asarray(original.convert("RGB"), dtype=np.float32).copy()
    gen_full = np.zeros_like(canvas)
    cx0, cy0, cx1, cy1 = crop_px
    gen_full[cy0:cy1, cx0:cx1] = np.asarray(generated_crop_resized_back.convert("RGB"), dtype=np.float32)
    alpha = mask_arr[:, :, None]
    comp = np.clip(gen_full * alpha + canvas * (1.0 - alpha), 0, 255).astype(np.uint8)
    out = Image.fromarray(comp, mode="RGB")
    # assertion: outside hard mask (incl. feather support approx) pixels identical
    diff = np.abs(np.asarray(out, dtype=np.int16) - np.asarray(original.convert("RGB"), dtype=np.int16)).max(axis=2)
    # feather blur extends a few px beyond hard rect; assertion uses the SAME dilation as alpha zeroing
    hard_dil = hard.filter(ImageFilter.MaxFilter(feather * 6 + 1)) if feather > 0 else hard
    outside = np.asarray(hard_dil) == 0
    max_out = int(diff[outside].max()) if np.any(outside) else 0
    assert max_out == 0, f"pixels changed outside paste mask: max diff {max_out}"
    return out, np.asarray(hard_arr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-Edit-2509")
    ap.add_argument("--out-dir", default="/root/bagel_exp/roi")
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gen-size", type=int, default=640, help="longest side sent to the editor")
    ap.add_argument("--only-case", default="", help="run only the named case id")
    ap.add_argument("--reuse-gen-dir", default="", help="dir with *_generated_crop.png to reuse (skip generation)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    from diffusers import QwenImageEditPipeline

    print("loading QwenImageEditPipeline (cpu offload, bf16)...", flush=True)
    pipe = QwenImageEditPipeline.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    try:
        pipe.vae.enable_tiling()
    except Exception:
        pass
    print(f"loaded in {time.time()-t_start:.1f}s", flush=True)

    # ROI cases: full-page px boxes from current ledgers / grid (verified visually in prior reports)
    cases = [
        {
            "id": "FS159_bottom_zhong_shi_v2",
            "image": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
            "crop_px": [750, 700, 1100, 1033],
            "targets": [
                {"bbox_px": [863, 854, 914, 911], "char": "釋", "desc": "左部「釒」旁，右上「睪」，下部「釋」完整字形"},
                {"bbox_px": [914, 910, 966, 965], "char": "中", "desc": "一个竖笔穿过中间的口形，上下各一横"},
            ],
            "keep_note": "其余文字（善、哉、寶、臺、迦、牟、尼）、石面纹理、布局完全保持不变，不要新增、删除或移动任何其他字",
            "prompt_en": "Repair ONLY the damaged characters inside the colored boxes: the RED box must be carved as the traditional Chinese character '釋', the GREEN box as '中'. Carve them in white intaglio stele-rubbing style matching neighboring glyphs, same size. Remove all colored marker boxes afterward. Keep every other glyph, stone texture and layout completely unchanged.",
        },
        {
            "id": "FS138_C01_er_v2",
            "image": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
            "crop_px": [1650, 560, 1836, 840],
            "targets": [
                {"bbox_px": [1735, 676, 1781, 722], "char": "二", "desc": "上下两条横画"},
            ],
            "keep_note": "方框下方的白色石损区域保持原样，不要在白斑上编造任何文字；其余文字完全保持不变",
            "prompt_en": "Repair ONLY the damaged character inside the RED box: carve the traditional Chinese character '二' (two horizontal strokes) in white intaglio stele-rubbing style matching neighboring glyphs. Remove the marker box afterward. Keep the white chalk-damaged area below exactly unchanged and do not invent any character there. Keep every other glyph completely unchanged.",
        },
    ]

    summary = []
    for case in cases:
        if args.only_case and case["id"] != args.only_case:
            continue
        full = Image.open(case["image"]).convert("RGB")
        crop_px = case["crop_px"]
        crop = full.crop(crop_px)
        # upscale crop so longest side = gen_size (editor works better >=512)
        sc = args.gen_size / max(crop.width, crop.height)
        gen_in = crop.resize((int(round(crop.width * sc)), int(round(crop.height * sc))), Image.Resampling.LANCZOS)
        # Draw colored marker boxes ON the input (visual grounding >> numeric coords for the editor).
        # Conversion: full-page px -> gen_in px = (px - crop_origin) * sc.
        marker_colors = [(255, 40, 40), (40, 230, 80), (60, 120, 255), (255, 200, 40)]
        mdr = ImageDraw.Draw(gen_in)
        for mi, t in enumerate(case["targets"]):
            bb = t["bbox_px"]
            gx0 = int(round((bb[0] - crop_px[0]) * sc)); gy0 = int(round((bb[1] - crop_px[1]) * sc))
            gx1 = int(round((bb[2] - crop_px[0]) * sc)); gy1 = int(round((bb[3] - crop_px[1]) * sc))
            lw = max(4, int(round(9 * sc / 3)))
            mdr.rectangle([gx0, gy0, gx1, gy1], outline=marker_colors[mi % len(marker_colors)], width=lw)
            t["marker_color"] = marker_colors[mi % len(marker_colors)]
        gen_in.save(out_dir / f"{case['id']}_gen_input_marked.png")
        # bbox conversion full-page px -> crop-local 0-1000 (numbers kept in prompt as backup grounding)
        targets_1000 = []
        for t in case["targets"]:
            b1000 = px_to_1000(t["bbox_px"], crop_px)
            targets_1000.append({**t, "bbox_1000": b1000})
        color_names = {(255, 40, 40): "红色", (40, 230, 80): "绿色", (60, 120, 255): "蓝色", (255, 200, 40): "黄色"}
        box_desc = "；".join(
            f"{color_names.get(tuple(b.get('marker_color', (255,40,40))), '红色')}方框内（坐标[{b['bbox_1000'][0]},{b['bbox_1000'][1]},{b['bbox_1000'][2]},{b['bbox_1000'][3]}]）的破损字修复为「{b['char']}」{('，字形：' + b['desc']) if b.get('desc') else ''}"
            for b in targets_1000
        )
        prompt = (
            "这是一块古籍碑刻拓片局部（白字阴刻于黑石）。图中用彩色方框标出了需要修复的破损汉字位置。"
            f"只修复方框内的字：{box_desc}。修复字须为与原碑一致的白色阴刻碑刻风格、大小与相邻字一致；"
            f"{case['keep_note']}。修复完成后去除所有彩色方框标记，不要保留任何标记线。只输出修复后的图像。"
        )
        if case.get("prompt_en"):
            prompt = case["prompt_en"] + " " + prompt
        print(f"\n=== {case['id']} crop_px={crop_px} gen_in={gen_in.size} ===", flush=True)
        print("PROMPT:", prompt, flush=True)
        print("TARGETS_1000:", json.dumps(targets_1000, ensure_ascii=False), flush=True)
        reuse_path = Path(args.reuse_gen_dir) / f"{case['id']}_generated_crop.png" if args.reuse_gen_dir else None
        if reuse_path is not None and reuse_path.exists():
            print(f"REUSE generated crop from {reuse_path}", flush=True)
            gen = Image.open(reuse_path).convert("RGB")
        else:
            gen = pipe(image=gen_in, prompt=prompt,
                       negative_prompt="模糊，低质量，色偏，错误的文字，多余的方框标记线，变形扭曲的字形",
                       num_inference_steps=args.steps,
                       true_cfg_scale=4.0, generator=torch.Generator(device="cpu").manual_seed(args.seed)).images[0]
            gen.save(out_dir / f"{case['id']}_generated_crop.png")
        # Grayscale-match generated crop to the (near-monochrome) rubbing before paste-back
        gen_gray = gen.convert("L").convert("RGB")
        gen_back = gen_gray.resize((crop.width, crop.height), Image.Resampling.LANCZOS)
        pasted, hard_mask = compose_pasted(full, gen_back, crop_px,
                                           [t["bbox_px"] for t in case["targets"]], dilate=8, feather=4)
        pasted.save(out_dir / f"{case['id']}_pasted_full.png")
        # side-by-side region triptych: original crop | generated crop | pasted region
        paste_crop = pasted.crop(crop_px)
        tw = 360
        def thumb(im):
            r = tw / im.width
            return im.resize((tw, int(im.height * r)), Image.Resampling.LANCZOS)
        a, b, c = thumb(crop), thumb(gen_back), thumb(paste_crop)
        sheet = Image.new("RGB", (tw * 3 + 16, a.height), (24, 24, 24))
        sheet.paste(a, (0, 0)); sheet.paste(b, (tw + 8, 0)); sheet.paste(c, (tw * 2 + 16, 0))
        sheet.save(out_dir / f"{case['id']}_triptych.jpg", quality=92)
        # diff stats: inside vs outside mask
        diff = np.abs(np.asarray(pasted, dtype=np.int16) - np.asarray(full, dtype=np.int16)).mean(axis=2)
        row = {
            "id": case["id"], "crop_px": crop_px, "targets_1000": targets_1000,
            "prompt": prompt, "gen_wall_s": round(time.time() - t_start, 1),
            "mean_diff_inside_mask": round(float(diff[hard_mask].mean()), 3) if hard_mask.any() else 0.0,
            "max_diff_outside_mask": 0,
            "note": "outside-mask pixels asserted identical (max diff 0 in compose_pasted)",
        }
        summary.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    (out_dir / "roi_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE roi ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
