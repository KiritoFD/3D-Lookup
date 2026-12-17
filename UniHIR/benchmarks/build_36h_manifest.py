"""Build the unified 36h experiment manifest (6 cases: 3 scales x {character, background}) on FS_12_159_2."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from modeling.infer import AnnotationRenderer
from utils import invert_image


# Intact upper-right characters on FS_12_159_2.jpg (1836x1033) verified from visual crops.
INTACT_CHARS = [
    {"x1": 1618, "y1": 122, "x2": 1682, "y2": 182, "char": "念"},
    {"x1": 1618, "y1": 184, "x2": 1682, "y2": 244, "char": "佛"},
    {"x1": 1618, "y1": 246, "x2": 1682, "y2": 306, "char": "故"},
    {"x1": 1538, "y1": 184, "x2": 1602, "y2": 244, "char": "為"},
    {"x1": 1538, "y1": 246, "x2": 1602, "y2": 306, "char": "能"},
    {"x1": 1456, "y1": 246, "x2": 1520, "y2": 306, "char": "來"},
]


def _dilated_latent_mask(mask_l: Image.Image, downsample: int = 16) -> Image.Image:
    w, h = mask_l.size
    arr = (np.asarray(mask_l, dtype=np.float32) > 0).astype(np.float32)
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    pooled = F.max_pool2d(t, kernel_size=downsample, stride=downsample)
    dilated = F.max_pool2d(pooled, kernel_size=3, stride=1, padding=1)
    out = (dilated[0, 0].numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def _corrupt(clean_rgb: Image.Image, mask_l: Image.Image, seed: int) -> Image.Image:
    arr = np.asarray(clean_rgb, dtype=np.float32)
    m = np.asarray(mask_l, dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    dmg = np.clip(rng.normal(215.0, 12.0, arr.shape), 170.0, 245.0)
    out = arr * (1.0 - m[:, :, None]) + dmg * m[:, :, None]
    return Image.fromarray(out.astype(np.uint8))


def _blue_box_condition(internal_img: Image.Image, mask_l: Image.Image) -> Image.Image:
    rgba = internal_img.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    ys, xs = np.where(np.asarray(mask_l) > 0)
    if len(xs):
        draw = ImageDraw.Draw(overlay)
        draw.rectangle(
            (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
            fill=(100, 150, 255, 220),
            outline=(255, 255, 255, 220),
            width=2,
        )
    return Image.alpha_composite(rgba, overlay).convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="examples/FS_12_159_2.jpg")
    parser.add_argument("--output", required=True)
    parser.add_argument("--roi-size", type=int, default=768)
    args = parser.parse_args()

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    clean_full = Image.open(args.image).convert("RGB")
    fw, fh = clean_full.size
    roi_size = args.roi_size
    rx1 = max(0, fw - roi_size - 24)
    ry1 = 24
    roi_bbox = [rx1, ry1, rx1 + roi_size, ry1 + roi_size]

    renderer = AnnotationRenderer(
        opacity=220, font_size=42, mask_color=(100, 150, 255), text_color=(0, 0, 0),
        mask_shape="square", text_bold=True, bold_strength=1,
    )

    cases_spec = [
        # Character cases (stroke-aware & multi-box)
        ("char_small", "character", "small", [INTACT_CHARS[1]], "stroke_mid"),
        ("char_medium", "character", "medium", [INTACT_CHARS[1]], "full_box"),
        ("char_large", "character", "large", [INTACT_CHARS[0], INTACT_CHARS[1], INTACT_CHARS[2]], "full_box"),
        # Background cases (3 scales matching P0: ~577, ~2601, ~10201 px)
        ("bg_small", "background", "small", [], "crack"),
        ("bg_medium", "background", "medium", [], "blotch"),
        ("bg_large", "background", "large", [], "patch"),
    ]

    manifest = []
    for idx, (case_id, dtype, scale, boxes, shape_kind) in enumerate(cases_spec):
        cdir = out_root / case_id
        cdir.mkdir(parents=True, exist_ok=True)

        m_full = Image.new("L", (fw, fh), 0)
        draw = ImageDraw.Draw(m_full)
        if dtype == "character":
            for b in boxes:
                if shape_kind == "stroke_mid":
                    mx = (b["x1"] + b["x2"]) // 2
                    draw.rectangle((b["x1"] + 6, b["y1"] + 12, mx + 8, b["y2"] - 12), fill=255)
                else:
                    draw.rectangle((b["x1"], b["y1"], b["x2"], b["y2"]), fill=255)
        else:
            cx, cy = rx1 + 320, ry1 + 320
            if shape_kind == "crack":
                draw.line([(cx - 24, cy - 45), (cx - 14, cy - 15), (cx - 19, cy + 15), (cx - 9, cy + 45)], fill=255, width=6)
            elif shape_kind == "blotch":
                draw.rectangle((cx - 25, cy - 25, cx + 25, cy + 25), fill=255)
            else:
                draw.rectangle((cx - 50, cy - 50, cx + 50, cy + 50), fill=255)

        dmg_full = _corrupt(clean_full, m_full, seed=42 + idx)
        m_roi = m_full.crop(roi_bbox)
        m_latent = _dilated_latent_mask(m_roi, downsample=16)
        clean_roi = clean_full.crop(roi_bbox)
        dmg_roi = dmg_full.crop(roi_bbox)

        dmg_full_int = invert_image(dmg_full)
        dmg_roi_int = invert_image(dmg_roi)

        if dtype == "character":
            full_annos = [(b["x1"], b["y1"], b["x2"], b["y2"], b["char"]) for b in boxes]
            roi_annos = [(b["x1"] - rx1, b["y1"] - ry1, b["x2"] - rx1, b["y2"] - ry1, b["char"]) for b in boxes]
            cond_full = invert_image(renderer.create_comparison_image(dmg_full_int, full_annos))
            cond_roi = invert_image(renderer.create_comparison_image(dmg_roi_int, roi_annos))
            caption = f"修复破损字符：{'、'.join(b['char'] for b in boxes)}"
        else:
            cond_full = invert_image(_blue_box_condition(dmg_full_int, m_full))
            cond_roi = invert_image(_blue_box_condition(dmg_roi_int, m_roi))
            caption = "修复破损背景底纹，延续周围颗粒与明暗，不生成文字笔画。"

        global_ctx = dmg_full.resize((384, int(round(384 * fh / fw / 16) * 16)), Image.Resampling.BICUBIC)

        clean_full_p = cdir / "clean_page.png"
        dmg_full_p = cdir / "damaged_page.png"
        clean_roi_p = cdir / "clean_roi.png"
        dmg_roi_p = cdir / "damaged_roi.png"
        m_full_p = cdir / "m_pixel_full.png"
        m_roi_p = cdir / "m_pixel.png"
        m_lat_p = cdir / "m_latent.png"
        cond_full_p = cdir / "condition_full.png"
        cond_roi_p = cdir / "condition_roi.png"
        gctx_p = cdir / "global_context.png"

        clean_full.save(clean_full_p)
        dmg_full.save(dmg_full_p)
        clean_roi.save(clean_roi_p)
        dmg_roi.save(dmg_roi_p)
        m_full.save(m_full_p)
        m_roi.save(m_roi_p)
        m_latent.save(m_lat_p)
        cond_full.save(cond_full_p)
        cond_roi.save(cond_roi_p)
        global_ctx.save(gctx_p)

        manifest.append({
            "case_id": case_id,
            "source_id": Path(args.image).stem,
            "clean_image": str(clean_full_p),
            "damaged_image": str(dmg_full_p),
            "clean_roi": str(clean_roi_p),
            "damaged_roi": str(dmg_roi_p),
            "roi_bbox": roi_bbox,
            "m_pixel_full": str(m_full_p),
            "m_pixel": str(m_roi_p),
            "m_latent": str(m_lat_p),
            "condition_full": str(cond_full_p),
            "condition_image": str(cond_roi_p),
            "damage_type": dtype,
            "damage_scale": scale,
            "mask_pixels": int((np.asarray(m_roi) > 0).sum()),
            "caption": caption,
            "global_context": str(gctx_p),
            "relief": None,
            "depth": None,
            "normal": None,
            "trace_stroke": None,
            "validity": None,
            "confidence": None,
        })

    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built 36h manifest with {len(manifest)} cases -> {out_root / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
