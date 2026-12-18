"""Full AR post-processing mask protection strategies (M0-M4) and image quality metrics."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter


def _binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    im = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    k = max(3, radius * 2 + 1)
    if k % 2 == 0:
        k += 1
    return np.asarray(im.filter(ImageFilter.MaxFilter(k)), dtype=np.uint8) > 127


def _feather_mask(binary: np.ndarray, feather: int) -> Image.Image:
    im = Image.fromarray((binary.astype(np.uint8) * 255), mode="L")
    if feather <= 0:
        return im
    allowed = Image.fromarray((_binary_dilate(binary, feather).astype(np.uint8) * 255), mode="L")
    blurred = im.filter(ImageFilter.GaussianBlur(radius=max(1.0, feather / 2.0)))
    return ImageChops.multiply(blurred, allowed)


def boxes_mask(
    image_size: tuple[int, int],
    boxes_px: Iterable[Iterable[int]],
    *,
    border: int = 0,
) -> np.ndarray:
    w, h = image_size
    im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(im)
    for box in boxes_px:
        x0, y0, x1, y1 = [int(v) for v in box[:4]]
        bx0 = max(0, x0 - border)
        by0 = max(0, y0 - border)
        bx1 = min(w - 1, x1 + border)
        by1 = min(h - 1, y1 + border)
        if bx1 > bx0 and by1 > by0:
            dr.rectangle((bx0, by0, bx1, by1), fill=255)
    return np.asarray(im, dtype=np.uint8) > 127


def estimate_background_damage_mask(
    source_rgb: Image.Image,
    dgl_mask: Image.Image | None = None,
    *,
    spall_percentile: float = 82.0,
    min_stone_margin: int = 8,
) -> np.ndarray:
    """Detect severely spalled/smeared background inside the rubbing region.

    Works on external dark-stone/white-ink rubbings without touching white outer
    scan margins. Unions DGL draft mask (when provided) with high-brightness
    noisy/spalled patches that are not clean crisp isolated strokes.
    """
    gray = np.asarray(source_rgb.convert("L"), dtype=np.float32)
    h, w = gray.shape

    # Identify rubbing interior (exclude outer white scan margin).
    non_margin = gray < 235.0
    # Erode slightly to avoid scanning border artifacts.
    if non_margin.any():
        # Approximate interior via max filter on inverted margin.
        inv_im = Image.fromarray(((~non_margin).astype(np.uint8) * 255), mode="L")
        dil_margin = np.asarray(inv_im.filter(ImageFilter.MaxFilter(min_stone_margin * 2 + 1)), dtype=np.uint8) > 127
        # Keep interior pixels that are not directly connected to outer border via pure margin.
        interior = ~dil_margin
        if interior.sum() < 0.2 * h * w:
            interior = non_margin
    else:
        interior = np.ones((h, w), dtype=bool)

    # Local mean (box blur 25px) catches broad pale/smeared/spalled patches, not crisp thin strokes.
    g_im = Image.fromarray(gray.astype(np.uint8), mode="L")
    local_mean = np.asarray(g_im.filter(ImageFilter.BoxBlur(12)), dtype=np.float32)
    stone_vals = local_mean[interior]
    thresh = float(np.percentile(stone_vals, spall_percentile)) if stone_vals.size else 180.0
    thresh = max(115.0, min(205.0, thresh))
    spall = interior & (local_mean >= thresh)

    if dgl_mask is not None:
        dm = dgl_mask.convert("L")
        if dm.size != (w, h):
            dm = dm.resize((w, h), Image.Resampling.NEAREST)
        dm_arr = np.asarray(dm, dtype=np.uint8) > 127
        spall = spall | dm_arr

    return _binary_dilate(spall, 4)


def estimate_intact_stroke_mask(
    source_rgb: Image.Image,
    char_boxes_px: Iterable[Iterable[int]],
) -> np.ndarray:
    """Identify crisp intact ink strokes strictly outside character repair boxes."""
    w, h = source_rgb.size
    gray = np.asarray(source_rgb.convert("L"), dtype=np.float32)
    # In dark-stone/white-ink rubbings, intact strokes are high local brightness over dark stone.
    g_im = Image.fromarray(gray.astype(np.uint8), mode="L")
    local_bg = np.asarray(g_im.filter(ImageFilter.BoxBlur(10)), dtype=np.float32)
    bright_stroke = (gray >= 145.0) & ((gray - local_bg) >= 35.0)
    # Exclude character repair boxes so strokes inside damaged targets can be regenerated freely.
    in_char_box = boxes_mask((w, h), char_boxes_px, border=1)
    # Also exclude outer white scan border (local_bg very bright everywhere).
    not_margin = local_bg < 210.0
    return bright_stroke & (~in_char_box) & not_margin


def apply_mask_protection(
    source_rgb: Image.Image,
    generated_rgb: Image.Image,
    char_boxes_px: Iterable[Iterable[int]],
    strategy: str,
    *,
    dgl_mask: Image.Image | None = None,
    border: int = 2,
    feather: int = 6,
) -> tuple[Image.Image, Image.Image | None]:
    """Apply Full AR mask protection strategy M0..M4.

    Returns (composited_rgb, edit_mask_L_or_None).
    """
    src = source_rgb.convert("RGB")
    gen = generated_rgb.convert("RGB")
    if gen.size != src.size:
        gen = gen.resize(src.size, Image.Resampling.LANCZOS)
    boxes = [list(b[:4]) for b in char_boxes_px]

    if strategy == "M0":
        return gen, None
    if strategy == "M1":
        binary = boxes_mask(src.size, boxes, border=0)
        mask_l = Image.fromarray((binary.astype(np.uint8) * 255), mode="L")
        return Image.composite(gen, src, mask_l), mask_l
    if strategy == "M2":
        binary = boxes_mask(src.size, boxes, border=border)
        mask_l = _feather_mask(binary, feather)
        return Image.composite(gen, src, mask_l), mask_l
    if strategy == "M3":
        char_bin = boxes_mask(src.size, boxes, border=border)
        bg_bin = estimate_background_damage_mask(src, dgl_mask=dgl_mask)
        combined = char_bin | bg_bin
        mask_l = _feather_mask(combined, feather)
        return Image.composite(gen, src, mask_l), mask_l
    if strategy == "M4":
        char_bin = boxes_mask(src.size, boxes, border=border)
        bg_bin = estimate_background_damage_mask(src, dgl_mask=dgl_mask)
        intact_strokes = estimate_intact_stroke_mask(src, boxes)
        # Keep intact strokes protected even inside broad background-damage zones.
        combined = (char_bin | bg_bin) & (~intact_strokes)
        mask_l = _feather_mask(combined, feather)
        return Image.composite(gen, src, mask_l), mask_l
    raise ValueError(f"Unknown mask protection strategy: {strategy!r}; expected M0..M4")


def _ssim_simple(a: np.ndarray, b: np.ndarray) -> float:
    """Global luminance SSIM over two [H, W] float32 arrays in [0, 255]."""
    if a.size == 0 or b.size == 0:
        return 0.0
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_a = float(a.mean())
    mu_b = float(b.mean())
    var_a = float(a.var())
    var_b = float(b.var())
    cov = float(((a - mu_a) * (b - mu_b)).mean())
    denom = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / denom) if denom > 0 else 1.0


def compute_image_metrics(
    pred_rgb: Image.Image,
    before_rgb: Image.Image,
    *,
    edit_mask_l: Image.Image | None = None,
    clean_rgb: Image.Image | None = None,
    damage_mask_l: Image.Image | None = None,
    stroke_mask_l: Image.Image | None = None,
    char_boxes_px: Iterable[Iterable[int]] | None = None,
) -> dict:
    p = np.asarray(pred_rgb.convert("RGB"), dtype=np.float32)
    b = np.asarray(before_rgb.resize(pred_rgb.size, Image.Resampling.LANCZOS).convert("RGB"), dtype=np.float32)
    diff_b = np.any(p != b, axis=2)
    out = {
        "changed_pixels_vs_before": int(diff_b.sum()),
        "changed_ratio_vs_before": round(float(diff_b.mean()), 4),
    }
    if edit_mask_l is not None:
        em = np.asarray(edit_mask_l.convert("L").resize(pred_rgb.size, Image.Resampling.NEAREST)) > 0
        out["edit_mask_pixels"] = int(em.sum())
        out["edit_mask_ratio"] = round(float(em.mean()), 4)
        out["changed_outside_edit_mask"] = int((diff_b & (~em)).sum())

    if char_boxes_px is not None:
        intact_s = estimate_intact_stroke_mask(before_rgb.resize(pred_rgb.size, Image.Resampling.LANCZOS), char_boxes_px)
        if intact_s.any():
            out["intact_stroke_mae_vs_before"] = round(float(np.mean(np.abs(p[intact_s] - b[intact_s]))), 3)

    if clean_rgb is not None:
        c = np.asarray(clean_rgb.resize(pred_rgb.size, Image.Resampling.LANCZOS).convert("RGB"), dtype=np.float32)
        if damage_mask_l is not None:
            dm = np.asarray(damage_mask_l.convert("L").resize(pred_rgb.size, Image.Resampling.NEAREST)) > 127
        else:
            dm = np.ones(p.shape[:2], dtype=bool)
        if dm.any():
            mse = float(np.mean((p[dm] - c[dm]) ** 2))
            psnr = 20.0 * np.log10(255.0 / max(1e-4, np.sqrt(mse))) if mse > 0 else 60.0
            out["dmg_psnr"] = round(float(psnr), 2)
            # Grayscale SSIM on bounding box of damage mask
            ys, xs = np.where(dm)
            p_g = p[ys.min():ys.max() + 1, xs.min():xs.max() + 1].mean(axis=2)
            c_g = c[ys.min():ys.max() + 1, xs.min():xs.max() + 1].mean(axis=2)
            out["dmg_ssim"] = round(_ssim_simple(p_g, c_g), 4)
        if (~dm).any():
            out["outside_mae_vs_clean"] = round(float(np.mean(np.abs(p[~dm] - c[~dm]))), 3)
        if stroke_mask_l is not None:
            sm = np.asarray(stroke_mask_l.convert("L").resize(pred_rgb.size, Image.Resampling.NEAREST)) > 127
            keep_s = sm & (~dm)
            if keep_s.any():
                out["stroke_pres_mae_vs_clean"] = round(float(np.mean(np.abs(p[keep_s] - c[keep_s]))), 3)
    return out
