"""Deterministic image-enhancement tools for the rubbing agent harness.

All tools keep the same geometry and return RGB PIL images so they are drop-in
replacements for the crop passed to the VLM. No model weights are involved.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


def autocontrast(img: Image.Image, cutoff: float = 1.0) -> Image.Image:
    return ImageOps.autocontrast(img.convert("L"), cutoff=cutoff).convert("RGB")


def gamma(img: Image.Image, value: float = 0.65, gain: float = 1.0) -> Image.Image:
    arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    out = np.clip((arr ** value) * gain, 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8)).convert("RGB")


def local_contrast(img: Image.Image, radius: int = 9, amount: float = 1.4) -> Image.Image:
    """Two-scale local contrast enhancement (large + medium neighborhood)."""
    base = autocontrast(img).convert("L")
    arr = np.asarray(base, dtype=np.float32)
    blur1 = np.asarray(base.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)
    blur2 = np.asarray(base.filter(ImageFilter.GaussianBlur(radius=max(2, radius // 3))), dtype=np.float32)
    out = arr + amount * (arr - blur1) + 0.5 * amount * (arr - blur2)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out).convert("RGB")


def unsharp(img: Image.Image, radius: int = 2, percent: int = 180, threshold: int = 2) -> Image.Image:
    base = autocontrast(img).convert("L")
    return base.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold)).convert("RGB")


def adaptive_binarize(img: Image.Image, block: int = 31, offset: int = 12) -> Image.Image:
    """Local mean threshold; block ~= character stroke neighborhood size."""
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = arr.shape
    r = max(3, block // 2)
    pad = np.pad(arr, r, mode="reflect")
    ii = pad.cumsum(0).cumsum(1)
    ii = np.pad(ii, ((1, 0), (1, 0)), mode="constant")
    y0 = np.arange(h)
    y1 = y0 + 2 * r + 1
    x0 = np.arange(w)
    x1 = x0 + 2 * r + 1
    # integral-image box mean for every pixel
    s = ii[y1[:, None], x1[None, :]] - ii[y0[:, None], x1[None, :]] - ii[y1[:, None], x0[None, :]] + ii[y0[:, None], x0[None, :]]
    mean = s / float((2 * r + 1) ** 2)
    mask = (arr > mean + offset).astype(np.uint8) * 255
    return Image.fromarray(mask).convert("RGB")


def stroke_edge(img: Image.Image, low: int = 12, high: int = 60) -> Image.Image:
    """Overlay Sobel contour edges in red on an autocontrast grayscale base."""
    base = autocontrast(img).convert("L")
    arr = np.asarray(base, dtype=np.float32)
    gy, gx = np.gradient(arr)
    edge = np.clip(np.hypot(gx, gy), 0, 70)
    edge = np.where(edge > low, np.clip((edge - low) * 255.0 / max(1, high - low), 0, 255), 0)
    rgb = np.stack([edge, np.zeros_like(edge), np.zeros_like(edge)], axis=-1).astype(np.uint8)
    base_rgb = np.stack([arr.astype(np.uint8)] * 3, axis=-1)
    out = np.maximum(base_rgb, rgb)
    return Image.fromarray(out).convert("RGB")


def panel_2x2(img: Image.Image) -> Image.Image:
    """2x2 enhancement montage for one crop: raw / local / gamma / edge."""
    tiles = [img.convert("RGB"), local_contrast(img), gamma(img), stroke_edge(img)]
    w, h = tiles[0].size
    canvas = Image.new("RGB", (2 * w + 6, 2 * h + 6), "white")
    positions = [(0, 0), (w + 6, 0), (0, h + 6), (w + 6, h + 6)]
    for im, (x, y) in zip(tiles, positions):
        canvas.paste(im, (x, y))
    return canvas


TOOLS = {
    "raw": lambda im: im.convert("RGB"),
    "autocontrast": autocontrast,
    "gamma": gamma,
    "local_contrast": local_contrast,
    "unsharp": unsharp,
    "adaptive": adaptive_binarize,
    "edge": stroke_edge,
    "panel": panel_2x2,
}


def enhance(img: Image.Image, name: str) -> Image.Image:
    if name not in TOOLS:
        raise ValueError(f"unknown image tool: {name}")
    return TOOLS[name](img)
