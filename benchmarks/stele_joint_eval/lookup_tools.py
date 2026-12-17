"""Local 2D/3D ROI lookup tools and classical-CV slot locator for 3D-Lookup."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def img_to_b64_part(img: Image.Image) -> dict:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def _clamp_bbox(bbox: list[int], w: int, h: int, pad: int = 8) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = [int(v) for v in bbox]
    return (
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(w, x1 + pad),
        min(h, y1 + pad),
    )


def inspect_2d(stele_dir: Path, bbox: list[int], min_side: int = 168) -> tuple[Image.Image, dict]:
    """Return high-res 2D rubbing crop for `bbox` with exact coordinate transform."""
    img = Image.open(stele_dir / "ortho_2d.png").convert("RGB")
    box = _clamp_bbox(bbox, img.width, img.height, pad=10)
    crop = img.crop(box)
    if min(crop.size) < min_side:
        scale = min_side / max(1, min(crop.size))
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.BICUBIC)
    return crop, {"source_bbox": list(box), "crop_size": list(crop.size)}


def inspect_column(stele_dir: Path, slot_boxes: list[dict], rows: int, col_rtl: int) -> tuple[Image.Image, list[dict]]:
    """Crop a single RTL vertical column (`col_rtl`) for high-res column reading."""
    start = col_rtl * rows
    col_slots = slot_boxes[start : start + rows]
    img = Image.open(stele_dir / "ortho_2d.png").convert("RGB")
    if not col_slots:
        return img, []
    xs0 = min(s["bbox"][0] for s in col_slots)
    ys0 = min(s["bbox"][1] for s in col_slots)
    xs1 = max(s["bbox"][2] for s in col_slots)
    ys1 = max(s["bbox"][3] for s in col_slots)
    box = _clamp_bbox([xs0, ys0, xs1, ys1], img.width, img.height, pad=12)
    crop = img.crop(box)
    if crop.width < 160:
        scale = 160 / max(1, crop.width)
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.BICUBIC)
    return crop, col_slots


def inspect_3d(stele_dir: Path, bbox: list[int], mode: str = "all", min_side: int = 168) -> list[Image.Image]:
    """Return aligned 3D depth/normal/oblique crops for `bbox`."""
    files = {
        "depth": ["depth_3d.png"],
        "normal": ["normal_3d.png"],
        "oblique": ["oblique_3d.png"],
        "all": ["depth_3d.png", "normal_3d.png", "oblique_3d.png"],
    }.get(mode, ["depth_3d.png", "normal_3d.png", "oblique_3d.png"])
    crops = []
    for fname in files:
        im = Image.open(stele_dir / fname).convert("RGB")
        box = _clamp_bbox(bbox, im.width, im.height, pad=10)
        c = im.crop(box)
        if min(c.size) < min_side:
            scale = min_side / max(1, min(c.size))
            c = c.resize((round(c.width * scale), round(c.height * scale)), Image.Resampling.BICUBIC)
        crops.append(c)
    return crops


def inspect_stroke(stele_dir: Path, bbox: list[int], min_side: int = 168) -> Image.Image:
    """Enhance local contrast and Sobel groove edges for residual stroke inspection."""
    im = Image.open(stele_dir / "oblique_3d.png").convert("L")
    box = _clamp_bbox(bbox, im.width, im.height, pad=10)
    crop = im.crop(box)
    if min(crop.size) < min_side:
        scale = min_side / max(1, min(crop.size))
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.BICUBIC)
    enhanced = ImageOps.autocontrast(crop, cutoff=2)
    arr = np.asarray(enhanced, dtype=np.float32)
    gy, gx = np.gradient(arr)
    edge = np.clip(np.hypot(gx, gy) * 2.0, 0, 255).astype(np.uint8)
    rgb = np.stack([arr.astype(np.uint8), enhanced, edge], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def _find_segments(profile: np.ndarray, min_len: int = 14) -> list[tuple[int, int]]:
    thresh = float(profile.mean() + 0.15 * profile.std())
    active = profile > thresh
    segs: list[tuple[int, int]] = []
    in_seg = False
    start = 0
    for idx, val in enumerate(active):
        if val and not in_seg:
            start = idx
            in_seg = True
        elif not val and in_seg:
            if idx - start >= min_len:
                segs.append((start, idx))
            in_seg = False
    if in_seg and len(active) - start >= min_len:
        segs.append((start, len(active)))
    return segs


def locate_slots(ortho_img: Image.Image) -> list[dict]:
    """Automatically detect RTL vertical character slot bboxes via projection profiles."""
    arr = np.asarray(ortho_img.convert("L"), dtype=np.float32)
    H, W = arr.shape
    col_segs = _find_segments(arr.mean(axis=0), min_len=max(16, W // 20))
    if not col_segs:
        # Fallback uniform 4x6 grid
        cols, rows = 4, 6
        col_segs = [(int((0.08 + j * 0.84 / cols) * W), int((0.08 + (j + 1) * 0.84 / cols) * W)) for j in range(cols)]
    slots = []
    for x0, x1 in reversed(col_segs):
        row_segs = _find_segments(arr[:, x0:x1].mean(axis=1), min_len=max(16, H // 24))
        if not row_segs:
            rows = 6
            row_segs = [(int((0.07 + i * 0.86 / rows) * H), int((0.07 + (i + 1) * 0.86 / rows) * H)) for i in range(rows)]
        for y0, y1 in row_segs:
            slots.append({"slot_id": len(slots), "bbox": [int(x0), int(y0), int(x1), int(y1)]})
    return slots
