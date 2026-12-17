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


def _profile_segments(profile: np.ndarray, min_len: int, min_height: float) -> list[tuple[int, int]]:
    active = profile >= min_height
    segs: list[tuple[int, int]] = []
    start = None
    for idx, val in enumerate(active):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            if idx - start >= min_len:
                segs.append((start, idx))
            start = None
    if start is not None and len(active) - start >= min_len:
        segs.append((start, len(active)))
    return segs


def _fit_lattice(centers: list[float], profile: np.ndarray) -> tuple[list[float], float]:
    """Fit one regular pitch/phase to segment centers and complete missing cells."""
    if len(centers) < 2:
        return centers, 0.0
    ordered = sorted(centers)
    diffs = [round(b - a) for a, b in zip(ordered, ordered[1:]) if b - a >= 20]
    if not diffs:
        return ordered, 0.0
    candidates = set(diffs)
    for diff in list(diffs):
        for divisor in (2, 3):
            if diff // divisor >= 30:
                candidates.add(diff // divisor)
    ink = np.flatnonzero(profile > 0)
    ink_min, ink_max = float(ink[0]), float(ink[-1])

    scored = []
    for candidate in candidates:
        residues = np.array([(c % candidate) for c in ordered])
        candidate_best = (float("inf"), 0.0)
        for phase in residues:
            shifted = (residues - phase + candidate / 2) % candidate - candidate / 2
            indices = np.rint((np.array(ordered) - phase) / candidate).astype(int)
            coverage = len(set(indices.tolist())) / max(1, int(indices.max() - indices.min() + 1))
            positions = np.arange(len(profile))
            boundary_distance = np.abs((positions - phase + candidate / 2) % candidate - candidate / 2)
            boundary_fraction = float(profile[boundary_distance <= 3].sum() / max(1.0, profile.sum()))
            value = float(
                np.median(np.abs(shifted))
                + 0.25 * np.mean(np.abs(shifted))
                + candidate * (1.0 - coverage)
                + candidate * boundary_fraction * 1.5
            )
            if value < candidate_best[0]:
                candidate_best = (value, float(phase))
        scored.append((candidate_best[0], float(candidate), candidate_best[1]))
    _, pitch, phase = min(scored, key=lambda item: (item[0], -item[1]))

    by_index: dict[int, float] = {}
    for center in ordered:
        index = int(round((center - phase) / pitch))
        lattice_center = phase + index * pitch
        if index not in by_index or abs(center - lattice_center) < abs(by_index[index] - lattice_center):
            by_index[index] = lattice_center
    if not by_index:
        return ordered, pitch
    lo, hi = min(by_index), max(by_index)
    while phase + (lo - 1) * pitch >= ink_min + pitch * 0.25:
        lo -= 1
    while phase + (hi + 1) * pitch <= ink_max - pitch * 0.25:
        hi += 1
    return [phase + index * pitch for index in range(lo, hi + 1)], pitch


def _grid_axis(profile: np.ndarray, min_pitch: int, min_span: int) -> tuple[list[float], float]:
    """Estimate regular slot centers from a smoothed ink projection profile."""
    if len(profile) == 0 or float(profile.max()) <= 0:
        return [], 0.0
    smoothed = np.convolve(profile, np.ones(5) / 5.0, mode="same")
    threshold = max(4.0, 0.22 * float(smoothed.max()))
    segments = _profile_segments(smoothed, min_len=max(10, min_pitch // 3), min_height=threshold)
    if not segments:
        return [], 0.0
    centers = [(start + end - 1) / 2.0 for start, end in segments]
    return _fit_lattice(centers, profile)


def locate_slots(ortho_img: Image.Image) -> list[dict]:
    """Detect a regular RTL character grid without relying on metadata boxes.

    Glyph ink is separated between slots, while an erased slot may contribute
    no ink. Column and row pitches are therefore estimated from the repeated
    ink-segment spacing and missing positions are completed on that lattice.
    """
    gray = np.asarray(ortho_img.convert("L"), dtype=np.float32)
    height, width = gray.shape
    median = float(np.median(gray))
    bright = float(np.percentile(gray, 99.5))
    threshold = median + 0.45 * max(1.0, bright - median)
    foreground = (gray >= threshold).astype(np.float32)
    if float(foreground.sum()) < 20:
        foreground = (gray <= max(8.0, float(np.percentile(gray, 5)))).astype(np.float32)

    col_centers, pitch_x = _grid_axis(foreground.sum(axis=0), min_pitch=max(36, width // 10), min_span=20)
    row_centers, pitch_y = _grid_axis(foreground.sum(axis=1), min_pitch=max(36, height // 12), min_span=20)
    if not col_centers or not row_centers or pitch_x <= 0 or pitch_y <= 0:
        cols, rows = 4, 6
        col_centers = [width * (0.08 + (j + 0.5) * 0.84 / cols) for j in range(cols)]
        row_centers = [height * (0.07 + (i + 0.5) * 0.86 / rows) for i in range(rows)]
        pitch_x, pitch_y = width * 0.84 / cols, height * 0.86 / rows

    slots: list[dict] = []
    for cx in reversed(col_centers):
        x0 = int(max(0, round(cx - pitch_x / 2)))
        x1 = int(min(width, round(cx + pitch_x / 2)))
        for cy in row_centers:
            y0 = int(max(0, round(cy - pitch_y / 2)))
            y1 = int(min(height, round(cy + pitch_y / 2)))
            if x1 > x0 and y1 > y0:
                slots.append({"slot_id": len(slots), "bbox": [x0, y0, x1, y1]})
    return slots
