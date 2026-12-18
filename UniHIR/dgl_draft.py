"""Utilities for extracting and consuming UniHIR DGL Draft damage localization."""

from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter


def extract_dgl_blue_heatmap(
    draft_img: Image.Image,
    source_internal_img: Image.Image | None = None,
    *,
    target_size: tuple[int, int] | None = None,
    blue_threshold: float = 18.0,
) -> tuple[np.ndarray, Image.Image]:
    """Extract continuous blue-mask heatmap and binary L mask from a DGL draft image.

    DGL draft images are in UniHIR's internal polarity (white paper, dark ink)
    with semi-transparent blue highlights over suspected damaged regions.
    """
    draft_rgb = draft_img.convert("RGB")
    arr = np.asarray(draft_rgb, dtype=np.float32)
    raw_blue = arr[:, :, 2] - np.maximum(arr[:, :, 0], arr[:, :, 1])

    if source_internal_img is not None:
        src_rgb = source_internal_img.convert("RGB")
        if src_rgb.size != draft_rgb.size:
            src_rgb = src_rgb.resize(draft_rgb.size, Image.Resampling.BILINEAR)
        src_arr = np.asarray(src_rgb, dtype=np.float32)
        src_blue = src_arr[:, :, 2] - np.maximum(src_arr[:, :, 0], src_arr[:, :, 1])
        blue_map = np.maximum(0.0, raw_blue - np.maximum(0.0, src_blue))
    else:
        baseline = max(0.0, float(np.median(raw_blue)))
        blue_map = np.maximum(0.0, raw_blue - baseline)

    if target_size is not None and target_size != draft_rgb.size:
        w, h = target_size
        blue_img = Image.fromarray(blue_map, mode="F").resize((w, h), Image.Resampling.BILINEAR)
        blue_map = np.asarray(blue_img, dtype=np.float32)

    binary = (blue_map >= float(blue_threshold)).astype(np.uint8) * 255
    return blue_map, Image.fromarray(binary, mode="L")


def _connected_components_fallback(binary: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    h, w = binary.shape
    visited = np.zeros((h, w), dtype=bool)
    comps: list[tuple[int, int, int, int, int]] = []
    ys, xs = np.where(binary > 0)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        min_x = max_x = sx
        min_y = max_y = sy
        area = 0
        while q:
            y, x = q.popleft()
            area += 1
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and binary[ny, nx] > 0:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        comps.append((min_x, min_y, max_x + 1, max_y + 1, area))
    return comps


def extract_dgl_draft_boxes(
    draft_mask: Image.Image,
    *,
    blue_map: np.ndarray | None = None,
    min_area: int = 120,
    pad: int = 2,
) -> list[dict]:
    """Extract bounding boxes for connected damaged regions from a binary DGL mask."""
    mask_l = draft_mask.convert("L")
    w, h = mask_l.size
    binary = (np.asarray(mask_l, dtype=np.uint8) > 127).astype(np.uint8)
    raw_comps: list[tuple[int, int, int, int, int]] = []
    try:
        import cv2  # type: ignore

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for idx in range(1, num_labels):
            x, y, bw, bh, area = [int(v) for v in stats[idx]]
            raw_comps.append((x, y, x + bw, y + bh, area))
    except Exception:
        raw_comps = _connected_components_fallback(binary)

    out: list[dict] = []
    for x0, y0, x1, y1, area in raw_comps:
        if area < min_area:
            continue
        px0 = max(0, x0 - pad)
        py0 = max(0, y0 - pad)
        px1 = min(w, x1 + pad)
        py1 = min(h, y1 + pad)
        entry = {
            "bbox_px": [px0, py0, px1, py1],
            "area": int(area),
        }
        if blue_map is not None and blue_map.shape == (h, w):
            patch = blue_map[py0:py1, px0:px1]
            entry["mean_blue"] = round(float(patch.mean()), 2)
            entry["peak_blue"] = round(float(patch.max()), 2)
        out.append(entry)

    # Reading-order sort: right-to-left columns, top-to-bottom within column.
    out.sort(key=lambda d: (-((d["bbox_px"][0] + d["bbox_px"][2]) / 2.0), d["bbox_px"][1]))
    return out


def score_cells_with_dgl_draft(
    cells: list[dict],
    draft_img_or_mask: Image.Image,
    *,
    source_internal_img: Image.Image | None = None,
    image_size: tuple[int, int] | None = None,
    blue_threshold: float = 18.0,
    min_overlap: float = 0.06,
    min_mean_blue: float = 4.0,
    min_tight_side: int = 16,
) -> dict:
    """Attach DGL Draft damage priors (`dgl_draft`) onto physical grid cells."""
    if image_size is None:
        if source_internal_img is not None:
            image_size = source_internal_img.size
        elif cells:
            max_x = max(int(c["bbox_px"][2]) for c in cells)
            max_y = max(int(c["bbox_px"][3]) for c in cells)
            image_size = (max_x, max_y)
        else:
            image_size = draft_img_or_mask.size

    if draft_img_or_mask.mode == "L":
        mask_l = draft_img_or_mask
        if mask_l.size != image_size:
            mask_l = mask_l.resize(image_size, Image.Resampling.BILINEAR)
        mask_arr = np.asarray(mask_l, dtype=np.uint8) > 127
        blue_map = np.asarray(mask_l, dtype=np.float32) * (blue_threshold / 128.0)
    else:
        blue_map, mask_l = extract_dgl_blue_heatmap(
            draft_img_or_mask,
            source_internal_img=source_internal_img,
            target_size=image_size,
            blue_threshold=blue_threshold,
        )
        mask_arr = np.asarray(mask_l, dtype=np.uint8) > 127

    w, h = image_size
    damaged_count = 0
    for cell in cells:
        x0, y0, x1, y1 = [int(v) for v in cell["bbox_px"]]
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(w, x1), min(h, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            cell["dgl_draft"] = {
                "blue_fraction": 0.0,
                "blue_mean": 0.0,
                "blue_max": 0.0,
                "damaged": False,
                "tight_bbox_px": [x0, y0, x1, y1],
            }
            continue
        sub_mask = mask_arr[cy0:cy1, cx0:cx1]
        sub_blue = blue_map[cy0:cy1, cx0:cx1]
        blue_fraction = float(sub_mask.mean())
        blue_mean = float(sub_blue.mean())
        blue_max = float(sub_blue.max())
        damaged = bool(blue_fraction >= min_overlap or blue_mean >= min_mean_blue)
        tight_bbox = [cx0, cy0, cx1, cy1]
        if damaged and sub_mask.any():
            ys, xs = np.where(sub_mask)
            tx0 = max(cx0, cx0 + int(xs.min()) - 2)
            ty0 = max(cy0, cy0 + int(ys.min()) - 2)
            tx1 = min(cx1, cx0 + int(xs.max()) + 3)
            ty1 = min(cy1, cy0 + int(ys.max()) + 3)
            if (tx1 - tx0) >= min_tight_side and (ty1 - ty0) >= min_tight_side:
                tight_bbox = [tx0, ty0, tx1, ty1]
        if damaged:
            damaged_count += 1
        cell["dgl_draft"] = {
            "blue_fraction": round(blue_fraction, 4),
            "blue_mean": round(blue_mean, 2),
            "blue_max": round(blue_max, 2),
            "damaged": damaged,
            "tight_bbox_px": tight_bbox,
        }

    return {
        "image_size": list(image_size),
        "total_cells": len(cells),
        "damaged_cells": damaged_count,
        "mask_pixels": int(mask_arr.sum()),
    }


def build_boxes_edit_mask(
    image_size: tuple[int, int],
    boxes_px: Iterable[tuple[int, int, int, int] | list[int]],
    *,
    border: int = 2,
    feather: int = 6,
) -> Image.Image:
    """Build a feathered edit mask covering the union of pixel boxes."""
    width, height = image_size
    allowed = Image.new("L", (width, height), 0)
    core = Image.new("L", (width, height), 0)
    ad = ImageDraw.Draw(allowed)
    cd = ImageDraw.Draw(core)
    for box in boxes_px:
        x0, y0, x1, y1 = [int(v) for v in box]
        ad.rectangle(
            (
                max(0, x0 - border - feather),
                max(0, y0 - border - feather),
                min(width - 1, x1 + border + feather),
                min(height - 1, y1 + border + feather),
            ),
            fill=255,
        )
        cd.rectangle(
            (
                max(0, x0 - border),
                max(0, y0 - border),
                min(width - 1, x1 + border),
                min(height - 1, y1 + border),
            ),
            fill=255,
        )
    if not feather:
        return core
    blurred = core.filter(ImageFilter.GaussianBlur(radius=max(1, feather / 2)))
    return ImageChops.multiply(blurred, allowed)


def compose_with_edit_mask(
    source_internal: Image.Image,
    generated_internal: Image.Image,
    boxes_px: Iterable[tuple[int, int, int, int] | list[int]],
    *,
    border: int = 2,
    feather: int = 6,
) -> Image.Image:
    """Composite Full AR output back onto source only inside the box edit mask."""
    src = source_internal.convert("RGB")
    gen = generated_internal.convert("RGB")
    if gen.size != src.size:
        gen = gen.resize(src.size, Image.Resampling.LANCZOS)
    mask = build_boxes_edit_mask(src.size, boxes_px, border=border, feather=feather)
    return Image.composite(gen, src, mask)
