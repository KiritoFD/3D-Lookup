"""Shared binary edit contract: one means ink, zero means paper."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def ink_array(image):
    value = np.asarray(image)
    if value.dtype == np.bool_:
        return value.astype(np.float32)
    if value.min() < 0 or value.max() > 255:
        raise ValueError("Expected ink intensities in [0,1] or [0,255]")
    return value.astype(np.float32) / (255 if value.max() > 1 else 1)


def apply_edit(ink, remove, add, allow_remove, allow_add, protect, unknown,
               remove_threshold=0.9, add_threshold=0.9):
    source = ink_array(ink) >= 0.5
    remove_mask = (remove >= remove_threshold) & allow_remove & ~protect & ~unknown & source
    add_mask = (add >= add_threshold) & allow_add & ~unknown & ~source
    output = (source & ~remove_mask) | add_mask
    return output, remove_mask, add_mask


def fields(binary, raw, std, red, arm):
    binary = binary.astype(np.float32)
    gradient = np.clip(np.hypot(cv2.Sobel(binary, cv2.CV_32F, 1, 0),
                                cv2.Sobel(binary, cv2.CV_32F, 0, 1)), 0, 1)
    zero = np.zeros_like(binary)
    has_raw = arm in ("A2", "A3", "A4")
    return np.stack((binary, cv2.blur(binary, (7, 7)), gradient,
                     raw if has_raw else zero, np.ones_like(binary) if has_raw else zero,
                     std if arm != "A0" else zero, red if has_raw else zero)).astype(np.float32)


def candidate_masks(binary, raw):
    """Inference-only proposals. Never consume a clean target or label mask."""
    ink = binary.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    small = np.zeros(count, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] <= 700
    # Include thin protrusions; this is a proposal, not permission to erase them.
    core = cv2.erode(ink, np.ones((3, 3), np.uint8))
    thin = (ink > 0) & (cv2.dilate(core, np.ones((3, 3), np.uint8)) == 0)
    remove = small[labels] | thin
    nearby = cv2.dilate(ink, np.ones((9, 9), np.uint8)) > 0
    add = nearby & (raw >= 0.12) & ~binary.astype(bool)
    return remove, add


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
