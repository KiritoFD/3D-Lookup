"""Exact paired local losses and real-scan texture transplants, never clean raw hints."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize

def paste_shape(shape, size, center, canvas_shape):
    shape = cv2.resize(shape.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    yy, xx = np.where(shape)
    if not len(xx):
        yy, xx = np.array([size[1] // 2]), np.array([size[0] // 2])
    anchor = len(xx) // 2
    x0, y0 = center[1] - xx[anchor], center[0] - yy[anchor]
    yy, xx = yy + y0, xx + x0
    valid = (yy >= 0) & (xx >= 0) & (yy < canvas_shape[0]) & (xx < canvas_shape[1])
    result = np.zeros(canvas_shape, bool)
    result[yy[valid], xx[valid]] = True
    return result


def degrade(target, rng, kind, shapes, paper):
    target = target.astype(bool)
    texture = cv2.resize(paper.astype(np.float32), (target.shape[1], target.shape[0]))
    texture = np.clip(texture - np.median(texture), -0.15, 0.15)
    raw = np.clip(target * rng.uniform(0.78, 0.98) + texture * rng.uniform(0.1, 0.5), 0, 1).astype(np.float32)
    binary = target.copy()
    unknown = np.zeros_like(raw)
    if kind == "identity":
        return binary, raw, unknown, kind
    if kind == "mixed":
        foreign, foreign_raw, _, _ = degrade(target, rng, "transplant", shapes, paper)
        gap, gap_raw, gap_unknown, _ = degrade(target, rng, "skeleton_gap", shapes, paper)
        mixed = gap.copy()
        mixed[foreign & ~target] = True
        return mixed, np.maximum(foreign_raw, gap_raw), gap_unknown, kind
    shape = shapes[int(rng.integers(len(shapes)))]
    if kind in ("transplant", "contact", "stone"):
        if kind == "stone":
            coords = None
        else:
            coords = np.argwhere(target) if kind == "contact" else None
        for _ in range(int(rng.integers(1, 5))):
            center = coords[int(rng.integers(len(coords)))] if coords is not None else rng.integers(24, 232, 2)
            side = int(rng.integers(3, 22))
            patch = paste_shape(shape, (side, side), center, target.shape)
            binary |= patch
            raw[patch] = rng.uniform(0.65, 1)
        return binary, raw, unknown, kind
    skeleton = skeletonize(target)
    if kind == "junction":
        neighbours = cv2.filter2D(skeleton.astype(np.uint8), -1, np.ones((3, 3), np.uint8))
        choices = np.argwhere(skeleton & (neighbours >= 5))
        if not len(choices):
            kind = "skeleton_gap"
            choices = np.argwhere(skeleton)
    elif kind == "erosion":
        choices = np.argwhere(target & ~cv2.erode(target.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
    else:
        choices = np.argwhere(skeleton)
    if not len(choices):
        raise ValueError("A nonempty synthetic target with a skeleton is required")
    center = choices[int(rng.integers(len(choices)))]
    size = (int(rng.integers(8, 28)), int(rng.integers(5, 18)))
    if kind == "segment":
        size = (int(rng.integers(24, 48)), int(rng.integers(12, 28)))
    patch = paste_shape(shape, size, center, target.shape) & target
    if kind == "erosion":
        patch &= ~cv2.erode(target.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    assert patch.any(), "Local degradation must change known ink"
    raw[patch] = rng.uniform(0.15, 0.44) if kind == "fade" else 0
    binary[patch] = False
    if kind != "fade":
        unknown[patch] = 1  # Known synthetic target, but no observed original ink.
    return binary, raw, unknown, kind


def mine_background_shapes(arrays):
    """Observed scan texture outside a generous ink halo; unverified until labelled."""
    far = cv2.dilate(arrays["binary"].astype(np.uint8), np.ones((21, 21), np.uint8)) == 0
    grain = ((arrays["raw"] > 0.12) & far).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grain, 8)
    result = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if 3 <= area <= 300 and max(w, h) <= 40:
            patch = (labels[y:y + h, x:x + w] == label).astype(np.uint8)
            result.append(cv2.resize(patch, (32, 32), interpolation=cv2.INTER_NEAREST))
    return result
