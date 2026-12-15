"""Round-3 paired degradations on exactly aligned cached arrays.

Every event returns the observed binary/raw pair plus the clean reference, so
remove GT = observed ink absent from the reference and add GT = reference ink
absent from the observation. Physical events degrade raw and binary together;
binary-only events keep raw evidence (the only legal clean-raw case).
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize

from corrupt import paste_shape

# Sampling weights follow the Round-3 plan: physical 30%, counterfactual 25%,
# fade/gap 25%, identity hard negatives 20%.
WEIGHTS = {
    "poll_detached": 0.12, "poll_contact": 0.12, "poll_stone": 0.06,
    "cf_background": 0.13, "cf_midstroke": 0.12,
    "bin_fade": 0.07, "bin_gap": 0.09, "phys_gap": 0.09,
    "identity": 0.20,
}
GAP_TIERS = {"s": (2, 4), "m": (5, 8), "l": (9, 16)}


def skeleton_path(skeleton, rng, steps):
    points = np.argwhere(skeleton)
    start = points[int(rng.integers(len(points)))]
    path = [tuple(start)]
    previous = None
    current = tuple(start)
    for _ in range(steps):
        candidates = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not dy and not dx:
                    continue
                y, x = current[0] + dy, current[1] + dx
                if 0 <= y < skeleton.shape[0] and 0 <= x < skeleton.shape[1] and skeleton[y, x] and (y, x) != previous:
                    candidates.append((y, x))
        if not candidates:
            break
        nxt = candidates[int(rng.integers(len(candidates)))]
        previous, current = current, nxt
        path.append(current)
    return path


def erase_path(target, path, radius):
    mask = np.zeros_like(target)
    for y, x in path:
        cv2.circle(mask.view(np.uint8), (x, y), radius, 1, -1)
    return (mask > 0) & target


def graft_fragments(arrays_list, rng, max_count=8):
    """Small stroke-shaped components from donor glyphs (counterfactual ink)."""
    fragments = []
    for arrays in arrays_list:
        ink = arrays["binary"].astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        for label in range(1, count):
            _, _, w, h, area = stats[label]
            if 20 <= area <= 600 and max(w, h) <= 48:
                fragment = (labels == label).astype(np.uint8)
                ys, xs = np.where(fragment)
                fragments.append(fragment[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
        if len(fragments) >= max_count:
            break
    return fragments


def degrade3(target, cached_raw, rng, kind, shapes, fragments):
    target = target.astype(bool)
    texture = cv2.resize(cached_raw.astype(np.float32), (target.shape[1], target.shape[0]))
    texture = np.clip(texture - np.median(texture), -0.15, 0.15)
    raw = np.clip(target * rng.uniform(0.8, 0.98) + texture * rng.uniform(0.1, 0.5), 0, 1).astype(np.float32)
    binary = target.copy()
    unknown = np.zeros_like(raw)
    tier = ""
    if kind == "identity":
        return binary, raw, unknown, kind, tier
    shape = shapes[int(rng.integers(len(shapes)))]
    if kind in ("poll_detached", "poll_contact", "poll_stone"):
        ink_points = np.argwhere(target)
        far_background = cv2.dilate(target.astype(np.uint8), np.ones((11, 11), np.uint8)) == 0
        bg_points = np.argwhere(far_background)
        for _ in range(int(rng.integers(1, 5))):
            if kind == "poll_contact":
                center = ink_points[int(rng.integers(len(ink_points)))]
            elif kind == "poll_detached" and len(bg_points):
                center = bg_points[int(rng.integers(len(bg_points)))]
            else:
                center = rng.integers(20, 236, 2)
            side = int(rng.integers(4, 24))
            patch = paste_shape(shape, (side, side), center, target.shape)
            binary |= patch
            raw[patch] = rng.uniform(0.6, 1)
        return binary, raw, unknown, kind, tier
    if kind in ("cf_background", "cf_midstroke") and fragments:
        ink_points = np.argwhere(cv2.dilate(target.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        bg_points = np.argwhere(cv2.dilate(target.astype(np.uint8), np.ones((13, 13), np.uint8)) == 0)
        fragment = fragments[int(rng.integers(len(fragments)))]
        fh, fw = fragment.shape
        if kind == "cf_midstroke" and len(ink_points):
            center = ink_points[int(rng.integers(len(ink_points)))]
        elif len(bg_points):
            center = bg_points[int(rng.integers(len(bg_points)))]
        else:
            center = np.array([128, 128])
        angle = float(rng.uniform(-180, 180))
        matrix = cv2.getRotationMatrix2D((fw / 2, fh / 2), angle, float(rng.uniform(0.8, 1.25)))
        rotated = cv2.warpAffine(fragment, matrix, (fw, fh), flags=cv2.INTER_NEAREST)
        patch = np.zeros_like(target)
        y0, x0 = int(np.clip(center[0] - fh // 2, 0, 256 - fh)), int(np.clip(center[1] - fw // 2, 0, 256 - fw))
        patch[y0:y0 + fh, x0:x0 + fw] = rotated > 0
        binary |= patch
        raw[patch] = rng.uniform(0.7, 1)
        return binary, raw, unknown, kind, tier
    kind = "phys_gap" if kind.startswith("cf_") else kind
    skeleton = skeletonize(target)
    if not skeleton.any():
        raise ValueError("Reference glyph has no skeleton")
    tier = rng.choice(list(GAP_TIERS))
    lo, hi = GAP_TIERS[tier]
    if kind == "bin_fade":
        path = skeleton_path(skeleton, rng, int(rng.integers(8, 28)))
        patch = erase_path(target, path, 2)
        assert patch.any()
        raw[patch] *= rng.uniform(0.15, 0.45)
        binary[patch] = False
        return binary, raw, unknown, kind, tier
    path = skeleton_path(skeleton, rng, int(rng.integers(lo, hi + 1)))
    patch = erase_path(target, path, int(rng.integers(1, 3)))
    assert patch.any(), "Gap degradation must remove known ink"
    binary[patch] = False
    if kind == "phys_gap":
        raw[patch] = 0
        unknown[patch] = 1
    return binary, raw, unknown, kind, tier


def sample_kind(rng):
    kinds = list(WEIGHTS)
    return str(rng.choice(kinds, p=[WEIGHTS[k] for k in kinds]))
