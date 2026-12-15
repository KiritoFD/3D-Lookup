"""Traditional geometric candidate engine (P0 identity, P1/P2 trim, P3 gap).

Each candidate is an explicit (remove, add) pixel pair applied to the observed
binary. Candidate generation never sees the reference target.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize


def _components(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return count, labels, stats


def trim_small(binary, max_area=700):
    """Remove every non-main component up to max_area (soft evidence only)."""
    count, labels, stats = _components(binary)
    if count <= 2:
        return np.zeros_like(binary, bool)
    main = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    remove = np.zeros(count, bool)
    remove[1:] = stats[1:, cv2.CC_STAT_AREA] <= max_area
    remove[main] = False
    return remove[labels]


def trim_thin(binary):
    """1px protrusions not covered by dilating the 3x3-eroded core."""
    ink = binary.astype(np.uint8)
    core = cv2.erode(ink, np.ones((3, 3), np.uint8))
    covered = cv2.dilate(core, np.ones((3, 3), np.uint8)) > 0
    return (ink > 0) & ~covered


def add_from_raw(binary, raw, threshold=0.25):
    """Weak-ink growth: raw evidence near ink, kept only when touching ink."""
    near = cv2.dilate(binary.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    weak = (raw >= threshold) & near & ~binary
    grown = weak | binary
    count, labels, _ = _components(grown)
    ink_labels = set(np.unique(labels[binary]).tolist()) - {0}
    keep = np.array([label in ink_labels for label in range(count)])
    return keep[labels] & weak


def endpoints(skeleton):
    neighbours = cv2.filter2D(skeleton.astype(np.uint8), -1, np.ones((3, 3), np.uint8))
    return np.argwhere(skeleton & (neighbours == 2))


def add_gap_bridges(binary, max_dist=16):
    """Connect facing skeleton endpoints with locally scaled straight bridges."""
    skeleton = skeletonize(binary)
    points = endpoints(skeleton)
    if len(points) < 2:
        return np.zeros_like(binary, bool)
    distance = cv2.distanceTransform((~binary).astype(np.uint8), cv2.DIST_L2, 5)
    add = np.zeros_like(binary, bool)
    used = set()
    pairs = []
    for i, a in enumerate(points):
        for j in range(i + 1, len(points)):
            b = points[j]
            dist = float(np.hypot(*(a - b)))
            if dist <= max_dist:
                pairs.append((dist, i, j))
    for dist, i, j in sorted(pairs):
        if i in used or j in used:
            continue
        a, b = points[i], points[j]
        radius = float(np.median([distance[tuple(a)], distance[tuple(b)]]))
        thickness = max(1, int(round(2 * radius)))
        canvas = np.zeros(binary.shape, np.uint8)
        cv2.line(canvas, (int(a[1]), int(a[0])), (int(b[1]), int(b[0])), 1, thickness)
        bridge = (canvas > 0) & ~binary
        crossing = bridge & binary
        ink_between = cv2.dilate(binary.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if not crossing.any() and bridge.sum() <= max_dist * (thickness + 2):
            add |= bridge
            used.update((i, j))
        del ink_between
    return add


def proposals(binary, raw):
    binary = binary.astype(bool)
    small = trim_small(binary)
    thin = trim_thin(binary) & ~small
    weak = add_from_raw(binary, raw)
    bridges = add_gap_bridges(binary)
    zero = np.zeros_like(binary)
    return {
        "identity": (zero, zero),
        "trim_small": (small, zero),
        "trim_thin": (thin, zero),
        "trim_both": (small | thin, zero),
        "add_weak": (zero, weak),
        "add_gap": (zero, bridges & ~weak),
        "add_both": (zero, weak | bridges),
        "full": (small | thin, weak | bridges),
    }


def apply_candidate(binary, candidate):
    remove, add = candidate
    output = binary.copy()
    output[remove & binary] = False
    output[add & ~binary] = True
    return output


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def oracle_best(binary, target, candidates):
    best_name, best_value, best_output = "identity", -1.0, binary
    for name, candidate in candidates.items():
        output = apply_candidate(binary, candidate)
        value = iou(output, target)
        if value > best_value:
            best_name, best_value, best_output = name, value, output
    return best_name, best_value, best_output


def candidate_features(binary, raw, name, candidate, prob_remove=None, prob_add=None):
    remove, add = candidate
    ink = int(binary.sum())
    features = {
        "name": name,
        "remove_area": int(remove.sum()), "add_area": int(add.sum()),
        "remove_frac": float(remove.sum() / max(1, ink)),
        "add_frac": float(add.sum() / max(1, ink)),
        "raw_in_add": float(raw[add].mean()) if add.any() else 0.0,
        "raw_in_remove": float(raw[remove].mean()) if remove.any() else 0.0,
    }
    if prob_remove is not None and remove.any():
        features["prob_remove_in_remove"] = float(prob_remove[remove].mean())
    if prob_add is not None and add.any():
        features["prob_add_in_add"] = float(prob_add[add].mean())
    return features
