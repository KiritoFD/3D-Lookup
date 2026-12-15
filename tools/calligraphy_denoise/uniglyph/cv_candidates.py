"""CPU visual assistance for UniGlyph: candidates only, never restoration."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize


def ink_mask(gray_or_bool):
    value = np.asarray(gray_or_bool)
    if value.dtype == np.bool_:
        return value
    return value < 128


def extract_candidates(binary, raw_gray, limit=12):
    """Return list of {roi_id, action, mask, bbox} candidates on a 256 canvas.

    binary: white background / black ink grayscale or bool ink mask.
    raw_gray: aligned grayscale scan (white paper).
    """
    ink = ink_mask(binary).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    result = []
    if count <= 1:
        return result
    main = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    main_mask = labels == main
    distance = cv2.distanceTransform((~main_mask).astype(np.uint8), cv2.DIST_L2, 5)
    # P1: isolated non-main components (soft evidence, legal dots can look alike).
    for label in range(1, count):
        if label == main:
            continue
        area = int(stats[label, cv2.CC_STAT_AREA])
        if 2 <= area <= 600:
            component = labels == label
            if float(distance[component].min()) >= 2.0:
                result.append(("remove", component))
    # P2: thin attached protrusions (conservative trim candidate).
    core = cv2.erode(ink, np.ones((3, 3), np.uint8))
    thin = (ink > 0) & ~(cv2.dilate(core, np.ones((3, 3), np.uint8)) > 0)
    count2, labels2, stats2, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), 8)
    for label in range(1, count2):
        area = int(stats2[label, cv2.CC_STAT_AREA])
        if 3 <= area <= 120:
            result.append(("remove", labels2 == label))
    # P3: short gap bridges between facing skeleton endpoints, only if raw has support.
    skeleton = skeletonize(ink > 0)
    neighbours = cv2.filter2D(skeleton.astype(np.uint8), -1, np.ones((3, 3), np.uint8))
    endpoints = np.argwhere(skeleton & (neighbours == 2))
    used = set()
    pairs = []
    for i in range(len(endpoints)):
        for j in range(i + 1, len(endpoints)):
            a, b = endpoints[i], endpoints[j]
            dist = float(np.hypot(*(a - b)))
            if 2.5 <= dist <= 14:
                pairs.append((dist, i, j))
    raw_ink = (255.0 - np.asarray(raw_gray).astype(np.float32)) / 255.0
    for dist, i, j in sorted(pairs):
        if i in used or j in used:
            continue
        a, b = endpoints[i], endpoints[j]
        canvas = np.zeros(ink.shape, np.uint8)
        cv2.line(canvas, (int(a[1]), int(a[0])), (int(b[1]), int(b[0])), 1, 2)
        bridge = (canvas > 0) & (ink == 0)
        if bridge.sum() < 2 or (bridge & (ink > 0)).any():
            continue
        if float(raw_ink[bridge].mean()) < 0.12:
            continue
        result.append(("add", bridge))
        used.update((i, j))
        if len(result) >= limit:
            break
    # Deduplicate overlapping same-action masks and cap the list.
    kept = []
    for action, mask in result:
        if any(action == old[0] and np.array_equal(mask, old[1]) for old in kept):
            continue
        kept.append((action, mask))
        if len(kept) >= limit:
            break
    output = []
    for index, (action, mask) in enumerate(kept):
        yy, xx = np.where(mask)
        output.append({"roi_id": f"{action}_{index + 1:02d}", "action": action, "mask": mask,
                       "bbox": [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]})
    return output


def annotated_binary(binary, candidates):
    """RGB binary image with numbered red (remove) / blue (add) boxes."""
    ink = ink_mask(binary)
    rgb = np.full((*ink.shape, 3), 255, np.uint8)
    rgb[ink] = (0, 0, 0)
    for index, candidate in enumerate(candidates):
        x0, y0, x1, y1 = candidate["bbox"]
        color = (230, 30, 30) if candidate["action"] == "remove" else (30, 80, 230)
        cv2.rectangle(rgb, (max(0, x0 - 2), max(0, y0 - 2)), (min(ink.shape[1] - 1, x1 + 2), min(ink.shape[0] - 1, y1 + 2)), color, 1)
        cv2.putText(rgb, str(index + 1), (max(0, x0 - 1), max(8, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)
    return rgb


def guidance_image(binary, candidates, oracle_mask=None):
    """RGB edit guidance: black ink, red remove mask, blue add mask."""
    ink = ink_mask(binary)
    rgb = np.full((*ink.shape, 3), 255, np.uint8)
    rgb[ink] = (0, 0, 0)
    for candidate in candidates:
        color = (235, 35, 35) if candidate["action"] == "remove" else (35, 90, 235)
        rgb[candidate["mask"]] = color
    if oracle_mask is not None:
        rgb[oracle_mask & ~ink] = (35, 90, 235)
        rgb[oracle_mask & ink] = (235, 35, 35)
    return rgb


def allowed_region(shape, candidates=None, oracle_mask=None, margin=3):
    region = np.zeros(shape, bool)
    for candidate in candidates or []:
        region |= candidate["mask"]
    if oracle_mask is not None:
        region |= oracle_mask
    if not region.any():
        return region
    kernel = np.ones((margin * 2 + 1, margin * 2 + 1), np.uint8)
    return cv2.dilate(region.astype(np.uint8), kernel) > 0


def four_view(raw_gray, binary, std_gray, annotated):
    """2x2 panel: raw, binary, STD, annotated candidates."""
    tiles = [np.stack([np.asarray(tile, np.uint8)] * 3, -1) if tile.ndim == 2 else tile
             for tile in (raw_gray, binary, std_gray, annotated)]
    top = np.concatenate((tiles[0], tiles[1]), axis=1)
    bottom = np.concatenate((tiles[2], tiles[3]), axis=1)
    return np.concatenate((top, bottom), axis=0)
