"""Defect statistics, synthetic scan corruption, and classical baselines.

Images use the repository convention: uint8 grayscale, white paper, black ink.
A "foreign" mask marks added dust/fiber/blot/border pixels. Ink loss is kept in
a separate mask because it cannot be repaired by deleting connected components.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot read {path}")
    return image


def normalize_polarity(image):
    height, width = image.shape
    band = max(2, min(height, width) // 32)
    border = np.concatenate((
        image[:band].ravel(), image[-band:].ravel(),
        image[:, :band].ravel(), image[:, -band:].ravel(),
    ))
    inverted = float(np.median(border)) < 127.0
    return (255 - image if inverted else image), inverted


def _component_records(mask, main_label, labels, stats, distance_to_main):
    records = []
    height, width = mask.shape
    for label in range(1, len(stats)):
        area = int(stats[label, cv2.CC_STAT_AREA])
        left, top = int(stats[label, cv2.CC_STAT_LEFT]), int(stats[label, cv2.CC_STAT_TOP])
        comp_width = int(stats[label, cv2.CC_STAT_WIDTH])
        comp_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        component = labels[top:top + comp_height, left:left + comp_width] == label
        perimeter = max(1, int(np.count_nonzero(component & ~cv2.erode(component.astype(np.uint8), np.ones((3, 3), np.uint8)))))
        roundness = float(4 * np.pi * area / (perimeter * perimeter))
        extent = area / float(comp_width * comp_height)
        aspect = max(comp_width, comp_height) / float(max(1, min(comp_width, comp_height)))
        distance = float(distance_to_main[top:top + comp_height, left:left + comp_width][component].min())
        touches_border = left <= 1 or top <= 1 or left + comp_width >= width - 1 or top + comp_height >= height - 1
        records.append({
            "label": label, "area": area, "width": comp_width, "height": comp_height,
            "aspect": aspect, "roundness": roundness, "extent": extent,
            "distance": distance, "border": touches_border, "is_main": label == main_label,
        })
    return records


def detect_features(image):
    """Return per-image numeric features and a conservative foreign-pixel mask."""
    gray, inverted = normalize_polarity(image)
    ink = gray < 128
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    if count <= 1:
        raise ValueError("Empty image after polarity normalization")
    main_label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    main = labels == main_label
    main_area = int(main.sum())
    distance_to_main = cv2.distanceTransform((~main).astype(np.uint8), cv2.DIST_L2, 5)
    records = _component_records(ink, main_label, labels, stats, distance_to_main)
    foreign = np.zeros_like(ink)
    counts = {"speck": 0, "fiber": 0, "blot": 0, "border": 0}
    pixels = {name: 0 for name in counts}
    for record in records:
        if record["is_main"]:
            continue
        component = labels == record["label"]
        area = record["area"]
        kind = None
        if area <= 32 and record["distance"] >= 3:
            kind = "speck"
        elif 8 <= area <= 600 and record["aspect"] >= 5 and min(record["width"], record["height"]) <= 5:
            kind = "fiber"
        elif 17 <= area <= 600 and record["roundness"] >= 0.45 and record["extent"] >= 0.55 and record["distance"] >= 3:
            kind = "blot"
        elif record["border"] and area <= max(64, 0.05 * main_area):
            kind = "border"
        if kind is not None:
            foreign |= component
            counts[kind] += 1
            pixels[kind] += area
    near_ink = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    midtone = (gray >= 160) & (gray < 245) & ~near_ink
    border_width = max(2, min(gray.shape) // 32)
    border_ink = ink.copy()
    border_ink[border_width:-border_width, border_width:-border_width] = False
    features = {
        "inverted": int(inverted),
        "ink_ratio": float(ink.mean()),
        "soft_ink_ratio": float((gray < 220).mean()),
        "midtone_grain_ratio": float(midtone.mean()),
        "border_ink_ratio": float(border_ink.mean()),
        "components": count - 1,
        "main_area_ratio": main_area / float(gray.size),
        "speck_count": counts["speck"], "fiber_count": counts["fiber"],
        "blot_count": counts["blot"], "border_count": counts["border"],
        "speck_pixels": pixels["speck"], "fiber_pixels": pixels["fiber"],
        "blot_pixels": pixels["blot"], "border_pixels": pixels["border"],
        "foreign_pixels": int(foreign.sum()),
        "foreign_to_main": float(foreign.sum()) / max(1, main_area),
        "dirt_score": float(foreign.sum()) / max(1, ink.sum()),
    }
    return features, foreign, gray


def summarize_features(features):
    if not features:
        raise ValueError("No features to summarize")
    names = [name for name, value in features[0].items()
             if name != "row_index" and isinstance(value, (int, float, np.number))]
    summary = {"n": len(features), "metrics": {}}
    for name in names:
        values = np.asarray([row[name] for row in features], dtype=np.float64)
        summary["metrics"][name] = {
            "mean": float(values.mean()),
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
        }
    for name in ("speck", "fiber", "blot", "border"):
        summary[f"pct_with_{name}"] = float(100 * np.mean([row[f"{name}_count"] > 0 for row in features]))
    summary["pct_with_foreign"] = float(100 * np.mean([row["foreign_pixels"] > 0 for row in features]))
    summary["pct_inverted"] = float(100 * np.mean([row["inverted"] for row in features]))
    return summary


def _add_dark(canvas, draw_mask, color, amount=1.0):
    changed = draw_mask > 0
    if amount < 1.0:
        changed &= draw_mask >= int(255 * amount)
    canvas[changed] = np.minimum(canvas[changed], color)


def corrupt(image, rng, kind):
    """Create a controlled dirty image and separate foreign/ink-loss masks."""
    canvas = image.copy()
    foreign = np.zeros(image.shape, np.uint8)
    ink_loss = np.zeros(image.shape, np.uint8)
    height, width = image.shape
    if kind in ("speck", "mixed"):
        count = int(rng.integers(20, 181))
        ys = rng.integers(0, height, count)
        xs = rng.integers(0, width, count)
        mask = np.zeros_like(canvas)
        mask[ys, xs] = 255
        if rng.random() < 0.35:
            mask = cv2.dilate(mask, np.ones((2, 2), np.uint8))
        _add_dark(canvas, mask, int(rng.integers(0, 181)))
        foreign = np.maximum(foreign, mask)
    if kind in ("fiber", "mixed"):
        for _ in range(int(rng.integers(1, 4))):
            mask = np.zeros_like(canvas)
            start = (int(rng.integers(-20, width)), int(rng.integers(-20, height)))
            length = int(rng.integers(15, 81))
            angle = float(rng.uniform(0, 2 * np.pi))
            end = (int(start[0] + length * np.cos(angle)), int(start[1] + length * np.sin(angle)))
            cv2.line(mask, start, end, 255, int(rng.integers(1, 3)))
            _add_dark(canvas, mask, int(rng.integers(20, 171)))
            foreign = np.maximum(foreign, mask)
    if kind in ("blot", "mixed"):
        for _ in range(int(rng.integers(1, 4))):
            mask = np.zeros_like(canvas)
            center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
            axes = (int(rng.integers(2, 10)), int(rng.integers(2, 10)))
            cv2.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 255, -1)
            mask = cv2.GaussianBlur(mask, (0, 0), float(rng.uniform(0.3, 1.2)))
            _add_dark(canvas, mask, int(rng.integers(60, 211)), float(rng.uniform(0.25, 0.8)))
            foreign = np.maximum(foreign, (mask > 20).astype(np.uint8) * 255)
    if kind == "border":
        mask = np.zeros_like(canvas)
        thickness = int(rng.integers(2, 8))
        side = int(rng.integers(0, 4))
        if side == 0:
            mask[:thickness] = 255
        elif side == 1:
            mask[-thickness:] = 255
        elif side == 2:
            mask[:, :thickness] = 255
        else:
            mask[:, -thickness:] = 255
        _add_dark(canvas, mask, int(rng.integers(20, 161)))
        foreign = np.maximum(foreign, mask)
    if kind == "fade":
        ink = image < 220
        strength = float(rng.uniform(0.35, 0.8))
        canvas[ink] = np.clip(canvas[ink].astype(np.float32) + (255 - canvas[ink]) * strength, 0, 255).astype(np.uint8)
        ink_loss[ink] = 255
    if kind == "fade":
        foreign[:] = 0
    else:
        foreign = (canvas.astype(np.int16) < image.astype(np.int16)) & (foreign > 0)
    return canvas, foreign, ink_loss


def remove_components(image, max_area=24, min_distance=0.0):
    gray, _ = normalize_polarity(image)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 128).astype(np.uint8), 8)
    if count <= 1:
        return gray.copy()
    main_label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    main = labels == main_label
    distance = cv2.distanceTransform((~main).astype(np.uint8), cv2.DIST_L2, 5)
    remove = np.zeros_like(gray)
    for label in range(1, count):
        if label == main_label or stats[label, cv2.CC_STAT_AREA] > max_area:
            continue
        component = labels == label
        if float(distance[component].min()) >= min_distance:
            remove |= component
    result = gray.copy()
    result[remove] = 255
    return result


def safe_cc(image):
    gray, _ = normalize_polarity(image)
    if not np.any(gray < 128):
        return gray.copy()
    _, foreign, _ = detect_features(gray)
    result = gray.copy()
    result[foreign] = 255
    return result


def safe_hybrid(image):
    gray = safe_cc(image)
    median = cv2.medianBlur(gray, 3)
    changed = np.abs(median.astype(np.int16) - gray.astype(np.int16)) > 20
    result = gray.copy()
    result[changed] = median[changed]
    return result


def background_otsu(image):
    gray, _ = normalize_polarity(image)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    normalized = np.clip(gray.astype(np.float32) * 255 / np.maximum(background, 1), 0, 255).astype(np.uint8)
    _, result = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return result


def classical_methods(image):
    gray, _ = normalize_polarity(image)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    opened = cv2.morphologyEx((gray < 128).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return {
        "none": gray,
        "median3": cv2.medianBlur(gray, 3),
        "nlm": cv2.fastNlMeansDenoising(gray, None, 7, 7, 21),
        "otsu": otsu,
        "cc24": remove_components(gray, 24, 0),
        "open3": np.where(opened > 0, 0, 255).astype(np.uint8),
        "bg_otsu": background_otsu(gray),
        "safe_cc": safe_cc(gray),
        "safe_hybrid": safe_hybrid(gray),
    }


def skeleton_metrics(prediction, target, tolerance=2):
    pred = skeletonize(prediction < 128)
    truth = skeletonize(target < 128)
    if not truth.any() or not pred.any():
        return {"skeleton_recall": 0.0, "skeleton_precision": 0.0, "skeleton_f1": 0.0}
    distance_to_pred = cv2.distanceTransform((~pred).astype(np.uint8), cv2.DIST_L2, 5)
    distance_to_truth = cv2.distanceTransform((~truth).astype(np.uint8), cv2.DIST_L2, 5)
    recall = float((distance_to_pred[truth] <= tolerance).mean())
    precision = float((distance_to_truth[pred] <= tolerance).mean())
    return {"skeleton_recall": recall, "skeleton_precision": precision,
            "skeleton_f1": float(2 * precision * recall / max(1e-12, precision + recall))}


def binary_metrics(prediction, target, foreign=None, ink_loss=None):
    pred = prediction < 128
    truth = target < 128
    union = np.count_nonzero(pred | truth)
    false_ink = np.count_nonzero(pred & ~truth)
    missed_ink = np.count_nonzero(truth & ~pred)
    true_ink = np.count_nonzero(truth & pred)
    result = {
        "iou": float(true_ink / max(1, union)),
        "precision": float(true_ink / max(1, pred.sum())),
        "recall": float(true_ink / max(1, truth.sum())),
        "ink_damage": float(missed_ink / max(1, truth.sum())),
        "false_ink_ratio": float(false_ink / max(1, truth.sum())),
        "mae": float(np.abs(prediction.astype(np.float32) - target.astype(np.float32)).mean() / 255),
        **skeleton_metrics(prediction, target),
    }
    if foreign is not None and np.any(foreign):
        result["clutter_removed"] = float(1 - np.count_nonzero(pred & foreign) / np.count_nonzero(foreign))
    if ink_loss is not None and np.any(ink_loss):
        result["ink_loss_repair"] = float(np.count_nonzero(pred & ink_loss) / np.count_nonzero(ink_loss))
    return result


def percentile_summary(records):
    if not records:
        raise ValueError("No metric records")
    names = sorted({name for row in records for name in row})
    result = {"n": len(records), "metrics": {}}
    for name in names:
        available = [row[name] for row in records if name in row]
        if not available:
            continue
        values = np.asarray(available, dtype=np.float64)
        result["metrics"][name] = {
            "mean": float(values.mean()), "p10": float(np.percentile(values, 10)),
            "p50": float(np.percentile(values, 50)), "p90": float(np.percentile(values, 90)),
        }
    return result
