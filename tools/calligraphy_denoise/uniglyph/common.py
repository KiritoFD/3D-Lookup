"""Pure helpers for UniGlyph (no model imports; CPU-testable)."""
from __future__ import annotations

import json

import numpy as np


def parse_json_object(text):
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError(f"No JSON object in model response: {text[:500]}")


def metrics(predicted, target):
    predicted = np.asarray(predicted, bool)
    target = np.asarray(target, bool)
    intersection = int((predicted & target).sum())
    union = int((predicted | target).sum())
    changed = predicted != target
    return {"iou": float(intersection / max(1, union)),
            "ink_pixels": int(predicted.sum()), "target_pixels": int(target.sum()),
            "error_pixels": int(changed.sum()),
            "exact": bool(np.array_equal(predicted, target))}
