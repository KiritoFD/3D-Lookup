"""Local raw-gray threshold baselines; never recrop or rewrite binary geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from contracts import dump


def hysteresis(raw_gray, seed):
    background = cv2.blur(raw_gray, (21, 21)).astype(np.float32)
    weak = raw_gray.astype(np.float32) < background - 8
    result = seed.copy()
    while True:
        grown = result | (cv2.dilate(result.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & weak)
        if np.array_equal(grown, result):
            return result
        result = grown


def score(output, target):
    intersection = (output & target).sum()
    union = (output | target).sum()
    return {"iou": float(intersection / max(1, union)),
            "ink_damage": float((target & ~output).sum() / max(1, target.sum())),
            "added_background": float((output & ~target).sum() / max(1, output.sum()))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=512)
    args = parser.parse_args()
    rows = [row for row in json.loads(args.manifest.read_text()) if row["split"] == "test"][:args.limit]
    records = []
    for row in rows:
        arrays = np.load(row["cache_path"])
        gray = arrays["raw_gray"]
        target = arrays["target"].astype(bool)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        sauvola = gray < threshold_sauvola(gray, window_size=31, k=0.18)
        seed = arrays["binary"].astype(bool)
        records.extend({"img_id": row["img_id"], "method": name, **score(value, target)}
                       for name, value in (("otsu", otsu > 0), ("sauvola", sauvola),
                                           ("hysteresis", hysteresis(gray, seed))))
    methods = sorted({row["method"] for row in records})
    summary = {method: {key: float(np.mean([row[key] for row in records if row["method"] == method]))
                        for key in ("iou", "ink_damage", "added_background")}
               for method in methods}
    dump(args.output, {"n": len(rows), "summary": summary, "records": records,
                       "contract": "raw gray is exact shared crop; no independent bbox or target input"})


if __name__ == "__main__":
    main()
