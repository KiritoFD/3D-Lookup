"""Recover the original binary renderer's exact crop for all raw modalities."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


def read(path, mode=cv2.IMREAD_GRAYSCALE):
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(path)
    return image


def render_shared(row, data_root):
    # Observe locals at the return boundary. Do not change production rendering.
    sys.path.insert(0, str(data_root))
    from tools.pred_bias.binary.ink import binarize
    captured = {}

    def capture(frame, event, result):
        if frame.f_code is binarize.__code__ and event == "return":
            captured.update({k: frame.f_locals[k] for k in ("left", "top", "cw", "ch", "nw", "nh", "i", "j")})

    bgr = read(row["raw_scan_path"], cv2.IMREAD_COLOR)
    previous = sys.getprofile()
    sys.setprofile(capture)
    try:
        rendered, meta = binarize(bgr)
    finally:
        sys.setprofile(previous)
    baseline = read(row["binary_path"])
    exact_fraction = float((rendered == baseline).mean())
    if exact_fraction != 1:
        return None, {"status": "binary_reproduction_failed", "exact_fraction": exact_fraction}
    x, y, w, h, nw, nh, cy, cx = (captured[k] for k in ("left", "top", "cw", "ch", "nw", "nh", "i", "j"))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if meta["inverted"]:
        gray = 255 - gray
    b, g, r = cv2.split(bgr.astype(np.int16))
    red = ((r - g > 55) & (r - b > 55) & (r > 130) & (g < 150)).astype(np.uint8) * 255

    def canvas(image, background):
        output = np.full((256, 256), background, np.uint8)
        crop = image[y:y + h, x:x + w]
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if max(w, h) > 216 else cv2.INTER_CUBIC)
        output[cy:cy + nh, cx:cx + nw] = resized
        return output

    raw = canvas(gray, 255)
    # Contrast normalization retains midtones; the original raw is also saved.
    lo, hi = np.percentile(raw[cy:cy + nh, cx:cx + nw], (5, 90))
    normalized = np.clip((raw.astype(np.float32) - lo) / max(hi - lo, 28), 0, 1)
    normalized[:cy] = 1
    normalized[cy + nh:] = 1
    normalized[:, :cx] = 1
    normalized[:, cx + nw:] = 1
    target = read(row["target_path"]) < 128
    std = read(row["std_glyph_path"])
    std = cv2.resize(std, (256, 256), interpolation=cv2.INTER_LINEAR)
    std_ink = (255 - std).astype(np.float32) / 255
    arrays = {"binary": baseline < 128, "raw": 1 - normalized,
              "raw_gray": raw, "red": canvas(red, 0).astype(np.float32) / 255,
              "std": cv2.GaussianBlur(std_ink, (0, 0), 1.2), "target": target}
    # OpenCV's half-pixel resize convention, source coordinates -> canvas.
    matrix = [[nw / w, 0, cx + (0.5 - x) * nw / w - 0.5],
              [0, nh / h, cy + (0.5 - y) * nh / h - 0.5]]
    return arrays, {"status": "exact_shared_crop", "exact_fraction": exact_fraction,
                    "crop_xywh": [x, y, w, h], "raw_to_canvas": matrix,
                    "inverted": bool(meta["inverted"]), "binary_renderer": "tools.pred_bias.binary.ink.binarize"}


def cache_one(task):
    row, data_root, cache_root = task
    cv2.setNumThreads(1)
    arrays, geometry = render_shared(row, data_root)
    row = dict(row, alignment_status=geometry["status"], geometry=geometry)
    if arrays is not None:
        path = Path(cache_root) / f"{row['img_id']}.npz"
        np.savez_compressed(path, **arrays)
        row["cache_path"] = str(path)
    return row
