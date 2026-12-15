"""Calibrate the VLM on hidden synthetic events before accepting real masks."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from corrupt import degrade, mine_background_shapes
from contracts import dump
from vlm_client import ask


def board(path, target, source, bbox):
    left = Image.fromarray(np.clip(255 * (1 - target), 0, 255).astype(np.uint8)).convert("RGB")
    right = Image.fromarray(np.clip(255 * (1 - source), 0, 255).astype(np.uint8)).convert("RGB")
    for image in (left, right):
        ImageDraw.Draw(image).rectangle(bbox, outline=(255, 0, 0), width=2)
    output = Image.new("RGB", (512, 256), "white")
    output.paste(left, (0, 0))
    output.paste(right, (256, 0))
    output.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()
    rows = [row for row in json.loads(args.manifest.read_text()) if row["split"] == "dev"]
    shapes = []
    for row in rows[:128]:
        shapes.extend(mine_background_shapes(np.load(row["cache_path"])))
    if not shapes:
        shapes = [np.ones((8, 8), np.uint8)]
    key = Path("/root/Workspace/qwen4-freetoken-mtp/runtime/qwen4-api.key").read_text().strip()
    controls = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for index in range(args.limit):
        row = rows[index % len(rows)]
        arrays = np.load(row["cache_path"])
        target = arrays["target"].astype(bool)
        kind = ("identity", "transplant", "skeleton_gap", "fade")[index % 4]
        source, _, _, _ = degrade(target, np.random.default_rng(700_000 + index), kind, shapes, arrays["raw"])
        changed = source != target
        yy, xx = np.where(changed)
        if not len(xx):
            yy, xx = np.where(target)
        x0, x1 = max(0, int(xx.min()) - 2), min(256, int(xx.max()) + 3)
        y0, y1 = max(0, int(yy.min()) - 2), min(256, int(yy.max()) + 3)
        board_path = args.out.parent / "calibration_boards" / f"{index:04d}.png"
        board_path.parent.mkdir(parents=True, exist_ok=True)
        board(board_path, target, source, (x0, y0, x1, y1))
        started = time.time()
        response = ask(key, board_path)
        expected = "legitimate_stroke" if kind == "identity" else "foreign" if kind == "transplant" else "observed_ink_loss"
        controls.append({"index": index, "kind": kind, "expected_kind": expected,
                         "expected_action": "keep" if kind == "identity" else "remove" if kind == "transplant" else "add",
                         "response": response, "elapsed_seconds": time.time() - started})
    kind_events = [x for x in controls if x["kind"] == "transplant"]
    identity_events = [x for x in controls if x["kind"] == "identity"]
    accepted_remove = [x for x in kind_events if x["response"]["kind"] == "foreign" and x["response"]["action"] == "remove"]
    identity_damage = [x for x in identity_events if x["response"]["kind"] != "legitimate_stroke" or x["response"]["action"] == "remove"]
    calibration = {"n": len(controls), "mean_seconds": float(np.mean([x["elapsed_seconds"] for x in controls])),
                   "synthetic_foreign_precision": len(accepted_remove) / max(1, len(kind_events)),
                   "legitimate_false_remove": len(identity_damage) / max(1, len(identity_events)),
                   "high_confidence_gate": len(accepted_remove) / max(1, len(kind_events)) >= 0.95 and len(identity_damage) / max(1, len(identity_events)) <= 0.02,
                   "controls": controls}
    dump(args.out, calibration)


if __name__ == "__main__":
    main()
