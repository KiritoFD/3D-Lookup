"""Create reproducible CPU candidates; the VLM only labels these IDs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from contracts import candidate_masks, dump


def _write_board(path, raw_gray, binary, bbox):
    raw = Image.fromarray(raw_gray).convert("RGB")
    current = Image.fromarray((~binary.astype(bool)).astype(np.uint8) * 255).convert("RGB")
    draw = ImageDraw.Draw(raw)
    x0, y0, x1, y1 = bbox
    draw.rectangle((x0, y0, x1, y1), outline=(255, 0, 0), width=2)
    current_draw = ImageDraw.Draw(current)
    current_draw.rectangle((x0, y0, x1, y1), outline=(255, 0, 0), width=2)
    board = Image.new("RGB", (512, 256), "white")
    board.paste(raw, (0, 0))
    board.paste(current, (256, 0))
    board.save(path)


def _roi_record(row, label, action, mask, arrays, board_path):
    yy, xx = np.where(mask)
    return {"roi_id": f"{row['img_id']}:{action}:{label}", "img_id": row["img_id"],
            "split": row["split"], "action": action, "area": int(mask.sum()),
            "bbox": [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)],
            "raw_support": float(arrays["raw"][mask].mean()), "board_path": str(board_path),
            "mask_pixels": np.flatnonzero(mask).astype(np.uint32).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--board-root", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())
    board_root = args.board_root or args.out.parent / "boards"
    board_root.mkdir(parents=True, exist_ok=True)
    result = []
    for row in rows[:args.limit]:
        if row["alignment_status"] != "exact_shared_crop":
            continue
        arrays = np.load(row["cache_path"])
        remove, add = candidate_masks(arrays["binary"], arrays["raw"])
        count, labels, stats, _ = cv2.connectedComponentsWithStats(remove.astype(np.uint8), 8)
        for label in range(1, count):
            mask = labels == label
            if int(mask.sum()) < 2:
                continue
            yy, xx = np.where(mask)
            board_path = board_root / f"{row['img_id']}_remove_{label}.png"
            _write_board(board_path, arrays["raw_gray"], arrays["binary"], (xx.min(), yy.min(), xx.max() + 1, yy.max() + 1))
            result.append(_roi_record(row, label, "remove", mask, arrays, board_path))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(add.astype(np.uint8), 8)
        for label in range(1, count):
            mask = labels == label
            if int(mask.sum()) < 2:
                continue
            yy, xx = np.where(mask)
            board_path = board_root / f"{row['img_id']}_add_{label}.png"
            _write_board(board_path, arrays["raw_gray"], arrays["binary"], (xx.min(), yy.min(), xx.max() + 1, yy.max() + 1))
            result.append(_roi_record(row, label, "add", mask, arrays, board_path))
    dump(args.out, {"version": "cpu-roi-v2", "count": len(result), "rois": result})
    boards = args.out.with_suffix(".boards.jsonl")
    boards.write_text("\n".join(json.dumps({"roi_id": row["roi_id"], "board_path": row["board_path"]}) for row in result) + "\n",
                      encoding="utf-8")


if __name__ == "__main__":
    main()
