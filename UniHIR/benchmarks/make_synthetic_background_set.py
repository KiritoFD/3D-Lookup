"""Create a 20-region synthetic background-repair set with exact source GT."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from survey_background import _text_protection


def make_set(image_path: str | Path, output_dir: str | Path, count: int = 20, seed: int = 42):
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "masks").mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    source = Image.open(image_path).convert("RGB")
    width, height = source.size
    if min(width, height) < 512:
        raise ValueError("synthetic set requires at least a 512x512 source")

    protection = _text_protection(source)
    source_array = np.asarray(source)
    integral = cv2.integral((protection > 0).astype(np.uint8))
    window = 56
    candidates = []
    for y in range(256, height - 255, 40):
        for x in range(256, width - 255, 40):
            x1, y1 = x - window // 2, y - window // 2
            x2, y2 = x1 + window, y1 + window
            protected = int(integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1])
            candidates.append((protected / (window * window), x, y, x1, y1, x2, y2))
    candidates.sort()
    tasks = []
    selected = []
    corrupted = source.copy()
    for _, cx, cy, x1, y1, x2, y2 in candidates:
        if any((cx - old[1]) ** 2 + (cy - old[2]) ** 2 < 112 ** 2 for old in selected):
            continue
        index = len(tasks)
        mask = Image.new("L", source.size, 0)
        draw = ImageDraw.Draw(mask)
        left = x1 + int(rng.integers(5, 10))
        top = y1 + int(rng.integers(5, 10))
        right = x2 - int(rng.integers(5, 10))
        bottom = y2 - int(rng.integers(5, 10))
        shape = int(rng.integers(0, 3))
        if shape == 0:
            draw.ellipse((left, top, right, bottom), fill=255)
            category = "surface_loss"
        elif shape == 1:
            draw.rounded_rectangle((left, top, right, bottom), radius=8, fill=255)
            category = "stain"
        else:
            points = [(left, (top + bottom) // 2)]
            points.extend(
                (int(rng.integers(left, right)), int(rng.integers(top, bottom)))
                for _ in range(4)
            )
            points.append((right, int(rng.integers(top, bottom))))
            draw.line(points, fill=255, width=5)
            category = "crack"

        mask_array = np.asarray(mask).copy()
        mask_array[protection > 0] = 0
        if np.count_nonzero(mask_array) < 80:
            continue
        selected.append((0.0, cx, cy, x1, y1, x2, y2))
        mask = Image.fromarray(mask_array)
        mask_name = f"masks/background_{index:03d}.png"
        mask.save(output_dir / mask_name)

        damaged = np.asarray(corrupted).copy()
        local = source_array[y1:y2, x1:x2]
        median = np.median(local, axis=(0, 1)).astype(np.uint8)
        fill = median if category != "crack" else np.maximum(median.astype(np.int16) - 55, 0).astype(np.uint8)
        alpha = mask_array > 0
        damaged[alpha] = fill
        corrupted = Image.fromarray(damaged)

        reference_candidate = next((
            candidate for candidate in candidates
            if candidate[0] == 0.0
            and (candidate[1] - cx) ** 2 + (candidate[2] - cy) ** 2 > 96 ** 2
            and not (candidate[3] < mask.getbbox()[2] and candidate[5] > mask.getbbox()[0]
                     and candidate[4] < mask.getbbox()[3] and candidate[6] > mask.getbbox()[1])
            and all((candidate[1] - old[1]) ** 2 + (candidate[2] - old[2]) ** 2 > 64 ** 2 for old in selected)
        ), None)
        if reference_candidate is None:
            mask_path = output_dir / mask_name
            mask_path.unlink()
            tasks.pop()
            selected.pop()
            continue
        _, _, _, ref_x1, ref_y1, ref_x2, ref_y2 = reference_candidate
        reference = (ref_x1, ref_y1, ref_x2, ref_y2)
        tasks.append({
            "id": f"background_{index:03d}",
            "category": category,
            "instruction": {
                "surface_loss": "浅色石面缺失，延续相邻颗粒底纹与局部明暗，不添加文字。",
                "stain": "修复局部底纹污染，匹配同一区域石材颗粒，不添加笔画。",
                "crack": "连接裂纹两侧的底纹走向，只修复非文字裂缝，不补造字形。",
            }[category],
            "mask": mask_name,
            "bbox_xyxy": list(mask.getbbox()),
            "reference_bbox_xyxy": list(reference),
            "status": "approved_synthetic_gt",
        })
        if len(tasks) == count:
            break
    if len(tasks) != count:
        raise ValueError(f"only found {len(tasks)} safe synthetic background regions; need {count}")

    protection_path = output_dir / "text_protection.png"
    Image.fromarray(protection).save(protection_path)
    source.save(output_dir / "ground_truth.png")
    corrupted.save(output_dir / "corrupted.png")
    manifest = {
        "version": 1,
        "status": "approved",
        "synthetic_ground_truth": True,
        "image_size": list(source.size),
        "source_image": str((output_dir / "corrupted.png").resolve()),
        "ground_truth": "ground_truth.png",
        "text_protection_mask": protection_path.name,
        "text_protection_method": "Otsu dark-ink threshold dilated by 2px",
        "seed": seed,
        "tasks": tasks,
    }
    (output_dir / "background_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"tasks": len(tasks), "output": str(output_dir)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    make_set(args.image, args.output_dir, args.count, args.seed)
