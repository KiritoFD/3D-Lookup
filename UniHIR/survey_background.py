"""Propose non-text stone-damage regions and pixel masks for manual review."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw

from modeling import external_vlm


SURVEY_PROMPT = """
Inspect this rubbing image for up to 20 clearly damaged NON-TEXT stone-surface regions inside the inscription field.
Do not return any character, stroke, or text box. Exclude the outer white page margin and uncertain page boundary.
Prefer interior background abrasion/noise, missing black-base texture, small cracks, and gaps between/around characters.
For every region return a rough normalized [x1,y1,x2,y2] box (0..1000), one category from
stain_noise, background_loss, crack, edge_break, or mixed, a concise Chinese repair instruction that explicitly forbids
new characters/strokes, and a normalized [x1,y1,x2,y2] reference box on nearby intact stone texture.
Return JSON only: {"regions":[{"category":"surface_loss","bbox_1000":[...],
"instruction":"...","reference_bbox_1000":[...]}]}
""".strip()


def _pixel_box(coords, image_size):
    width, height = image_size
    if len(coords) != 4 or any(not 0 <= int(value) <= 1000 for value in coords):
        raise ValueError(f"invalid normalized damage box: {coords}")
    x1, y1, x2, y2 = (int(value) for value in coords)
    box = (
        int(x1 * width / 1000), int(y1 * height / 1000),
        int(x2 * width / 1000), int(y2 * height / 1000),
    )
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError(f"empty normalized damage box: {coords}")
    return box


def _text_protection(image):
    gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    interior = gray[height // 5:height * 4 // 5, width // 5:width * 4 // 5]
    background = cv2.medianBlur(gray, 31)
    if float(np.median(interior)) < 127:
        contrast = gray.astype(np.int16) - background.astype(np.int16)
    else:
        contrast = background.astype(np.int16) - gray.astype(np.int16)
    ink = np.where(contrast >= 32, 255, 0).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    protection = np.zeros_like(ink)
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if 3 <= width <= 120 and 5 <= height <= 120 and area >= 2:
            cv2.rectangle(
                protection,
                (max(0, x - 3), max(0, y - 3)),
                (min(gray.shape[1] - 1, x + width + 2), min(gray.shape[0] - 1, y + height + 2)),
                255,
                -1,
            )
    return protection


def _segment_damage(image, box, protection):
    x1, y1, x2, y2 = box
    gray = np.asarray(image.convert("L"))[y1:y2, x1:x2]
    local_median = cv2.medianBlur(gray, 31 if min(gray.shape) >= 31 else (min(gray.shape) // 2) * 2 + 1)
    residual = cv2.absdiff(gray, local_median)
    valid = protection[y1:y2, x1:x2] == 0
    samples = residual[valid]
    if samples.size == 0:
        return np.zeros(image.size[::-1], dtype=np.uint8)
    median = float(np.median(samples))
    mad = float(np.median(np.abs(samples.astype(np.float32) - median)))
    threshold = max(18.0, median + 2.5 * mad)
    candidate = np.where((residual >= threshold) & valid, 255, 0).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    keep = np.zeros_like(candidate)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= 12:
            keep[labels == index] = 255
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8), iterations=1)
    keep[~valid] = 0
    result = np.zeros(image.size[::-1], dtype=np.uint8)
    result[y1:y2, x1:x2] = keep
    return result


def survey_background(image_path: str | Path, output_dir: str | Path, max_regions=20):
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGB")
    response = external_vlm.chat(SURVEY_PROMPT, image=image, max_tokens=4096, temperature=0.0)
    payload = json.loads(response["text"])
    regions = payload["regions"][:max_regions]

    protection = _text_protection(image)
    protection_path = output_dir / "text_protection.png"
    Image.fromarray(protection).save(protection_path)
    source = np.asarray(image)
    tasks, rejected = [], []
    for index, region in enumerate(regions):
        category = region["category"]
        if category not in {"stain_noise", "background_loss", "crack", "edge_break", "mixed"}:
            raise ValueError(f"unknown background damage category: {category}")
        box = _pixel_box(region["bbox_1000"], image.size)
        reference = _pixel_box(region["reference_bbox_1000"], image.size)
        instruction = region["instruction"].strip()
        if not instruction:
            raise ValueError(f"survey region {index} has no instruction")
        mask = _segment_damage(image, box, protection)
        if int(np.count_nonzero(mask)) < 20:
            rejected.append({"index": index, "bbox_xyxy": list(box), "reason": "no safe segmented pixels"})
            continue
        if np.any((mask > 0) & (protection > 0)):
            raise RuntimeError(f"segmented region {index} overlaps protected dark-ink pixels")
        task_id = f"background_{len(tasks):03d}"
        mask_name = f"masks/{task_id}.png"
        (output_dir / "masks").mkdir(exist_ok=True)
        Image.fromarray(mask).save(output_dir / mask_name)
        x1, y1, x2, y2 = box
        preview = image.copy()
        overlay = Image.new("RGB", image.size, (100, 150, 255))
        preview.paste(overlay, mask=Image.fromarray(mask))
        ImageDraw.Draw(preview).rectangle(box, outline=(255, 0, 0), width=2)
        ImageDraw.Draw(preview).rectangle(reference, outline=(0, 255, 0), width=2)
        preview.save(output_dir / f"{task_id}_survey.png")
        tasks.append({
            "id": task_id,
            "category": category,
            "instruction": instruction,
            "bbox_xyxy": list(box),
            "reference_bbox_xyxy": list(reference),
            "mask": mask_name,
            "survey_bbox_1000": region["bbox_1000"],
            "reference_bbox_1000": region["reference_bbox_1000"],
            "status": "review_required",
        })

    manifest = {
        "version": 1,
        "image_size": list(image.size),
        "source_image": str(image_path.resolve()),
        "text_protection_mask": protection_path.name,
        "text_protection_method": "adaptive bright-rubbing glyph components boxed with 3px expansion; manually review before repair",
        "tasks": tasks,
        "rejected": rejected,
        "vlm_usage": response.get("usage", {}),
    }
    (output_dir / "background_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"tasks": len(tasks), "rejected": rejected, "output": str(output_dir)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-regions", type=int, default=20)
    args = parser.parse_args()
    survey_background(args.image, args.output_dir, args.max_regions)
