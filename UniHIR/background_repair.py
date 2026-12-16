from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps

from data.transforms import ExactImageTransform
from local_ar import _match_source_palette, _pad_crop


@dataclass(frozen=True)
class BackgroundRepairTask:
    task_id: str
    category: str
    instruction: str
    crop_xyxy: tuple[int, int, int, int]
    generation_size: tuple[int, int]
    mask: Image.Image
    reference_xyxy: tuple[int, int, int, int] | None


def _box(value, image_size, field):
    if len(value) != 4:
        raise ValueError(f"{field} must be [x1,y1,x2,y2]")
    x1, y1, x2, y2 = (int(coord) for coord in value)
    width, height = image_size
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"{field} is outside the source image: {value}")
    return x1, y1, x2, y2


def _crop_for_box(box, image_size, size, context):
    width, height = image_size
    x1, y1, x2, y2 = box
    if x2 - x1 + 2 * context > size or y2 - y1 + 2 * context > size:
        return None
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    left = min(max(0, cx - size // 2), max(0, width - size))
    top = min(max(0, cy - size // 2), max(0, height - size))
    return left, top, left + size, top + size


def _make_task(item, manifest_dir, image_size, protection, roi_size, context):
    task_id = item["id"]
    category = item["category"]
    instruction = item["instruction"].strip()
    if not task_id or not category or not instruction:
        raise ValueError("background task id, category and instruction must be non-empty")

    mask_path = manifest_dir / item["mask"]
    mask = Image.open(mask_path).convert("L")
    if mask.size != image_size:
        raise ValueError(f"mask {mask_path} has size {mask.size}, expected {image_size}")
    mask = mask.point(lambda value: 255 if value else 0)
    bbox = mask.getbbox()
    if bbox is None:
        raise ValueError(f"background mask is empty: {mask_path}")
    if ImageChops.multiply(mask, protection).getbbox():
        raise ValueError(f"background task {task_id} overlaps protected text")

    crop = None
    size = roi_size
    for candidate in (roi_size, 768, 1024):
        if candidate < size:
            continue
        crop = _crop_for_box(bbox, image_size, candidate, context)
        if crop is not None:
            size = candidate
            break
    if crop is None:
        raise ValueError(f"background task {task_id} does not fit a 1024px ROI")

    reference = item.get("reference_bbox_xyxy")
    if reference is not None:
        reference = _box(reference, image_size, f"{task_id}.reference_bbox_xyxy")
        reference_mask = Image.new("L", image_size, 0)
        ImageDraw.Draw(reference_mask).rectangle(reference, fill=255)
        if ImageChops.multiply(reference_mask, ImageChops.lighter(mask, protection)).getbbox():
            raise ValueError(f"background task {task_id} reference overlaps damage or protected text")

    x, y, _, _ = crop
    local_mask = _pad_crop(mask, crop)
    return BackgroundRepairTask(
        task_id, category, instruction, crop, (size, size), local_mask, reference
    )


def load_background_manifest(
    manifest_path: str | Path,
    image_size: tuple[int, int],
    *,
    roi_size: int = 512,
    context: int = 48,
):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["image_size"] != list(image_size):
        raise ValueError(f"manifest image_size {manifest['image_size']} != source {list(image_size)}")
    protection_path = manifest_path.parent / manifest["text_protection_mask"]
    protection = Image.open(protection_path).convert("L")
    if protection.size != image_size:
        raise ValueError(f"text protection mask has size {protection.size}, expected {image_size}")
    protection = protection.point(lambda value: 255 if value else 0)
    task_ids = [item["id"] for item in manifest["tasks"]]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("background task ids must be unique")
    if manifest.get("status") != "approved":
        raise ValueError("background manifest must be approved after reviewing every proposed mask")
    tasks = tuple(
        _make_task(item, manifest_path.parent, image_size, protection, roi_size, context)
        for item in manifest["tasks"]
    )
    return tasks, protection


def _condition_image(source: Image.Image, mask: Image.Image) -> Image.Image:
    overlay = Image.new("RGB", source.size, (100, 150, 255))
    return Image.composite(overlay, source.convert("RGB"), mask)


def _reference_crop(source, task):
    if task.reference_xyxy is None:
        return None
    left, top, right, bottom = task.reference_xyxy
    ref = source.crop((left, top, right, bottom))
    width, height = ref.size
    size = task.generation_size[0]
    side = min(width, height)
    x = max(0, (width - side) // 2)
    y = max(0, (height - side) // 2)
    square = ref.crop((x, y, x + side, y + side))
    if square.size == (size, size):
        return square
    method = Image.Resampling.NEAREST if square.width < size or square.height < size else Image.Resampling.BICUBIC
    return ImageOps.fit(square, (size, size), method=method)


def _traditional_inpaint(source: Image.Image, mask: Image.Image) -> Image.Image:
    source_array = np.asarray(source.convert("RGB"))
    mask_array = np.asarray(mask, dtype=np.uint8)
    filled = cv2.inpaint(source_array, mask_array, 5, cv2.INPAINT_TELEA)
    return Image.fromarray(filled)


def _generation_instruction(task, caption_guided):
    base = (
        "修复图1蓝色标记的非文字碑面区域。只延续邻近石材的原有底纹与明暗，"
        "不要生成文字、笔画、符号或新的边框；严格保留所有未遮罩区域。"
    )
    if task.reference_xyxy is not None:
        base += "图2是同一拓片的完好参考纹理，只参考其石材颗粒和底色，不复制其中的字符。"
    if caption_guided:
        base += f"损伤类别：{task.category}。区域说明与修复要求：{task.instruction}"
    return base


def run_background_repair(
    inferencer,
    source_internal: Image.Image,
    tasks: tuple[BackgroundRepairTask, ...],
    text_protection: Image.Image,
    *,
    method: str,
    output_dir: str | Path,
    num_timesteps: int = 50,
    seed: int = 42,
):
    if method not in ("traditional", "bagel_fixed", "bagel_caption"):
        raise ValueError(f"unknown background repair method: {method}")
    if text_protection.size != source_internal.size:
        raise ValueError("text protection mask size must equal source image size")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    composite = source_internal.convert("RGB").copy()
    global_mask = Image.new("L", source_internal.size, 0)
    report = {"method": method, "tasks": []}

    for index, task in enumerate(tasks):
        x, y, right, bottom = task.crop_xyxy
        original = source_internal.crop(task.crop_xyxy).convert("RGB")
        mask = task.mask
        local_protection = text_protection.crop(task.crop_xyxy)
        if mask.size != task.generation_size or ImageChops.multiply(mask, local_protection).getbbox():
            raise ValueError(f"background task {task.task_id} has invalid local/protected mask")
        global_task_mask = Image.new("L", source_internal.size, 0)
        global_task_mask.paste(mask, (x, y))
        if ImageChops.multiply(global_mask, global_task_mask).getbbox():
            raise ValueError(f"background task {task.task_id} overlaps another repair task")
        global_mask = ImageChops.lighter(global_mask, global_task_mask)

        condition = _condition_image(original, mask)
        reference = _reference_crop(source_internal, task)
        transform = ExactImageTransform(task.generation_size[0], 16)
        if method == "traditional":
            generated = _traditional_inpaint(original, mask)
        else:
            generated = inferencer.run_ar_conditioned_image(
                condition,
                generation_size=task.generation_size,
                vae_transform=transform,
                num_timesteps=num_timesteps,
                seed=seed + index,
                instruction=_generation_instruction(task, method == "bagel_caption"),
                completion_instruction="我将只修复蓝色标记的非文字底纹区域，并保留所有未遮罩内容。",
                reference_image=reference,
            ).convert("RGB")

        generated = _match_source_palette(original, generated)
        blended = Image.composite(generated, original, mask)
        composite.paste(blended, (x, y))
        task_dir = output_dir / task.task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        original.save(task_dir / "original.png")
        condition.save(task_dir / "annotated_condition.png")
        mask.save(task_dir / "damage_mask.png")
        if reference is not None:
            reference.save(task_dir / "reference.png")
        generated.save(task_dir / "generated.png")
        blended.save(task_dir / "blended.png")
        report["tasks"].append({
            "id": task.task_id,
            "category": task.category,
            "instruction": task.instruction,
            "crop_xyxy": list(task.crop_xyxy),
            "generation_size": list(task.generation_size),
            "masked_pixels": int(np.asarray(mask).astype(bool).sum()),
        })

    if ImageChops.multiply(global_mask, text_protection).getbbox():
        raise RuntimeError("background output would edit the protected text mask")
    composite.save(output_dir / "composite.png")
    (output_dir / "tasks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return composite, report
