from dataclasses import dataclass

import json
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

from data.transforms import ExactImageTransform
from local_ar import ROIBox, ROITask, _edit_mask, _pad_crop


@dataclass(frozen=True)
class RepairROI:
    roi_id: str
    repair_type: str
    crop_xyxy: tuple[int, int, int, int]
    generation_size: tuple[int, int]
    text_roi_ids: tuple[str, ...]
    background_task_ids: tuple[str, ...]


def _intersects(a, b, margin=0):
    return not (
        a[2] + margin < b[0]
        or b[2] + margin < a[0]
        or a[3] + margin < b[1]
        or b[3] + margin < a[1]
    )


def _crop_for_bounds(bounds, image_size, context):
    width, height = image_size
    x1 = min(box[0] for box in bounds) - context
    y1 = min(box[1] for box in bounds) - context
    x2 = max(box[2] for box in bounds) + context
    y2 = max(box[3] for box in bounds) + context
    for size in (512, 768, 1024):
        if x2 - x1 > size or y2 - y1 > size:
            continue
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        left = min(max(0, cx - size // 2), max(0, width - size))
        top = min(max(0, cy - size // 2), max(0, height - size))
        return (left, top, left + size, top + size), size
    return None


def _group_bounds(group, background_by_id):
    bounds = [
        (box.x1, box.y1, box.x2, box.y2)
        for task in group["text"]
        for box in task.boxes_global_px
    ]
    for task_id in group["background"]:
        task = background_by_id[task_id]
        x, y, _, _ = task.crop_xyxy
        left, top, right, bottom = task.mask.getbbox()
        bounds.append((x + left, y + top, x + right, y + bottom))
    return bounds


def plan_joint_repairs(image_size, text_plan, background_tasks, context=48):
    """Group character ROIs with nearby non-text damage into text/background/mixed jobs."""
    groups = [{
        "text": [task],
        "background": [],
        "crop": task.crop_xyxy,
        "size": task.generation_size[0],
    } for task in text_plan.tasks]
    unassigned = []
    background_by_id = {task.task_id: task for task in background_tasks}

    for background in background_tasks:
        local_bbox = background.mask.getbbox()
        if local_bbox is None:
            raise ValueError(f"background task {background.task_id} has an empty mask")
        x, y, _, _ = background.crop_xyxy
        bbox = (x + local_bbox[0], y + local_bbox[1], x + local_bbox[2], y + local_bbox[3])
        candidates = []
        for index, group in enumerate(groups):
            bounds = _group_bounds(group, background_by_id)
            if not any(_intersects(bbox, existing, context) for existing in bounds):
                continue
            merged = _crop_for_bounds(bounds + [bbox], image_size, context)
            if merged is None:
                continue
            crop, size = merged
            center_x, center_y = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
            distance = (center_x - (group["crop"][0] + group["crop"][2]) / 2) ** 2
            distance += (center_y - (group["crop"][1] + group["crop"][3]) / 2) ** 2
            candidates.append((size, distance, index, crop))
        if candidates:
            _, _, index, crop = min(candidates)
            groups[index]["background"].append(background)
            groups[index]["crop"] = crop
            groups[index]["size"] = crop[2] - crop[0]
        else:
            unassigned.append(background)

    result = []
    for group in groups:
        has_text, has_background = bool(group["text"]), bool(group["background"])
        kind = "mixed" if has_text and has_background else "text"
        result.append(RepairROI(
            f"repair_roi_{len(result):03d}",
            kind,
            group["crop"],
            (group["size"], group["size"]),
            tuple(task.roi_id for task in group["text"]),
            tuple(task.task_id for task in group["background"]),
        ))

    for background in unassigned:
        result.append(RepairROI(
            f"repair_roi_{len(result):03d}",
            "background",
            background.crop_xyxy,
            background.generation_size,
            (),
            (background.task_id,),
        ))
    return tuple(result)


def run_joint_repairs(
    inferencer,
    source_internal: Image.Image,
    text_plan,
    background_tasks,
    text_protection: Image.Image,
    *,
    num_timesteps=50,
    seed=42,
    output_dir=None,
):
    """Execute planned text/background ROIs with one BAGEL pass and exact alpha writeback."""
    if text_protection.size != source_internal.size:
        raise ValueError("text protection mask size must match source image")
    background_by_id = {task.task_id: task for task in background_tasks}
    text_by_id = {task.roi_id: task for task in text_plan.tasks}
    plan = plan_joint_repairs(source_internal.size, text_plan, background_tasks)
    protected = text_protection.point(lambda value: 255 if value else 0)
    composite = source_internal.convert("RGB").copy()
    occupied = Image.new("L", source_internal.size, 0)
    root = Path(output_dir) if output_dir else None
    if root:
        root.mkdir(parents=True, exist_ok=True)
    report = []

    for index, roi in enumerate(plan):
        x, y, right, bottom = roi.crop_xyxy
        crop = _pad_crop(source_internal, roi.crop_xyxy).convert("RGB")
        annotations = []
        global_text_boxes = []
        for text_roi_id in roi.text_roi_ids:
            text_task = text_by_id[text_roi_id]
            for box in text_task.boxes_global_px:
                annotations.append((box.x1 - x, box.y1 - y, box.x2 - x, box.y2 - y, box.char))
                global_text_boxes.append(box)
        local_protection = _pad_crop(protected, roi.crop_xyxy)
        bg_mask = Image.new("L", roi.generation_size, 0)
        for task_id in roi.background_task_ids:
            bg_task = background_by_id[task_id]
            bg_x, bg_y, _, _ = bg_task.crop_xyxy
            global_mask = Image.new("L", source_internal.size, 0)
            global_mask.paste(bg_task.mask, (bg_x, bg_y))
            if ImageChops.multiply(global_mask, protected).getbbox():
                raise ValueError(f"background task {task_id} overlaps protected text")
            roi_mask = _pad_crop(global_mask, roi.crop_xyxy)
            bg_mask = ImageChops.lighter(bg_mask, roi_mask)

        if bg_mask.getbbox() and ImageChops.multiply(bg_mask, local_protection).getbbox():
            raise ValueError(f"joint ROI {roi.roi_id} background mask intersects protected text")

        condition = inferencer.anno_render.create_comparison_image(crop, annotations)
        blue = Image.new("RGB", roi.generation_size, (100, 150, 255))
        condition = Image.composite(blue, condition, bg_mask)

        char_boxes = tuple(
            ROIBox(box.x1 - x, box.y1 - y, box.x2 - x, box.y2 - y, box.char)
            for box in global_text_boxes
        )
        local_task = ROITask(
            roi.roi_id,
            roi.generation_size,
            (0, 0, *roi.generation_size),
            roi.generation_size,
            tuple(global_text_boxes),
            char_boxes,
        )
        edit_mask = _edit_mask(local_task, *roi.generation_size, border=2, feather=6)
        if bg_mask.getbbox():
            bg_core = bg_mask.filter(ImageFilter.GaussianBlur(radius=3))
            bg_allowed = bg_mask.filter(ImageFilter.MaxFilter(13))
            bg_alpha = ImageChops.multiply(bg_core, bg_allowed)
            bg_alpha = ImageChops.multiply(
                bg_alpha, local_protection.point(lambda value: 255 - value)
            )
            edit_mask = ImageChops.lighter(edit_mask, bg_alpha)
        if not edit_mask.getbbox():
            continue

        instruction = (
            "修复蓝色区域中的指定文字及其邻接的非文字底纹损伤。"
            "文字目标按蓝色框内渲染字符恢复；底纹区域只延续石材纹理，不生成字符。"
            "严格保留未遮罩区域及所有完好文字。"
        )
        if roi.repair_type == "background":
            descriptions = [background_by_id[key].instruction for key in roi.background_task_ids]
            instruction = "修复蓝色标记的非文字碑面底纹，只延续相邻颗粒与明暗，不生成笔画或字符。" + "。".join(descriptions)
        elif roi.repair_type == "mixed":
            descriptions = [background_by_id[key].instruction for key in roi.background_task_ids]
            instruction += " 背景损伤说明：" + "。".join(descriptions)

        generated = inferencer.run_ar_conditioned_image(
            condition,
            generation_size=roi.generation_size,
            vae_transform=ExactImageTransform(roi.generation_size[0], 16),
            num_timesteps=num_timesteps,
            seed=seed + index,
            instruction=instruction,
            completion_instruction="我将只恢复标注的损伤区域并保留其他内容。",
        ).convert("RGB")
        composite_crop = Image.composite(generated, crop, edit_mask)
        global_mask = Image.new("L", source_internal.size, 0)
        global_mask.paste(edit_mask, (x, y))
        unoccupied = occupied.point(lambda value: 255 - value)
        global_mask = ImageChops.multiply(global_mask, unoccupied)
        roi_alpha = global_mask.crop(roi.crop_xyxy)
        composite.paste(composite_crop, (x, y), roi_alpha)
        occupied = ImageChops.lighter(occupied, global_mask)

        report.append({
            "roi_id": roi.roi_id,
            "repair_type": roi.repair_type,
            "crop_xyxy": list(roi.crop_xyxy),
            "generation_size": list(roi.generation_size),
            "text_tasks": list(roi.text_roi_ids),
            "background_tasks": list(roi.background_task_ids),
        })
        if root:
            roi_dir = root / roi.roi_id
            roi_dir.mkdir(parents=True, exist_ok=True)
            crop.save(roi_dir / "original.png")
            condition.save(roi_dir / "condition.png")
            bg_mask.save(roi_dir / "background_mask.png")
            edit_mask.save(roi_dir / "edit_mask.png")
            generated.save(roi_dir / "generated.png")
            composite_crop.save(roi_dir / "blended.png")

    if root:
        composite.save(root / "composite.png")
        (root / "repair_plan.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return composite, report
