from dataclasses import dataclass
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageStat

from data.transforms import ExactImageTransform
from modeling.infer import AnnotationRenderer


BOX_PATTERN = re.compile(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),(.)<\|box_end\|>")
AUTO_CALL_TOKEN_EQUIVALENT = 1024


@dataclass(frozen=True)
class ROIBox:
    x1: int
    y1: int
    x2: int
    y2: int
    char: str


@dataclass(frozen=True)
class ROITask:
    roi_id: str
    original_size: tuple[int, int]
    crop_xyxy: tuple[int, int, int, int]
    generation_size: tuple[int, int]
    boxes_global_px: tuple[ROIBox, ...]
    boxes_local_px: tuple[ROIBox, ...]


@dataclass(frozen=True)
class ROIPlan:
    original_size: tuple[int, int]
    boxes: tuple[ROIBox, ...]
    tasks: tuple[ROITask, ...]
    mode: str
    estimated_tokens: int

    def to_dict(self):
        return {
            "original_size": list(self.original_size),
            "mode": self.mode,
            "estimated_tokens": self.estimated_tokens,
            "tasks": [
                {
                    "roi_id": task.roi_id,
                    "original_size": list(task.original_size),
                    "crop_xyxy": list(task.crop_xyxy),
                    "generation_size": list(task.generation_size),
                    "padding_ltrb": [
                        0,
                        0,
                        max(0, task.crop_xyxy[2] - task.original_size[0]),
                        max(0, task.crop_xyxy[3] - task.original_size[1]),
                    ],
                    "mode": "local",
                    "edit_mask_path": f"{task.roi_id}/edit_mask.png",
                    "boxes_global_px": [
                        [box.x1, box.y1, box.x2, box.y2, box.char]
                        for box in task.boxes_global_px
                    ],
                    "boxes_local_px": [
                        [box.x1, box.y1, box.x2, box.y2, box.char]
                        for box in task.boxes_local_px
                    ],
                }
                for task in self.tasks
            ],
        }


def parse_text_merge(
    text_merge: str,
    image_size: tuple[int, int],
    annotation_renderer=None,
) -> tuple[ROIBox, ...]:
    width, height = image_size
    final_marker = text_merge.rfind("这张古籍图像")
    if final_marker >= 0:
        text_merge = text_merge[final_marker:]

    matches = list(BOX_PATTERN.finditer(text_merge))
    if text_merge.count("<|box_start|>") != len(matches):
        raise ValueError("text_merge contains a malformed character box")
    if annotation_renderer is not None:
        annotations = annotation_renderer.parse_stepref_annotations(text_merge, image_size)
        return tuple(ROIBox(*annotation) for annotation in annotations)

    boxes = {}
    for match in matches:
        coords = tuple(int(match.group(index)) for index in range(1, 5))
        char = match.group(5).strip()
        if any(coord < 0 or coord > 1000 for coord in coords) or not char:
            print(f"[roi-plan] skipping invalid annotation: {match.group(0)}", flush=True)
            continue
        x1, y1, x2, y2 = int(coords[0] * width / 1000), int(coords[1] * height / 1000), int(coords[2] * width / 1000), int(coords[3] * height / 1000)
        x1, y1, x2, y2 = x1 - 2, y1 - 2, x2 + 2, y2 + 2
        x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
        if x1 < x2 and y1 < y2:
            boxes[(x1, y1, x2, y2, char)] = ROIBox(x1, y1, x2, y2, char)
        else:
            print(f"[roi-plan] skipping empty or reversed annotation: {match.group(0)}", flush=True)

    if not boxes and matches:
        raise ValueError("text_merge contains no valid in-bounds character boxes")
    return tuple(boxes[key] for key in sorted(boxes))


def _touches(a: ROIBox, b: ROIBox, context: int) -> bool:
    return not (
        a.x2 + context < b.x1
        or b.x2 + context < a.x1
        or a.y2 + context < b.y1
        or b.y2 + context < a.y1
    )


def _crop_for_group(group: list[ROIBox], image_size: tuple[int, int], size: int, context: int):
    width, height = image_size
    x1 = min(box.x1 for box in group) - context
    y1 = min(box.y1 for box in group) - context
    x2 = max(box.x2 for box in group) + context
    y2 = max(box.y2 for box in group) + context
    if x2 - x1 > size or y2 - y1 > size:
        return None

    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    left = min(max(0, center_x - size // 2), max(0, width - size))
    top = min(max(0, center_y - size // 2), max(0, height - size))
    return left, top, left + size, top + size


def _fit_group(group, image_size, roi_size, context):
    for size in (roi_size, 768, 1024):
        if size < roi_size:
            continue
        crop = _crop_for_group(group, image_size, size, context)
        if crop is not None:
            return size, crop
    return None


def _group_boxes(boxes, image_size, roi_size, context):
    groups = []
    for box in sorted(boxes, key=lambda item: (item.y1, item.x1, item.y2, item.x2)):
        candidates = []
        for index, group in enumerate(groups):
            if not any(_touches(box, member, context) for member in group):
                continue
            fit = _fit_group(group + [box], image_size, roi_size, context)
            if fit is None:
                continue
            size, _ = fit
            center_x = sum(member.x1 + member.x2 for member in group) / (2 * len(group))
            center_y = sum(member.y1 + member.y2 for member in group) / (2 * len(group))
            distance = (box.x1 + box.x2 - 2 * center_x) ** 2 + (box.y1 + box.y2 - 2 * center_y) ** 2
            candidates.append((size, distance, index))
        if candidates:
            groups[min(candidates)[2]].append(box)
        else:
            if _fit_group([box], image_size, roi_size, context) is None:
                raise ValueError(f"character box cannot fit in a 1024px ROI: {box}")
            groups.append([box])
    return groups


def plan_rois(
    image_size: tuple[int, int],
    text_merge: str,
    roi_size: int = 512,
    context: int = 48,
    mode: str = "local",
    full_generation_size: tuple[int, int] | None = None,
    annotation_renderer=None,
) -> ROIPlan:
    if roi_size not in (512, 768, 1024):
        raise ValueError("roi_size must be 512, 768, or 1024")
    if mode not in ("local", "full", "auto"):
        raise ValueError("mode must be local, full, or auto")
    if context < 0:
        raise ValueError("context must be non-negative")

    boxes = parse_text_merge(text_merge, image_size, annotation_renderer)
    tasks = []
    for group in _group_boxes(boxes, image_size, roi_size, context):
        size, crop = _fit_group(group, image_size, roi_size, context)

        local_boxes = tuple(
            ROIBox(box.x1 - crop[0], box.y1 - crop[1], box.x2 - crop[0], box.y2 - crop[1], box.char)
            for box in group
        )
        if any(
            box.x1 < 0 or box.y1 < 0 or box.x2 > size or box.y2 > size
            for box in local_boxes
        ):
            raise RuntimeError("ROI crop does not fully contain its character boxes")
        tasks.append(
            ROITask(
                f"page_roi_{len(tasks):03d}", image_size, crop, (size, size), tuple(group), local_boxes
            )
        )

    estimated_tokens = sum(width * height // 256 for width, height in (task.generation_size for task in tasks))
    selected = "local" if mode == "auto" else mode
    full_size = full_generation_size or image_size
    full_tokens = math.ceil(full_size[0] * full_size[1] / 256)
    local_cost = estimated_tokens + len(tasks) * AUTO_CALL_TOKEN_EQUIVALENT
    full_cost = full_tokens + AUTO_CALL_TOKEN_EQUIVALENT
    if mode == "auto" and local_cost >= full_cost:
        selected = "full"
    return ROIPlan(image_size, boxes, tuple(tasks), selected, estimated_tokens)


def _pad_crop(image: Image.Image, crop_xyxy: tuple[int, int, int, int]) -> Image.Image:
    left, top, right, bottom = crop_xyxy
    width, height = image.size
    crop = image.crop((max(0, left), max(0, top), min(width, right), min(height, bottom)))
    padding = (max(0, -left), max(0, -top), max(0, right - width), max(0, bottom - height))
    return ImageOps.expand(crop, padding, fill=0)


def _edit_mask(
    task: ROITask,
    width: int,
    height: int,
    border: int,
    feather: int,
) -> Image.Image:
    if border < 0 or feather < 0:
        raise ValueError("mask border and feather must be non-negative")
    allowed = Image.new("L", (width, height), 0)
    core = Image.new("L", (width, height), 0)
    allowed_draw = ImageDraw.Draw(allowed)
    core_draw = ImageDraw.Draw(core)
    for box in task.boxes_local_px:
        allowed_draw.rectangle(
            (
                max(0, box.x1 - border - feather),
                max(0, box.y1 - border - feather),
                min(width - 1, box.x2 + border + feather),
                min(height - 1, box.y2 + border + feather),
            ),
            fill=255,
        )
        core_draw.rectangle(
            (
                max(0, box.x1 - border),
                max(0, box.y1 - border),
                min(width - 1, box.x2 + border),
                min(height - 1, box.y2 + border),
            ),
            fill=255,
        )
    if not feather:
        return core
    blurred = core.filter(ImageFilter.GaussianBlur(radius=max(1, feather / 2)))
    return ImageChops.multiply(blurred, allowed)


def _exclusive_edit_masks(tasks, image_size, border, feather):
    occupied = Image.new("L", image_size, 0)
    masks = {}
    for task in tasks:
        candidate = _edit_mask(task, *task.generation_size, border, feather)
        x, y, _, _ = task.crop_xyxy
        global_candidate = Image.new("L", image_size, 0)
        global_candidate.paste(candidate, (x, y))
        unoccupied = occupied.point(lambda value: 0 if value else 255)
        global_mask = ImageChops.multiply(global_candidate, unoccupied)
        masks[task.roi_id] = global_mask.crop(task.crop_xyxy)
        occupied = ImageChops.lighter(occupied, global_mask)
    return masks


def _local_condition(inferencer, image_internal: Image.Image, task: ROITask, mask_hint=True):
    crop = _pad_crop(image_internal, task.crop_xyxy).convert("RGB")
    if crop.size != task.generation_size:
        raise RuntimeError(f"ROI crop shape mismatch: {crop.size} != {task.generation_size}")
    if mask_hint is False or mask_hint == "unmarked":
        return crop, crop.copy()
    if mask_hint in ("blue", "blue_line", "black", "black_fill"):
        overlay = Image.new("RGBA", crop.size)
        draw = ImageDraw.Draw(overlay)
        blue = (100, 150, 255, 220)
        edge = (0, 0, 0, 220) if mask_hint in ("black", "black_fill") else blue
        for box in task.boxes_local_px:
            bounds = (box.x1, box.y1, box.x2, box.y2)
            if mask_hint == "blue":
                draw.rectangle(bounds, fill=blue, outline=(255, 255, 255, 220), width=2)
            elif mask_hint == "black_fill":
                draw.rectangle(bounds, fill=edge, outline=(255, 255, 255, 220), width=2)
            else:
                draw.rectangle(bounds, outline=edge, width=2)
        return crop, Image.alpha_composite(crop.convert("RGBA"), overlay).convert("RGB")
    if mask_hint is not True:
        raise ValueError(f"Unknown ROI hint: {mask_hint}")
    annotations = [(box.x1, box.y1, box.x2, box.y2, box.char) for box in task.boxes_local_px]
    condition = inferencer.anno_render.create_comparison_image(crop, annotations)
    return crop, condition


def _local_instruction(task: ROITask) -> str:
    targets = "；".join(
        f"({box.x1},{box.y1},{box.x2},{box.y2})应为“{box.char}”"
        for box in task.boxes_local_px
    )
    return (
        "图1是局部拓片。请直接根据文字目标及其ROI像素坐标修复对应残损字符，"
        "参考框内残存笔画和周围完好碑字恢复目标字形与书风；不要在输出上画框、色块、灰底或额外字符。"
        f"目标坐标与字符：{targets}。只修复这些字符的实际笔画缺损，保护其他完整文字与底纹。"
    )


def _match_source_palette(image: Image.Image, generated: Image.Image) -> Image.Image:
    grayscale = image.convert("L").convert("RGB")
    source_chroma = max(
        channel[1]
        for channel in ImageStat.Stat(ImageChops.difference(image.convert("RGB"), grayscale)).extrema
    )
    if source_chroma <= 8:
        return generated.convert("L").convert("RGB")
    return generated


def _align_roi_tone(
    source: Image.Image,
    generated: Image.Image,
    edit_mask: Image.Image,
) -> Image.Image:
    """Align generated ROI brightness/contrast to source using unmasked pixels."""
    src_arr = np.asarray(source.convert("RGB"), dtype=np.float32)
    gen_arr = np.asarray(generated.convert("RGB"), dtype=np.float32)
    keep = np.asarray(edit_mask.convert("L")) == 0
    if keep.sum() < 64:
        return generated
    aligned = gen_arr.copy()
    for ch in range(3):
        src_vals = src_arr[:, :, ch][keep]
        gen_vals = gen_arr[:, :, ch][keep]
        gen_std = float(gen_vals.std())
        if gen_std < 1e-3:
            aligned[:, :, ch] = np.clip(gen_arr[:, :, ch] - float(gen_vals.mean()) + float(src_vals.mean()), 0, 255)
        else:
            scale = float(src_vals.std()) / gen_std
            scale = min(max(scale, 0.5), 2.0)
            aligned[:, :, ch] = np.clip(
                (gen_arr[:, :, ch] - float(gen_vals.mean())) * scale + float(src_vals.mean()),
                0,
                255,
            )
    return Image.fromarray(aligned.astype(np.uint8))


def _generate_roi(
    inferencer,
    image_internal: Image.Image,
    task: ROITask,
    num_timesteps: int,
    seed: int,
    mask_hint=True,
    latent_inpaint: bool = False,
    edit_mask: Image.Image | None = None,
):
    crop, condition = _local_condition(inferencer, image_internal, task, mask_hint)
    transform = ExactImageTransform(task.generation_size[0], 16)
    use_trained_prompt = mask_hint is True
    inpaint_kwargs = {}
    if latent_inpaint and edit_mask is not None:
        inpaint_kwargs = {
            "inpaint_source_image": crop,
            "inpaint_mask_image": edit_mask,
        }
    generated = inferencer.run_ar_conditioned_image(
        condition,
        generation_size=task.generation_size,
        vae_transform=transform,
        num_timesteps=num_timesteps,
        seed=seed,
        instruction=None if use_trained_prompt else _local_instruction(task),
        completion_instruction=(
            None
            if use_trained_prompt
            else "我将依据坐标和文字目标恢复受损笔画，不添加框外字符，也不改动未标记区域。"
        ),
        **inpaint_kwargs,
    ).convert("RGB")
    blended_source = _match_source_palette(crop, generated)
    return crop, condition, generated, blended_source


def _make_full_renderer(inferencer, hint_style: str = "blue"):
    if hint_style == "blue":
        return inferencer.anno_render
    if hint_style == "black_fill":
        return AnnotationRenderer(
            opacity=220,
            font_size=42,
            mask_color=(0, 0, 0),
            text_color=(255, 255, 255),
            mask_shape="square",
            text_bold=True,
            bold_strength=1,
        )
    if hint_style == "black_outline":
        return AnnotationRenderer(
            opacity=220,
            font_size=42,
            mask_color=(0, 0, 0),
            text_color=(0, 0, 0),
            mask_shape="square",
            text_bold=True,
            bold_strength=1,
            fill_opacity=0,
            outline_color=(0, 0, 0),
        )
    raise ValueError(f"Unknown full AR hint_style: {hint_style!r}")


def run_ar(
    inferencer,
    image_internal: Image.Image,
    annotations: str,
    roi: ROITask | None = None,
    generation_size: tuple[int, int] | None = None,
    num_timesteps: int = 50,
    seed: int = 42,
    mask_hint: bool | str = True,
    hint_style: str = "blue",
):
    if roi is not None:
        if roi.original_size != image_internal.size:
            raise ValueError(f"ROI was planned for {roi.original_size}, got image {image_internal.size}")
        if generation_size is not None and generation_size != roi.generation_size:
            raise ValueError(f"generation_size {generation_size} does not match ROI {roi.generation_size}")
        cached_boxes = set(parse_text_merge(annotations, image_internal.size, inferencer.anno_render))
        if not set(roi.boxes_global_px).issubset(cached_boxes):
            raise ValueError("ROI annotations do not match the supplied cached text_merge")
        return _generate_roi(inferencer, image_internal, roi, num_timesteps, seed, mask_hint)[2]

    final_start = annotations.rfind("这张古籍图像")
    if final_start >= 0:
        annotations = annotations[final_start:]
    renderer = _make_full_renderer(inferencer, hint_style)
    parsed = renderer.parse_stepref_annotations(annotations, image_internal.size)
    condition = renderer.create_comparison_image(image_internal, parsed)
    transform = None
    if generation_size is not None:
        if generation_size[0] != generation_size[1]:
            raise ValueError("explicit AR generation_size must be square")
        transform = ExactImageTransform(generation_size[0], 16)
    return inferencer.run_ar_conditioned_image(
        condition,
        generation_size=generation_size,
        vae_transform=transform,
        num_timesteps=num_timesteps,
        seed=seed,
    )


def run_full_cached_ar(
    inferencer,
    image_internal: Image.Image,
    text_merge: str,
    num_timesteps: int = 50,
    seed: int | None = None,
    hint_style: str = "blue",
):
    return run_ar(
        inferencer,
        image_internal,
        text_merge,
        num_timesteps=num_timesteps,
        seed=seed,
        hint_style=hint_style,
    )


def run_cached_ar(
    inferencer,
    image_internal: Image.Image,
    text_merge: str,
    output_dir: str | None = None,
    mode: str = "auto",
    roi_size: int = 512,
    num_timesteps: int = 50,
    seed: int = 42,
    mask_border: int = 2,
    mask_feather: int = 6,
    mask_hint: bool = True,
    context: int = 48,
    tone_align: bool = True,
    hint_style: str = "blue",
    latent_inpaint: bool = False,
):
    full_size = inferencer.vae_transform_gen.resize_transform(image_internal).size
    plan = plan_rois(
        image_internal.size,
        text_merge,
        roi_size,
        context=context,
        mode=mode,
        full_generation_size=full_size,
        annotation_renderer=inferencer.anno_render,
    )
    root = Path(output_dir) if output_dir else None
    if root:
        root.mkdir(parents=True, exist_ok=True)
        (root / "roi_plan.json").write_text(
            json.dumps(plan.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if plan.mode == "full":
        generated = run_full_cached_ar(
            inferencer, image_internal, text_merge, num_timesteps, seed, hint_style=hint_style
        )
        if root:
            generated.save(root / "raw_generated_full.png")
            generated.save(root / "full_composite.png")
        return generated, plan

    composite = image_internal.copy().convert("RGB")
    masks = _exclusive_edit_masks(
        plan.tasks, image_internal.size, mask_border, mask_feather
    )

    for index, task in enumerate(plan.tasks):
        mask = masks[task.roi_id]
        original, condition, generated, blended_source = _generate_roi(
            inferencer,
            image_internal,
            task,
            num_timesteps,
            seed + index,
            mask_hint,
            latent_inpaint=latent_inpaint,
            edit_mask=mask,
        )
        x, y, _, _ = task.crop_xyxy
        if tone_align and mask_hint is True:
            blended_source = _align_roi_tone(original, blended_source, mask)
        blended = Image.composite(blended_source, original, mask)
        composite.paste(blended_source, (x, y), mask)

        if root:
            roi_dir = root / task.roi_id
            roi_dir.mkdir(parents=True, exist_ok=True)
            original.save(roi_dir / "original.png")
            condition.save(roi_dir / "annotated_condition.png")
            generated.save(roi_dir / "raw_generated_roi.png")
            if mask_hint is not True:
                (roi_dir / "instruction.txt").write_text(_local_instruction(task), encoding="utf-8")
            if blended_source is not generated:
                blended_source.save(roi_dir / "palette_matched_roi.png")
            mask.save(roi_dir / "edit_mask.png")
            blended.save(roi_dir / "blended_roi.png")

    if root:
        composite.save(root / "full_composite.png")
    return composite, plan


