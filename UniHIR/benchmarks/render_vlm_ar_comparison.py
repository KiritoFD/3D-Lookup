"""Compose VLM-ledger AR vs original-pipeline AR comparison montage and stats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont


def _font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _changed_pixels(a: Image.Image, b: Image.Image) -> int:
    diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
    arr = np.asarray(diff)
    return int(np.any(arr != 0, axis=2).sum())


def _outside_mask_changes(before: Image.Image, after: Image.Image, debug_dir: Path, output: Path) -> dict:
    plan_path = debug_dir / "roi_plan.json"
    if not plan_path.exists():
        return {}
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    width, height = before.size
    union = Image.new("L", before.size, 0)
    for task in plan.get("tasks", []):
        mask_path = debug_dir / task["roi_id"] / "edit_mask.png"
        if not mask_path.exists():
            continue
        mask = Image.open(mask_path).convert("L")
        crop = task["crop_xyxy"]
        paste_x, paste_y = max(0, crop[0]), max(0, crop[1])
        region = union.crop((paste_x, paste_y, paste_x + mask.width, paste_y + mask.height))
        union.paste(ImageChops.lighter(region, mask), (paste_x, paste_y))
    mask_arr = np.asarray(union) > 0
    diff_arr = np.asarray(ImageChops.difference(before.convert("RGB"), after.convert("RGB")))
    changed = np.any(diff_arr != 0, axis=2)
    outside = int((changed & ~mask_arr).sum())
    return {
        "edit_mask_pixels": int(mask_arr.sum()),
        "changed_pixels": int(changed.sum()),
        "changed_outside_edit_mask": outside,
        "rois": len(plan.get("tasks", [])),
        "estimated_tokens": plan.get("estimated_tokens"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--original-full", type=Path, required=True)
    ap.add_argument("--original-local", type=Path, required=True)
    ap.add_argument("--vlm-full", type=Path, required=True)
    ap.add_argument("--vlm-local-a", type=Path)
    ap.add_argument("--vlm-local-b", type=Path)
    ap.add_argument("--ledger", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    panels = [
        ("修复前（原始拓片）", args.before),
        ("原 Pipeline Full AR（128框）", args.original_full),
        ("原 Pipeline Local AR（128框/20 ROI）", args.original_local),
        ("VLM v5 Full AR（39框）", args.vlm_full),
    ]
    if args.vlm_local_a:
        panels.append(("VLM v5 Local Phase A（39框）", args.vlm_local_a))
    if args.vlm_local_b:
        panels.append(("VLM v5 Local Phase B（39框）", args.vlm_local_b))
    images = [Image.open(path).convert("RGB") for _, path in panels]
    if len({image.size for image in images}) != 1:
        raise ValueError(f"panels must share size: {[image.size for image in images]}")
    source = images[0]

    stats = {"source_size": list(source.size), "panels": {}}
    for label, path in panels:
        idx = [p[0] for p in panels].index(label)
        stats["panels"][path.name] = {
            "label": label,
            "changed_pixels_vs_before": _changed_pixels(source, images[idx]),
        }
    vlm_debug = args.vlm_full.parent
    for mode, debug_name in (
        ("vlm_local_phase_a.png", "local_phase_a_debug"),
        ("vlm_local_phase_b.png", "local_phase_b_debug"),
    ):
        if mode in stats["panels"]:
            stats["panels"][mode].update(
                _outside_mask_changes(source, Image.open(vlm_debug / mode).convert("RGB"), vlm_debug / debug_name, out)
            )
    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    accepted = [s for s in ledger["slots"] if s.get("disposition") == "submit"]
    stats["vlm_accepted_slots"] = len(accepted)
    stats["vlm_chars"] = "".join(s.get("recovered_character") or "□" for s in accepted)
    (out / "comparison_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    boxes = [s["bbox"] for s in accepted if s.get("bbox")]
    targets = ((0.08, 0.28), (0.42, 0.48), (0.72, 0.58), (0.88, 0.78))
    chosen = []
    for fx, fy in targets:
        box = min(
            boxes,
            key=lambda item: (
                (item[0] + item[2]) / 2 - source.width * fx
            ) ** 2
            + ((item[1] + item[3]) / 2 - source.height * fy) ** 2,
        )
        if box not in chosen:
            chosen.append(box)

    ncols = len(panels)
    font = _font(24, bold=True)
    small_font = _font(18)
    panel_w = 420
    panel_h = int(round(panel_w * source.height / source.width))
    gap = 14
    title_h = 56
    row_h = 250
    canvas = Image.new(
        "RGB",
        (panel_w * ncols + gap * (ncols + 1), title_h + panel_h + gap + len(chosen) * row_h),
        "#f8f8f8",
    )
    draw = ImageDraw.Draw(canvas)
    for index, ((label, _), image) in enumerate(zip(panels, images)):
        x = gap + index * (panel_w + gap)
        draw.text((x, 12), label, font=font, fill="#202020")
        canvas.paste(image.resize((panel_w, panel_h), Image.Resampling.LANCZOS), (x, title_h))

    detail_names = []
    for row, box in enumerate(chosen):
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        side = 220
        left = max(0, min(source.width - side, cx - side // 2))
        top = max(0, min(source.height - side, cy - side // 2))
        y = title_h + panel_h + gap + row * row_h
        slot = next(s for s in accepted if s.get("bbox") == box)
        draw.text(
            (gap, y),
            f"同一字格放大：{slot.get('recovered_character')} / cell {slot.get('cell_id')} / bbox {box}",
            font=small_font,
            fill="#202020",
        )
        crop_names = []
        for index, (label, path) in enumerate(panels):
            x = gap + index * (panel_w + gap)
            crop = images[index].crop((left, top, left + side, top + side)).resize(
                (panel_w, 220), Image.Resampling.LANCZOS
            )
            canvas.paste(crop, (x, y + 30))
            rect = (
                x + (box[0] - left) * panel_w / side,
                y + 30 + (box[1] - top) * 220 / side,
                x + (box[2] - left) * panel_w / side,
                y + 30 + (box[3] - top) * 220 / side,
            )
            ImageDraw.Draw(canvas).rectangle(rect, outline=(255, 170, 0), width=3)
            crop_path = out / f"crop_{row}_{path.stem}.png"
            images[index].crop((left, top, left + side, top + side)).save(crop_path)
            crop_names.append(crop_path.name)
        detail_names.append((slot, crop_names))

    canvas.save(out / "comparison_before_original_vlm_ar.png")
    sections = "".join(
        f'<section><h2>{label}</h2><img src="{path.name}" /></section>'
        for label, path in panels
    )
    details = "".join(
        f'<section><h3>同一字格放大 {slot.get("recovered_character")} ({slot.get("cell_id")})</h3>'
        + "".join(f'<img src="{name}" />' for name in names)
        + "</section>"
        for slot, names in detail_names
    )
    html = (
        '<!doctype html><meta charset="utf-8"><style>'
        'body{font:15px Arial,sans-serif;margin:24px;color:#222}'
        '.grid,.detail{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}'
        'section{min-width:0}img{width:100%;height:auto}h2,h3{font-size:15px}</style>'
        '<h1>UniHIR VLM v5 下游 AR vs 原 Pipeline</h1>'
        f'<p>同一原生损毁拓片，50 Flow steps，seed=42；VLM ledger: {args.ledger.name}；'
        f'accepted={len(accepted)}。指标：{json.dumps(stats["panels"], ensure_ascii=False)}</p>'
        f'<div class="grid">{sections}</div><h2>同一字格放大</h2><div class="detail">{details}</div>'
    )
    (out / "comparison.html").write_text(html, encoding="utf-8")
    print(out / "comparison_before_original_vlm_ar.png")


if __name__ == "__main__":
    main()
