import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description="Compose before/full/local HiR comparison and ROI crops")
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--roi-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    images = [Image.open(path).convert("RGB") for path in (args.before, args.full, args.local)]
    if len({image.size for image in images}) != 1:
        raise ValueError(f"comparison images need identical dimensions: {[image.size for image in images]}")
    source, full, local = images
    plan = json.loads(args.roi_plan.read_text(encoding="utf-8"))
    boxes = [box for task in plan["tasks"] for box in task["boxes_global_px"]]
    targets = ((0.08, 0.28), (0.42, 0.48), (0.72, 0.58), (0.88, 0.78))
    chosen = []
    for fx, fy in targets:
        box = min(
            boxes,
            key=lambda item: (
                (item[0] + item[2]) / 2 - source.width * fx
            ) ** 2 + (
                (item[1] + item[3]) / 2 - source.height * fy
            ) ** 2,
        )
        if box not in chosen:
            chosen.append(box)

    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 28)
    small_font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    labels = ["修复前（原始受损拓片）", "原版 HiR full AR（50步）", "局部 AR（50步）"]
    panel_w = 612
    panel_h = 344
    gap = 18
    detail_h = 264
    title_h = 56
    row_h = 304
    canvas = Image.new(
        "RGB", (panel_w * 3 + gap * 4, title_h + panel_h + gap + len(chosen) * row_h), "#f8f8f8"
    )
    draw = ImageDraw.Draw(canvas)
    for index, (image, label) in enumerate(zip(images, labels)):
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
        draw.text(
            (gap, y),
            f"同一损伤框放大：{box[4]} / bbox {box[0]},{box[1]},{box[2]},{box[3]}",
            font=small_font,
            fill="#202020",
        )
        crop_names = []
        for index, (image, label) in enumerate(zip(images, ("before", "full", "local"))):
            x = gap + index * (panel_w + gap)
            crop = image.crop((left, top, left + side, top + side)).resize(
                (panel_w, detail_h), Image.Resampling.LANCZOS
            )
            canvas.paste(crop, (x, y + 32))
            rect = (
                x + (box[0] - left) * panel_w / side,
                y + 32 + (box[1] - top) * detail_h / side,
                x + (box[2] - left) * panel_w / side,
                y + 32 + (box[3] - top) * detail_h / side,
            )
            ImageDraw.Draw(canvas).rectangle(rect, outline=(255, 170, 0), width=3)
            crop_path = output / f"crop_{row}_{label}.png"
            image.crop((left, top, left + side, top + side)).save(crop_path)
            crop_names.append(crop_path.name)
        detail_names.append((box, crop_names))

    canvas.save(output / "comparison_before_full_local.png")
    sections = "".join(
        f'<section><h2>{label}</h2><img src="{path}" /></section>'
        for label, path in zip(labels, (args.before.name, args.full.name, args.local.name))
    )
    details = "".join(
        f'<section><h3>同框放大：{box[4]} ({box[0]},{box[1]},{box[2]},{box[3]})</h3>'
        + "".join(f'<img src="{name}" />' for name in names)
        + "</section>"
        for box, names in detail_names
    )
    html = (
        '<!doctype html><meta charset="utf-8"><style>'
        'body{font:16px Arial,sans-serif;margin:24px;color:#222}h1{margin-bottom:4px}'
        '.grid,.detail{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}'
        'section{min-width:0}img{width:100%;height:auto}p{color:#555}'
        '</style><h1>UniHIR：原版 HiR 与局部 AR 对照</h1>'
        '<p>同一原始受损拓片、同一缓存 text_merge、50 步、seed=42。橙框为共同字符修复框。'
        '背景区域是否恢复更好，需用独立受控实验评价。</p>'
        f'<div class="grid">{sections}</div><h2>同一字符框放大</h2><div class="detail">{details}</div>'
    )
    (output / "comparison.html").write_text(html, encoding="utf-8")
    print(output / "comparison_before_full_local.png")


if __name__ == "__main__":
    main()
