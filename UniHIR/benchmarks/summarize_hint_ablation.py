"""Summarize completed multi-GPU local hint arms and compose visual comparison."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont


ARMS = ("blue", "black", "black_fill", "blue_line", "unmarked")


def _color_fraction(image):
    pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    chroma = pixels.max(axis=2) - pixels.min(axis=2)
    return float((chroma > 20).mean())


def _load_masks(root, plan, arm):
    masks = []
    for task in plan["tasks"]:
        path = root / arm / task["roi_id"] / "edit_mask.png"
        masks.append((task, Image.open(path).convert("L")))
    return masks


def summarize(root: Path, image_path: Path, output_dir: Path, arms):
    plan = json.loads((root / "roi_plan.json").read_text(encoding="utf-8"))
    source = Image.open(image_path).convert("RGB")
    width, height = source.size
    protected = Image.new("L", source.size, 0)
    for task, mask in _load_masks(root, plan, arms[0]):
        x, y, _, _ = task["crop_xyxy"]
        protected.paste(ImageChops.lighter(protected.crop((x, y, x + mask.width, y + mask.height)), mask), (x, y))
    outside = protected.point(lambda value: 255 - value)

    rows = []
    final_images = {}
    for arm in arms:
        final_path = root / arm / "final.png"
        if not final_path.is_file():
            raise FileNotFoundError(final_path)
        final = Image.open(final_path).convert("RGB")
        if final.size != source.size:
            raise ValueError(f"{arm} output dimensions {final.size} != source {source.size}")
        final_images[arm] = final
        source_array = np.asarray(source, dtype=np.int16)
        final_array = np.asarray(final, dtype=np.int16)
        changed_pixels = np.any(source_array != final_array, axis=2)
        outside_pixels = np.asarray(outside) == 255
        outside_changed = changed_pixels & outside_pixels
        outside_bbox = None
        ys, xs = np.where(outside_changed)
        if len(xs):
            outside_bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        stats = []
        for task in plan["tasks"]:
            stats_path = root / arm / task["roi_id"] / "stats.json"
            stats.append(json.loads(stats_path.read_text(encoding="utf-8")))
        rows.append({
            "arm": arm,
            "roi_count": len(plan["tasks"]),
            "flow_tokens": plan["estimated_tokens"],
            "num_timesteps": stats[0]["steps"],
            "total_seconds": round(sum(row["seconds"] for row in stats), 3),
            "mean_roi_seconds": round(float(np.mean([row["seconds"] for row in stats])), 3),
            "peak_allocated_gib": round(max(row["peak_allocated"] for row in stats) / 2**30, 3),
            "peak_reserved_gib": round(max(row["peak_reserved"] for row in stats) / 2**30, 3),
            "output_chroma_fraction": round(_color_fraction(final), 6),
            "changed_pixels_outside_edit_mask": int(outside_changed.sum()),
            "outside_change_bbox": outside_bbox,
        })

    pairwise = []
    for left_index, left_arm in enumerate(arms):
        for right_arm in arms[left_index + 1:]:
            left = np.asarray(final_images[left_arm], dtype=np.float32)
            right = np.asarray(final_images[right_arm], dtype=np.float32)
            delta = left - right
            mae = float(np.abs(delta).mean())
            rmse = float(np.sqrt(np.square(delta).mean()))
            pairwise.append({
                "arm_a": left_arm,
                "arm_b": right_arm,
                "whole_page_mae": round(mae, 4),
                "whole_page_rmse": round(rmse, 4),
                "whole_page_psnr": round(float("inf") if rmse == 0 else 20 * np.log10(255 / rmse), 4),
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[key for key in rows[0] if key != "outside_change_bbox"])
        writer.writeheader()
        writer.writerows({key: value for key, value in row.items() if key != "outside_change_bbox"} for row in rows)

    panel_w, panel_h, gap, title_h = 612, 344, 18, 54
    montage = Image.new("RGB", (panel_w * len(arms) + gap * (len(arms) + 1), panel_h + title_h + gap * 2), "white")
    draw = ImageDraw.Draw(montage)
    font = ImageFont.load_default(size=24)
    for index, arm in enumerate(arms):
        x = gap + index * (panel_w + gap)
        draw.text((x, 12), arm, font=font, fill=(0, 0, 0))
        montage.paste(final_images[arm].resize((panel_w, panel_h), Image.Resampling.LANCZOS), (x, title_h))
    montage.save(output_dir / "hint_arm_full_pages.png")

    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump({"source": str(image_path), "plan": plan, "arms": rows, "pairwise": pairwise}, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"arms": rows, "pairwise": pairwise}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    summarize(args.root, args.image, args.output_dir, args.arms)


if __name__ == "__main__":
    main()
