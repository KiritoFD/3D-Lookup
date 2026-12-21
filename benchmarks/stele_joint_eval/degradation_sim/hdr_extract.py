"""Extract single-character clean/damaged pairs from HDR28K zip archives.

HDR28K (ancient Chinese manuscript restoration) provides aligned 512x512 crops:
  original_images : clean page (dark ink on light paper)
  degraded_images : degraded page
  content_images  : clean content layer only inside the damaged mask (dark ink on white)
  char_mask_images: damage mask (white = damaged region)

For a rubbing-style (white glyph on dark background) single-character dataset we
invert grayscale polarity, segment characters from the clean content layer, crop
each character with context, and save:
  clean.png / damaged.png / damage_mask.png / glyph_mask.png / reference.png / metadata.json
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from ..turbo_repair.common import load_font

HDR_ROOT = Path("/root/Test/dataset/HDR28K")
ZIPS = {
    "character_missing": "character_missing.zip",
    "ink_erosion": "ink_erosion.zip",
    "paper_damage": "paper_damage.zip",
}


def _source_group(stem: str) -> str:
    base = re.sub(r"_degrade\d+$", "", stem)
    parts = base.split("_")
    return "_".join(parts[:4])


def _build_zip_index(zf: zipfile.ZipFile):
    names = [n for n in zf.namelist() if n.endswith(".png")]
    by_orig = {"train": [], "test": []}
    mask_lookup = {}
    for n in names:
        if "/original_images/" in n:
            split = "train" if "/train/" in n else "test"
            by_orig[split].append(n)
        elif "/char_mask_images/" in n:
            mask_lookup[n] = True
    return by_orig, mask_lookup, names


def _find_mask_name(names_set: set[str], prefix: str, stem: str) -> tuple[str | None, str | None]:
    for suffix in ("char", "para"):
        cand = f"{prefix}/char_mask_images/{stem}_char_mask_{suffix}.png"
        if cand in names_set:
            return cand, suffix
    return None, None


def _char_boxes_from_content(content_inv: np.ndarray, max_boxes: int = 6) -> list[list[int]]:
    ink = (content_inv > 70).astype(np.uint8) * 255
    if ink.sum() == 0:
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dil = cv2.dilate(ink, kernel, iterations=1)
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(dil, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if 8 <= w <= 110 and 8 <= h <= 110 and area >= 30:
            # keep boxes with some original glyph pixels inside
            boxes.append((area, [x, y, x + w, y + h]))
    boxes.sort(key=lambda t: -t[0])
    return [b for _, b in boxes[:max_boxes]]


def _square_crop_box(bbox: list[int], size_img: tuple[int, int], pad_ratio: float = 0.22) -> list[int]:
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    side = int(max(w, h) * (1.0 + 2.0 * pad_ratio)) + 4
    side = min(side, min(size_img))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    X0 = max(0, min(size_img[0] - side, cx - side // 2))
    Y0 = max(0, min(size_img[1] - side, cy - side // 2))
    return [X0, Y0, X0 + side, Y0 + side]


def _split_for(group_id: str, hdr_split: str, val_mod: int = 10) -> str:
    if hdr_split == "test":
        return "test"
    h = int(hashlib.md5(group_id.encode()).hexdigest()[:8], 16)
    return "val" if h % val_mod == 0 else "train"


def extract(
    out_root: Path,
    train_samples_per_type: int = 30,
    test_samples_per_type: int = 10,
    size: int = 128,
    max_chars_per_sample: int = 5,
    seed: int = 42,
    contact_sheet: bool = True,
) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows_all = []
    by_type_counts = defaultdict(lambda: defaultdict(int))
    for deg_type, zname in ZIPS.items():
        zpath = HDR_ROOT / zname
        zf = zipfile.ZipFile(zpath)
        by_orig, _mask_lookup, names = _build_zip_index(zf)
        names_set = set(names)
        selected = []
        for split, want in (("train", train_samples_per_type), ("test", test_samples_per_type)):
            pool = sorted(by_orig[split])
            rng.shuffle(pool)
            selected.extend((split, n) for n in pool[:want])
        print(f"[{deg_type}] selected {len(selected)} crops", flush=True)
        for split, orig_name in selected:
            stem = Path(orig_name).stem
            prefix = "/".join(orig_name.split("/")[:-2])
            mask_name, suffix = _find_mask_name(names_set, prefix, stem)
            if mask_name is None:
                continue
            def read_img(sub, fn, mode="L"):
                data = zf.read(f"{prefix}/{sub}/{fn}")
                return Image.open(io.BytesIO(data)).convert(mode)
            try:
                orig = read_img("original_images", f"{stem}.png")
                deg = read_img("degraded_images", f"{stem}.png")
                cont = read_img("content_images", f"{stem}_content_{suffix}.png")
                mask = read_img("char_mask_images", f"{stem}_char_mask_{suffix}.png")
            except KeyError:
                continue
            orig_l = np.asarray(orig, dtype=np.uint8)
            deg_l = np.asarray(deg, dtype=np.uint8)
            cont_l = np.asarray(cont, dtype=np.uint8)
            mask_l = np.asarray(mask, dtype=np.uint8)
            # invert polarity to rubbing style: dark background, bright glyph
            clean_inv = (255 - orig_l).astype(np.uint8)
            deg_inv = (255 - deg_l).astype(np.uint8)
            content_inv = (255 - cont_l).astype(np.uint8)
            boxes = _char_boxes_from_content(content_inv, max_boxes=max_chars_per_sample)
            if not boxes:
                continue
            group_id = _source_group(stem)
            split_final = _split_for(group_id, split)
            # reference: another character box in the same crop (if available)
            ref_boxes = boxes[1:] if len(boxes) > 1 else []
            for ci, bbox in enumerate(boxes):
                crop = _square_crop_box(bbox, orig.size)
                def crop_resize(arr, is_mask=False):
                    im = Image.fromarray(arr, mode="L").crop(tuple(crop))
                    if im.size != (size, size):
                        im = im.resize((size, size), Image.Resampling.LANCZOS)
                    if is_mask:
                        # soft damage mask A (real binary mask blurred slightly)
                        im = im.filter(ImageFilter.GaussianBlur(0.8))
                    return im
                clean_im = crop_resize(clean_inv)
                deg_im = crop_resize(deg_inv)
                mask_im = crop_resize(mask_l, is_mask=True)
                glyph_im = crop_resize(content_inv)
                # reference char from same crop
                ref_im = None
                if ref_boxes:
                    rb = ref_boxes[(ci + 1) % len(ref_boxes)] if len(ref_boxes) > 1 else ref_boxes[0]
                    rcrop = _square_crop_box(rb, orig.size)
                    ref_im = Image.fromarray(clean_inv, mode="L").crop(tuple(rcrop)).resize((size, size), Image.Resampling.LANCZOS)
                # stats
                m = np.asarray(mask_im, dtype=np.float32) / 255.0
                g = np.asarray(glyph_im, dtype=np.float32) / 255.0
                c = np.asarray(clean_im, dtype=np.float32)
                d = np.asarray(deg_im, dtype=np.float32)
                glyph_bin = g > 0.45
                rho = float((m[glyph_bin]).sum() / max(1.0, glyph_bin.sum())) if glyph_bin.any() else 0.0
                pixel_diff = float(np.abs(c - d).mean() / 255.0)
                diff_in_mask = float(np.abs(c - d)[m > 0.5].mean() / 255.0) if (m > 0.5).any() else 0.0
                mask_frac = float((m > 0.5).mean())
                intact = bool(mask_frac < 1e-4 or diff_in_mask < 0.01)
                sample_id = f"{deg_type}_{split}_{stem}_c{ci}"
                sdir = out_root / split_final / deg_type / sample_id
                sdir.mkdir(parents=True, exist_ok=True)
                clean_im.save(sdir / "clean.png")
                deg_im.save(sdir / "damaged.png")
                mask_im.save(sdir / "damage_mask.png")
                glyph_im.save(sdir / "glyph_mask.png")
                if ref_im is not None:
                    ref_im.save(sdir / "reference.png")
                meta = {
                    "sample_id": sample_id,
                    "source": "HDR28K",
                    "degradation_type": deg_type,
                    "hdr_split": split,
                    "split": split_final,
                    "group_id": group_id,
                    "crop_stem": stem,
                    "char_index": ci,
                    "bbox_in_crop": bbox,
                    "crop_box": crop,
                    "size": size,
                    "mask_frac": round(mask_frac, 5),
                    "stroke_damage_ratio": round(rho, 5),
                    "pixel_diff": round(pixel_diff, 5),
                    "diff_in_mask": round(diff_in_mask, 5),
                    "intact": intact,
                    "has_reference": ref_im is not None,
                    "polarity": "inverted_rubbing_white_on_black",
                }
                (sdir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                rows_all.append(meta)
                by_type_counts[deg_type][split_final] += 1
        zf.close()
        print(f"[{deg_type}] done, cumulative {sum(by_type_counts[deg_type].values())}", flush=True)

    # write jsonl indexes per split
    for split in ("train", "val", "test"):
        rows = [r for r in rows_all if r["split"] == split]
        with open(out_root / f"index_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "total": len(rows_all),
        "by_type": {k: dict(v) for k, v in by_type_counts.items()},
        "by_split": {s: sum(1 for r in rows_all if r["split"] == s) for s in ("train", "val", "test")},
        "intact": sum(1 for r in rows_all if r["intact"]),
        "size": size,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if contact_sheet and rows_all:
        _make_contact_sheet(out_root, rows_all)
    return summary


def _make_contact_sheet(out_root: Path, rows: list[dict], max_rows: int = 12):
    # pick a mix across types and splits
    rng = random.Random(123)
    sample = rows[:]
    rng.shuffle(sample)
    sample = sample[:max_rows]
    tile = 128
    cols = ["clean", "damaged", "damage_mask", "glyph_mask", "reference"]
    sheet = Image.new("RGB", (len(cols) * tile, len(sample) * (tile + 22) + 8), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    font = load_font(13)
    for r, meta in enumerate(sample):
        sdir = out_root / meta["split"] / meta["degradation_type"] / meta["sample_id"]
        y = 4 + r * (tile + 22)
        for c, fn in enumerate(cols):
            p = sdir / f"{fn}.png"
            if p.exists():
                im = Image.open(p).convert("L").resize((tile, tile), Image.Resampling.NEAREST).convert("RGB")
                sheet.paste(im, (c * tile, y))
            if r == 0:
                dr.text((c * tile + 3, 0), fn, fill=(255, 230, 120), font=font)
        dr.text((4, y + tile + 2), f"{meta['degradation_type']} {meta['split']} {meta['sample_id'][:44]} rho={meta['stroke_damage_ratio']:.2f} m={meta['mask_frac']:.2f}", fill=(255, 255, 255), font=font)
    sheet.save(out_root / "contact_sheet.jpg", quality=90)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="/root/bagel_exp/stele_degradation_sim/hdr_pilot")
    ap.add_argument("--train-samples-per-type", type=int, default=30)
    ap.add_argument("--test-samples-per-type", type=int, default=10)
    ap.add_argument("--max-chars-per-sample", type=int, default=5)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-contact-sheet", action="store_true")
    args = ap.parse_args()
    summary = extract(Path(args.out_root), args.train_samples_per_type, args.test_samples_per_type,
                      args.size, args.max_chars_per_sample, args.seed, not args.no_contact_sheet)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
