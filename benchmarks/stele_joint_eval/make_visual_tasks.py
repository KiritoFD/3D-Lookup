"""Synthesize 60 Layer-2 visual steles (S0-S5, 24 core + 36 extended) from real classical texts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter

from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


def _has_glyph(font: ImageFont.FreeTypeFont, ch: str) -> bool:
    """Verify the font actually renders a non-empty, non-tofu glyph for `ch`."""
    try:
        mask = font.getmask(ch)
        if mask.size[0] == 0 or mask.size[1] == 0:
            return False
        arr = np.asarray(mask)
        return bool(arr.sum() > 0)
    except Exception:
        return False


def _render_normal_map(z: np.ndarray) -> Image.Image:
    gy, gx = np.gradient(z)
    nx, ny, nz = -gx * 2.5, -gy * 2.5, np.ones_like(z)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    rgb = np.stack([(nx / norm * 0.5 + 0.5), (ny / norm * 0.5 + 0.5), (nz / norm * 0.5 + 0.5)], axis=-1)
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def _render_raking_light(z: np.ndarray, azimuth_deg: float = 35.0) -> Image.Image:
    gy, gx = np.gradient(z)
    nx, ny, nz = -gx * 3.0, -gy * 3.0, np.ones_like(z)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    rad = np.deg2rad(azimuth_deg)
    lx, ly, lz = np.cos(rad) * 0.75, np.sin(rad) * 0.75, 0.66
    shade = np.clip((nx * lx + ny * ly + nz * lz) / norm, 0.08, 1.0)
    img = (shade * 235.0).astype(np.uint8)
    return Image.fromarray(np.stack([img, img, img], axis=-1), mode="RGB")


def _render_depth_map(z: np.ndarray) -> Image.Image:
    z_min, z_max = float(np.percentile(z, 1)), float(np.percentile(z, 99))
    norm = np.clip((z - z_min) / max(1e-6, z_max - z_min), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    return Image.fromarray(np.stack([u8, u8, u8], axis=-1), mode="RGB")


def _pick_passage(rows: list[dict], font: ImageFont.FreeTypeFont, n_chars: int, rng: random.Random) -> tuple[str, dict]:
    for _ in range(500):
        item = rng.choice(rows)
        clean = "".join(c for c in compact(item["text"]) if "\u4e00" <= c <= "\u9fff")
        if len(clean) < n_chars + 4:
            continue
        start = rng.randint(0, len(clean) - n_chars)
        seg = clean[start : start + n_chars]
        if all(_has_glyph(font, c) for c in seg):
            return seg, item
    raise RuntimeError("Could not find valid passage supported by font")


def build_one_stele(
    stele_id: str,
    category: str,
    is_core: bool,
    passage: str,
    doc_meta: dict,
    font_path: str,
    public_dir: Path,
    gt_dir: Path,
    seed: int,
    rows: int = 6,
    cols: int = 4,
    grid_h: int = 768,
) -> dict:
    rng = np.random.default_rng(seed)
    W = round(grid_h * 0.75)
    H = grid_h
    font_size = max(24, int(0.72 * min(W / (cols + 1), H / (rows + 1))))
    font = ImageFont.truetype(font_path, size=font_size)

    # Render clean glyph mask in RTL vertical order
    ink = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(ink)
    left, top = 0.08, 0.07
    step_x, step_y = 0.84 / cols, 0.86 / rows
    slots = []

    idx = 0
    for j in range(cols - 1, -1, -1):
        for i in range(rows):
            ch = passage[idx]
            idx += 1
            xa, ya = left + j * step_x, top + i * step_y
            x1, y1 = xa + step_x, ya + step_y
            jx = float(rng.uniform(-2.0, 2.0))
            jy = float(rng.uniform(-2.0, 2.0))
            qx = round((xa + x1) * W / 2 + jx)
            qy = round((ya + y1) * H / 2 + jy)
            bx, by, ex, ey = draw.textbbox((0, 0), ch, font=font)
            draw.text((qx - (bx + ex) / 2, qy - (by + ey) / 2), ch, font=font, fill=255)
            slots.append({
                "slot_id": len(slots),
                "col_rtl": cols - 1 - j,
                "row": i,
                "bbox": [round(xa * W), round(ya * H), round(x1 * W), round(y1 * H)],
                "gt_char": ch,
                "damage_type": "intact",
                "observability": "full",
            })

    glyph_mask = np.asarray(ink) > 120
    ds = distance_transform_edt(glyph_mask)
    depth = 0.65
    groove = depth * np.minimum(ds / 3.0, 1.0)

    # Stone base heightfield
    xs = np.linspace(-150.0, 150.0, W)
    ys = np.linspace(200.0, -200.0, H)
    xx, yy = np.meshgrid(xs, ys)
    base = 0.10 * (1 - (xx / 150.0) ** 2) * (1 - (yy / 200.0) ** 2)
    base += gaussian_filter(rng.normal(0.0, 0.055, (H, W)), 1.2)
    z = base - groove

    # 2D simulated rubbing (dark ink background, white carved characters)
    clean_rubbing = np.full((H, W), 28.0, dtype=np.float32) + rng.normal(0, 6.0, (H, W))
    clean_rubbing[glyph_mask] = 228.0 + rng.normal(0, 10.0, int(glyph_mask.sum()))
    rubbing = clean_rubbing.copy()
    dmg_mask = np.zeros((H, W), dtype=np.uint8)

    # Randomize target damage slots (avoiding fixed-slot bias)
    n_slots = rows * cols
    n_dmg = 2 if n_slots <= 24 else 3
    target_indices = sorted(int(x) for x in rng.choice(n_slots, size=n_dmg, replace=False))
    bg_damage = []

    if category == "S0":
        # Intact chars + non-text crack/stain noise
        cy, cx = int(H * float(rng.uniform(0.15, 0.85))), int(W * float(rng.uniform(0.15, 0.85)))
        rr, cc = np.ogrid[:H, :W]
        stain = ((rr - cy) ** 2 + (cc - cx) ** 2) <= (H * 0.04) ** 2
        rubbing[stain] = np.clip(rubbing[stain] + 95.0, 0, 255)
        dmg_mask[stain] = 255
        bg_damage.append({"bbox": [cx - 25, cy - 25, cx + 25, cy + 25], "damage_type": "stain"})
    elif category == "S1":
        # Partial stroke damage in both 2D & 3D
        for tid in target_indices:
            x0, y0, x1, y1 = slots[tid]["bbox"]
            ym = (y0 + y1) // 2
            rubbing[y0:ym, x0:x1] = 32.0 + rng.normal(0, 8.0, (ym - y0, x1 - x0))
            z[y0:ym, x0:x1] = base[y0:ym, x0:x1] - 0.15 * groove[y0:ym, x0:x1]
            dmg_mask[y0:ym, x0:x1] = 255
            slots[tid]["damage_type"] = "abrasion"
            slots[tid]["observability"] = "partial"
    elif category == "S2":
        # 2D completely obscured by ink/stain, 3D groove completely intact!
        for tid in target_indices:
            x0, y0, x1, y1 = slots[tid]["bbox"]
            rubbing[y0:y1, x0:x1] = 26.0 + rng.normal(0, 9.0, (y1 - y0, x1 - x0))
            dmg_mask[y0:y1, x0:x1] = 255
            slots[tid]["damage_type"] = "ink_obscured"
            slots[tid]["observability"] = "3d_only"
    elif category in ("S3", "S5"):
        # Both 2D & 3D completely erased
        for tid in target_indices:
            x0, y0, x1, y1 = slots[tid]["bbox"]
            rubbing[y0:y1, x0:x1] = 30.0 + rng.normal(0, 7.0, (y1 - y0, x1 - x0))
            z[y0:y1, x0:x1] = base[y0:y1, x0:x1]
            dmg_mask[y0:y1, x0:x1] = 255
            slots[tid]["damage_type"] = "erased"
            slots[tid]["observability"] = "none"
    elif category == "S4":
        # 2D obscured, 3D preserves right half strokes for geometry+text disambiguation
        for tid in target_indices:
            x0, y0, x1, y1 = slots[tid]["bbox"]
            xm = (x0 + x1) // 2
            rubbing[y0:y1, x0:x1] = 30.0 + rng.normal(0, 8.0, (y1 - y0, x1 - x0))
            z[y0:y1, x0:xm] = base[y0:y1, x0:xm]
            dmg_mask[y0:y1, x0:x1] = 255
            slots[tid]["damage_type"] = "spall"
            slots[tid]["observability"] = "3d_partial"

    rubbing_u8 = np.clip(rubbing, 0, 255).astype(np.uint8)
    clean_u8 = np.clip(clean_rubbing, 0, 255).astype(np.uint8)
    ortho_rgb = Image.fromarray(np.stack([rubbing_u8, rubbing_u8, rubbing_u8], axis=-1), mode="RGB")
    clean_rgb = Image.fromarray(np.stack([clean_u8, clean_u8, clean_u8], axis=-1), mode="RGB")

    s_pub = public_dir / stele_id
    s_gt = gt_dir / stele_id
    s_pub.mkdir(parents=True, exist_ok=True)
    s_gt.mkdir(parents=True, exist_ok=True)

    ortho_rgb.save(s_pub / "ortho_2d.png")
    _render_depth_map(z).save(s_pub / "depth_3d.png")
    _render_normal_map(z).save(s_pub / "normal_3d.png")
    _render_raking_light(z).save(s_pub / "oblique_3d.png")
    clean_rgb.save(s_gt / "clean_2d.png")
    Image.fromarray((glyph_mask.astype(np.uint8) * 255), mode="L").save(s_gt / "stroke_mask.png")
    Image.fromarray(dmg_mask, mode="L").save(s_gt / "damage_mask.png")

    public_meta = {
        "stele_id": stele_id,
        "category": category,
        "is_core": is_core,
        "rows": rows,
        "cols": cols,
        "width": W,
        "height": H,
        "slot_boxes": [{"slot_id": s["slot_id"], "bbox": s["bbox"]} for s in slots],
    }
    (s_pub / "meta.json").write_text(json.dumps(public_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    gt_meta = {
        "stele_id": stele_id,
        "category": category,
        "is_core": is_core,
        "doc_id": doc_meta["doc_id"],
        "title": doc_meta["title"],
        "passage": passage,
        "slots": slots,
        "background_damage": bg_damage,
    }
    (s_gt / "gt.json").write_text(json.dumps(gt_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return public_meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-chunks", required=True)
    parser.add_argument("--font", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-per-cat", type=int, default=10)
    parser.add_argument("--core-per-cat", type=int, default=4)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    rows = [json.loads(l) for l in Path(args.in_chunks).read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(args.seed)
    font = ImageFont.truetype(args.font, size=36)

    out_dir = Path(args.out_dir)
    pub_dir = out_dir / "public"
    gt_dir = out_dir / "private_gt"
    pub_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for cat in ("S0", "S1", "S2", "S3", "S4", "S5"):
        for k in range(args.n_per_cat):
            is_core = k < args.core_per_cat
            layout_rows, layout_cols = (6, 4) if k % 2 == 0 else (8, 5)
            passage, doc_meta = _pick_passage(rows, font, layout_rows * layout_cols, rng)
            stele_id = f"{cat}_{k:02d}"
            meta = build_one_stele(
                stele_id=stele_id,
                category=cat,
                is_core=is_core,
                passage=passage,
                doc_meta=doc_meta,
                font_path=args.font,
                public_dir=pub_dir,
                gt_dir=gt_dir,
                seed=args.seed + len(manifest),
                rows=layout_rows,
                cols=layout_cols,
            )
            manifest.append(meta)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} steles ({sum(1 for m in manifest if m['is_core'])} core) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
