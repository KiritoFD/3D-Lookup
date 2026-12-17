"""Tiled AR: full-tile generation with original UniHIR conditioning and stitching."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from data.transforms import ExactImageTransform


@dataclass(frozen=True)
class TileSpec:
    tile_id: str
    xyxy: tuple[int, int, int, int]
    tile_size: int
    has_boxes: bool
    box_count: int


def _grid_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(f"overlap must be in [0, tile_size), got {overlap}")
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def split_tiles(
    image_size: tuple[int, int],
    tile_size: int = 512,
    overlap: int = 128,
    boxes: list[tuple[int, int, int, int, str]] | tuple = (),
) -> list[TileSpec]:
    width, height = image_size
    xs = _grid_starts(width, tile_size, overlap)
    ys = _grid_starts(height, tile_size, overlap)
    tiles = []
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            xyxy = (x, y, x + tile_size, y + tile_size)
            count = sum(
                1
                for bx1, by1, bx2, by2, _ in boxes
                if not (bx2 <= xyxy[0] or bx1 >= xyxy[2] or by2 <= xyxy[1] or by1 >= xyxy[3])
            )
            tiles.append(
                TileSpec(
                    tile_id=f"tile_r{row:02d}_c{col:02d}",
                    xyxy=xyxy,
                    tile_size=tile_size,
                    has_boxes=count > 0,
                    box_count=count,
                )
            )
    return tiles


def crop_tile(image: Image.Image, xyxy: tuple[int, int, int, int]) -> Image.Image:
    left, top, right, bottom = xyxy
    width, height = image.size
    crop = image.crop((max(0, left), max(0, top), min(width, right), min(height, bottom)))
    padding = (max(0, -left), max(0, -top), max(0, right - width), max(0, bottom - height))
    if any(padding):
        return ImageOps.expand(crop, padding, fill=0)
    return crop


def _center_weight_map(size: int) -> np.ndarray:
    """Smooth 2D tent weight peaking at 1.0 in center and 1e-3 at edges."""
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    w1d = np.maximum(1e-3, 1.0 - np.abs(coords))
    return np.outer(w1d, w1d)[:, :, None]


def stitch_tiles(
    canvas_size: tuple[int, int],
    tiles: list[TileSpec],
    images: list[Image.Image],
    blend: str = "center",
) -> Image.Image:
    if len(tiles) != len(images):
        raise ValueError(f"tile count mismatch: {len(tiles)} != {len(images)}")
    if blend not in ("direct", "center"):
        raise ValueError(f"Unknown blend mode: {blend!r}")

    width, height = canvas_size
    if blend == "direct":
        canvas = Image.new("RGB", (width, height))
        for tile, img in zip(tiles, images):
            x1, y1, _, _ = tile.xyxy
            valid_w = min(tile.tile_size, width - x1)
            valid_h = min(tile.tile_size, height - y1)
            canvas.paste(img.crop((0, 0, valid_w, valid_h)), (x1, y1))
        return canvas

    accum = np.zeros((height, width, 3), dtype=np.float32)
    weight_sum = np.zeros((height, width, 1), dtype=np.float32)
    weight_cache: dict[int, np.ndarray] = {}

    for tile, img in zip(tiles, images):
        x1, y1, _, _ = tile.xyxy
        valid_w = min(tile.tile_size, width - x1)
        valid_h = min(tile.tile_size, height - y1)
        w2d = weight_cache.setdefault(tile.tile_size, _center_weight_map(tile.tile_size))
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)[:valid_h, :valid_w]
        w_crop = w2d[:valid_h, :valid_w]
        accum[y1 : y1 + valid_h, x1 : x1 + valid_w] += arr * w_crop
        weight_sum[y1 : y1 + valid_h, x1 : x1 + valid_w] += w_crop

    out = np.round(accum / np.maximum(weight_sum, 1e-6)).clip(0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out)


def prepare_full_condition(
    inferencer,
    image_internal: Image.Image,
    text_merge: str,
    cache_dir: str | Path | None = None,
) -> tuple[Image.Image, list[tuple[int, int, int, int, str]]]:
    """Render full-page AnnotationRenderer condition and apply original AR transform, with disk cache."""
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cond_path = cdir / "condition_full_transformed.png"
        ann_path = cdir / "annotations_transformed.json"
        if cond_path.is_file() and ann_path.is_file():
            annos = [tuple(item) for item in json.loads(ann_path.read_text(encoding="utf-8"))]
            return Image.open(cond_path).convert("RGB"), annos

    final_start = text_merge.rfind("这张古籍图像")
    if final_start >= 0:
        text_merge = text_merge[final_start:]
    parsed = inferencer.anno_render.parse_stepref_annotations(text_merge, image_internal.size)
    condition_full = inferencer.anno_render.create_comparison_image(image_internal, parsed)
    transformed = inferencer.vae_transform_gen.resize_transform(condition_full)

    sx = transformed.size[0] / image_internal.size[0]
    sy = transformed.size[1] / image_internal.size[1]
    scaled_annos = [
        (int(round(x1 * sx)), int(round(y1 * sy)), int(round(x2 * sx)), int(round(y2 * sy)), ch)
        for x1, y1, x2, y2, ch in parsed
    ]

    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        transformed.save(cdir / "condition_full_transformed.png")
        (cdir / "annotations_transformed.json").write_text(
            json.dumps([list(a) for a in scaled_annos], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return transformed, scaled_annos


def run_tiled_ar(
    inferencer,
    condition_transformed: Image.Image,
    scaled_annos: list[tuple[int, int, int, int, str]],
    *,
    tile_size: int = 512,
    overlap: int = 128,
    blend: str = "center",
    num_timesteps: int = 50,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> tuple[Image.Image, list[TileSpec]]:
    tiles = split_tiles(condition_transformed.size, tile_size=tile_size, overlap=overlap, boxes=scaled_annos)
    transform = ExactImageTransform(tile_size, 16)
    root = Path(output_dir) if output_dir else None
    if root:
        root.mkdir(parents=True, exist_ok=True)

    outputs = []
    for idx, tile in enumerate(tiles):
        tile_img = crop_tile(condition_transformed, tile.xyxy).convert("RGB")
        gen = inferencer.run_ar_conditioned_image(
            tile_img,
            generation_size=(tile_size, tile_size),
            vae_transform=transform,
            num_timesteps=num_timesteps,
            seed=seed + idx,
        ).convert("RGB")
        outputs.append(gen)
        if root and not tile.has_boxes:
            no_box_dir = root / "no_box_tiles"
            no_box_dir.mkdir(parents=True, exist_ok=True)
            tile_img.save(no_box_dir / f"{tile.tile_id}_input.png")
            gen.save(no_box_dir / f"{tile.tile_id}_output.png")

    stitched = stitch_tiles(condition_transformed.size, tiles, outputs, blend=blend)
    if root:
        stitched.save(root / "stitched_internal.png")
    return stitched, tiles
