"""Clean dataset for StdAlignUNet v2:
  - 100% UNTOUCHED `damaged.png` and `clean.png` directly from `stele_sim_v3_simkai_sw1_128k`
    (NO extra masks, NO artificial erasure, NO synthetic speckle added!).
  - `STD` rendered strictly fixed at canvas center `(size/2, size/2)` with constant size
    `0.68 * size` using the synthesizer's font `simkai.ttf`, `stroke_width=1`
    (fallback `TH-Tshyn-P0` / `KaiXinSongA` only if a glyph is uncovered).
  - `bbox_mask` uses `target_bbox_xyxy_cond` (exact same upstream box passed to B0).
"""
from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset

STD_FONT_SIMKAI = ("simkai", "/root/models/fonts/simkai.ttf")
STD_FALLBACK_FONTS = (
    ("TH-Tshyn-P0", "/root/Test/UniHIR/font/TH-Tshyn-P0.ttf"),
    ("KaiXinSongA", "/root/Test/UniHIR/font/KaiXinSongA.ttf"),
)
CANONICAL_STD_RATIO = 0.68


@lru_cache(maxsize=8)
def _font_cmap(path: str) -> frozenset[int]:
    tt = TTFont(path, fontNumber=0)
    cmap = tt.getBestCmap() or {}
    tt.close()
    return frozenset(cmap.keys())


@lru_cache(maxsize=32)
def _pil_font(path: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, px)


def render_std_simkai_sw1_center(
    ch: str,
    size: int,
    stroke_w: int = 1,
    canonical_ratio: float = CANONICAL_STD_RATIO,
) -> np.ndarray:
    """Strictly fixed-center STD rendered with synthesizer font `simkai.ttf`, `sw=1`."""
    use_path = STD_FONT_SIMKAI[1]
    if not ch or ord(ch) not in _font_cmap(use_path):
        for _fn, fp in STD_FALLBACK_FONTS:
            if Path(fp).exists() and ch and ord(ch) in _font_cmap(fp):
                use_path = fp
                break

    cx = 0.5 * float(size)
    cy = 0.5 * float(size)
    target_px = max(12, int(round(float(size) * canonical_ratio)))

    canvas = Image.new("L", (size, size), 0)
    if not ch:
        return np.asarray(canvas, dtype=np.float32)
    font = _pil_font(use_path, target_px)
    dr = ImageDraw.Draw(canvas)
    bb = dr.textbbox((0, 0), ch, font=font, stroke_width=stroke_w)
    gw, gh = bb[2] - bb[0], bb[3] - bb[1]
    pos = (cx - (bb[0] + bb[2]) * 0.5, cy - (bb[1] + bb[3]) * 0.5)
    if gw > 0 and gh > 0:
        dr.text(pos, ch, font=font, fill=255, stroke_width=stroke_w, stroke_fill=255)
    return np.asarray(canvas, dtype=np.float32) / 255.0


def build_bbox_mask(bbox_xyxy: list[float], size: int) -> np.ndarray:
    m = np.zeros((size, size), dtype=np.float32)
    x1, y1, x2, y2 = [int(round(max(0.0, min(float(size), v)))) for v in bbox_xyxy]
    if x2 > x1 and y2 > y1:
        m[y1:y2, x1:x2] = 1.0
    return m


class SteleStdPureDataset(Dataset):
    """Pure, unmodified V3 dataset paired with fixed-center `simkai.ttf sw=1` STD."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        size: int = 128,
        sample_ids: list[str] | None = None,
        max_samples: int = 0,
        seed: int = 20261227,
        std_stroke_w: int = 1,
        damage_bins: tuple[str, ...] | None = None,
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.size = int(size)
        self.std_stroke_w = int(std_stroke_w)

        idx_path = self.data_root / f"index_{split}.jsonl"
        rows = [json.loads(l) for l in open(idx_path, encoding="utf-8") if l.strip()]
        if damage_bins:
            allowed = set(damage_bins)
            rows = [r for r in rows if r.get("damage_bin") in allowed]
        if sample_ids is not None:
            by_id = {r["sample_id"]: r for r in rows}
            rows = [by_id[s] for s in sample_ids if s in by_id]
        elif max_samples > 0 and max_samples < len(rows):
            r = random.Random(seed)
            r.shuffle(rows)
            rows = rows[:max_samples]
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        meta = self.rows[idx]
        d = self.data_root / "samples" / meta["split"] / meta["sample_id"]
        dam_im = Image.open(d / "damaged.png").convert("L")
        cln_im = Image.open(d / "clean.png").convert("L")
        orig_res = float(meta.get("resolution", dam_im.size[0]))
        if dam_im.size != (self.size, self.size):
            dam_im = dam_im.resize((self.size, self.size), Image.Resampling.BILINEAR)
        if cln_im.size != (self.size, self.size):
            cln_im = cln_im.resize((self.size, self.size), Image.Resampling.BILINEAR)
        dam = np.asarray(dam_im, dtype=np.float32) / 255.0
        cln = np.asarray(cln_im, dtype=np.float32) / 255.0

        layout = meta.get("layout", {})
        bb_raw = layout.get("target_bbox_xyxy_cond") or layout.get("target_bbox_xyxy") or [
            orig_res * 0.25, orig_res * 0.25, orig_res * 0.75, orig_res * 0.75
        ]
        sc_xy = float(self.size) / max(1.0, orig_res)
        bb = [float(v) * sc_xy for v in bb_raw]
        bmask = build_bbox_mask(bb, self.size)

        ch = meta.get("character", "")
        std = render_std_simkai_sw1_center(ch, self.size, stroke_w=self.std_stroke_w)

        return {
            "damaged": torch.from_numpy(dam).unsqueeze(0),
            "clean": torch.from_numpy(cln).unsqueeze(0),
            "std": torch.from_numpy(std).unsqueeze(0),
            "bbox_mask": torch.from_numpy(bmask).unsqueeze(0),
            "sample_id": meta["sample_id"],
            "character": ch,
            "damage_bin": meta.get("damage_bin", ""),
            "seen": int(bool(meta.get("char_seen_in_train", True))),
        }
