"""Dataset for S0 / S1 / S2 STD Glyph-Conditioned Pixel U-Net.

CRITICAL ANTI-SHORTCUT & ANTI-LEAKAGE RULES:
  1) GT font in `stele_sim_v3_simkai_sw1_128k` is strictly `simkai.ttf`.
     STD condition font MUST NEVER be `simkai` / `STKAITI`!
     * Train: randomly picks from `[KaiXinSongA, TH-Tshyn-P0, NotoSerifTC, ZCOOLXiaoWei]`
       (falls back to `KaiXinSongA` / `TH-Tshyn-P0` for rare/Ext-A glyphs; 100% coverage!).
     * Val/Eval: fixed heterogeneous font `KaiXinSongA` (Songti vs Kai-shu GT!).
  2) ZERO OFFSET / SCALE LEAKAGE & STRICTLY FIXED CENTERED STD:
     * `render_std_canonical()` NEVER takes `target_bbox_xyxy` as input!
     * STD is ALWAYS rendered strictly fixed at canvas center `(size/2, size/2)` with a fixed
       canonical font size (`0.68 * size`, dataset-wide constant), `shift_x=shift_y=0.0`,
       `scale=1.0`, `stroke_w=0` during BOTH training and evaluation.
     * During training, only the heterogeneous font typeface is randomized across
       `[KaiXinSongA, TH-Tshyn-P0, NotoSerifTC, ZCOOLXiaoWei]` (never `simkai` / `STKAITI`)
       so the model cannot copy a single standard font's stroke style.
  3) `bbox_mask` uses `target_bbox_xyxy_cond` (falling back to `target_bbox_xyxy`),
     matching the exact upstream region condition passed to B0 (`InternVL-U`).
  4) Zero elastic distortion applied to damaged/clean stele images.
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

STD_FONT_PATHS = {
    "KaiXinSongA": "/root/Test/UniHIR/font/KaiXinSongA.ttf",
    "TH-Tshyn-P0": "/root/Test/UniHIR/font/TH-Tshyn-P0.ttf",
    "NotoSerifTC": "/root/models/fonts/NotoSerifTC.ttf",
    "ZCOOLXiaoWei": "/root/models/fonts/ZCOOLXiaoWei-Regular.ttf",
}
STD_TRAIN_FONTS = ("KaiXinSongA", "TH-Tshyn-P0", "NotoSerifTC", "ZCOOLXiaoWei")
STD_VAL_FONT = "KaiXinSongA"
FORBIDDEN_GT_FONTS = {"simkai", "STKAITI"}


@lru_cache(maxsize=16)
def _font_cmap(path: str) -> frozenset[int]:
    tt = TTFont(path, fontNumber=0)
    cmap = tt.getBestCmap() or {}
    tt.close()
    return frozenset(cmap.keys())


@lru_cache(maxsize=16)
def _pil_font(path: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, px)


def _available_std_fonts(requested: tuple[str, ...]) -> list[tuple[str, str]]:
    out = []
    for name in requested:
        if name in FORBIDDEN_GT_FONTS:
            raise ValueError(f"STD font must not match GT font family: {name}")
        p = STD_FONT_PATHS.get(name, "")
        if p and Path(p).exists():
            out.append((name, p))
    if not out:
        raise RuntimeError("No valid heterogeneous STD fonts found!")
    return out


CANONICAL_STD_RATIO = 0.68


def render_std_canonical(
    ch: str,
    size: int,
    font_name: str,
    font_path: str,
    fallback_fonts: list[tuple[str, str]],
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    scale: float = 1.0,
    stroke_w: int = 0,
    canonical_ratio: float = CANONICAL_STD_RATIO,
) -> np.ndarray:
    """Render standard white glyph on black canvas strictly at canonical center.

    Intentionally NEVER receives `target_bbox_xyxy` so zero per-sample offset or
    scale can leak from the input/GT image into the STD condition.
    """
    use_path = font_path
    if not ch or ord(ch) not in _font_cmap(use_path):
        for _fn, fp in fallback_fonts:
            if ch and ord(ch) in _font_cmap(fp):
                use_path = fp
                break

    cx = 0.5 * float(size) + shift_x * float(size)
    cy = 0.5 * float(size) + shift_y * float(size)
    target_px = max(12, int(round(float(size) * canonical_ratio * scale)))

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


class SteleStdDataset(Dataset):
    """Loads `(damaged, clean, std_glyph, bbox_mask)` directly from V3 index jsonl."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        size: int = 512,
        is_train: bool = True,
        sample_ids: list[str] | None = None,
        max_samples: int = 0,
        seed: int = 20261226,
        std_jitter: bool = True,
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.size = int(size)
        self.is_train = bool(is_train)
        self.std_jitter = bool(std_jitter and is_train)

        idx_path = self.data_root / f"index_{split}.jsonl"
        rows = [json.loads(l) for l in open(idx_path, encoding="utf-8") if l.strip()]
        if sample_ids is not None:
            by_id = {r["sample_id"]: r for r in rows}
            rows = [by_id[s] for s in sample_ids if s in by_id]
        elif max_samples > 0 and max_samples < len(rows):
            rng = random.Random(seed)
            rng.shuffle(rows)
            rows = rows[:max_samples]
        self.rows = rows

        if self.is_train:
            self.std_fonts = _available_std_fonts(STD_TRAIN_FONTS)
        else:
            self.std_fonts = _available_std_fonts((STD_VAL_FONT,))
        self.fallback_fonts = _available_std_fonts(("KaiXinSongA", "TH-Tshyn-P0"))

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

        if self.std_jitter:
            fname, fpath = random.choice(self.std_fonts)
        else:
            fname, fpath = self.std_fonts[0]
        # Strictly fixed canonical centered STD (zero offset, zero scale jitter)
        sx = sy = 0.0
        sc = 1.0
        sw = 0

        ch = meta.get("character", "")
        std = render_std_canonical(
            ch, self.size, fname, fpath, self.fallback_fonts,
            shift_x=sx, shift_y=sy, scale=sc, stroke_w=sw,
        )

        return {
            "damaged": torch.from_numpy(dam).unsqueeze(0),
            "clean": torch.from_numpy(cln).unsqueeze(0),
            "std": torch.from_numpy(std).unsqueeze(0),
            "bbox_mask": torch.from_numpy(bmask).unsqueeze(0),
            "sample_id": meta["sample_id"],
            "character": ch,
            "damage_bin": meta.get("damage_bin", ""),
            "seen": int(bool(meta.get("char_seen_in_train", True))),
            "loc_mode": meta.get("generator_params", {}).get("loc_mode", ""),
            "std_font": fname,
        }
