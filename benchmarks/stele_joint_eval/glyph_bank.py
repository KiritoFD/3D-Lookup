"""Same-stele glyph bank, residual stroke matching, and high-information visual tools.

Direction 3: builds an in-page / same-stele library of intact carved glyph crops so
damaged candidates can be verified against authentic calligraphy, carving width, and
stele-specific variants — instead of relying only on modern standard fonts.
Also renders diagnostic visual tool panels (inspect_cell, inspect_context, inspect_damage,
compare_glyph, find_same_glyph, inspect_alignment).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from benchmarks.stele_joint_eval.chinese_variants import canonical_char


def _extract_stroke_mask(crop: Image.Image, target_size: int = 64) -> np.ndarray:
    """Extract normalized white-ink stroke binary mask (robust to stone brightness drift)."""
    gray = crop.convert("L").resize((target_size, target_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    # Local background subtraction handles uneven rubbing density across the stone.
    bg = np.asarray(gray.filter(ImageFilter.BoxBlur(7)), dtype=np.float32)
    diff = arr - bg
    # Adaptive threshold: combine local contrast and global percentile.
    hi = max(18.0, float(np.percentile(arr, 88)) - float(np.median(arr))) * 0.45
    mask = (diff >= max(14.0, hi * 0.6)) & (arr >= float(np.median(arr)) + hi * 0.4)
    # Drop tiny 1px speckles via median check (keep if >=2 neighbors in 3x3).
    if mask.sum() > 10:
        padded = np.pad(mask.astype(np.uint8), 1, mode="constant")
        nbr = sum(
            padded[dy:dy + target_size, dx:dx + target_size]
            for dy in range(3) for dx in range(3)
        )
        mask = mask & (nbr >= 3)
    return mask


def _best_shift_residual_score(obs_mask: np.ndarray, tpl_mask: np.ndarray, max_shift: int = 3) -> dict[str, float]:
    """Asymmetric residual-stroke compatibility with small shift search.

    Damaged rubbings can LOSE strokes (so template pixels absent in obs are tolerated),
    while crisp OBSERVED strokes absent in the template are strong counter-evidence.
    """
    h, w = obs_mask.shape
    obs_sum = int(obs_mask.sum())
    tpl_sum = int(tpl_mask.sum())
    if obs_sum < 8 or tpl_sum < 8:
        return {"score": 0.0, "obs_recall": 0.0, "dice": 0.0, "iou": 0.0, "contra": 1.0, "dx": 0, "dy": 0}

    # Dilate template by 1px to tolerate natural hand-carved stroke-width jitter.
    tpl_im = Image.fromarray((tpl_mask.astype(np.uint8) * 255), mode="L")
    tpl_dil = np.asarray(tpl_im.filter(ImageFilter.MaxFilter(3)), dtype=np.uint8) > 127
    obs_im = Image.fromarray((obs_mask.astype(np.uint8) * 255), mode="L")
    obs_dil = np.asarray(obs_im.filter(ImageFilter.MaxFilter(3)), dtype=np.uint8) > 127

    best = None
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            y0_o, y1_o = max(0, dy), min(h, h + dy)
            x0_o, x1_o = max(0, dx), min(w, w + dx)
            y0_t, y1_t = y0_o - dy, y1_o - dy
            x0_t, x1_t = x0_o - dx, x1_o - dx

            o = obs_mask[y0_o:y1_o, x0_o:x1_o]
            t = tpl_mask[y0_t:y1_t, x0_t:x1_t]
            t_d = tpl_dil[y0_t:y1_t, x0_t:x1_t]
            o_d = obs_dil[y0_o:y1_o, x0_o:x1_o]

            inter_ot = float((o & t_d).sum())
            inter_to = float((t & o_d).sum())
            obs_rec = inter_ot / max(1.0, float(o.sum()))
            tpl_rec = inter_to / max(1.0, float(t.sum()))
            dice = (inter_ot + inter_to) / max(1.0, float(o.sum() + t.sum()))
            union = float((o | t).sum())
            iou = float((o & t).sum()) / max(1.0, union)
            contra = 1.0 - obs_rec
            # Asymmetric score favors explaining ALL surviving strokes while still rewarding Dice.
            score = 0.60 * obs_rec + 0.30 * dice + 0.10 * tpl_rec
            if best is None or score > best["score"]:
                best = {
                    "score": round(score, 4),
                    "obs_recall": round(obs_rec, 4),
                    "dice": round(dice, 4),
                    "iou": round(iou, 4),
                    "contra": round(contra, 4),
                    "dx": dx,
                    "dy": dy,
                }
    return best  # type: ignore[return-value]


def _render_modern_font_mask(ch: str, target_size: int = 64, font_paths: list[str] | None = None) -> np.ndarray | None:
    """Render a modern standard glyph as a white-ink-on-dark-stone binary stroke mask."""
    candidates = font_paths or [
        "UniHIR/font/TH-Tshyn-P0.ttf",
        "UniHIR/font/TH-Tshyn-P1.ttf",
        "UniHIR/font/KaiXinSongA.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        "/usr/share/fonts/truetype/noto/NotoSerifCJK-Regular.ttc",
    ]
    font = None
    for fp in candidates:
        try:
            font = ImageFont.truetype(fp, int(target_size * 0.78))
            break
        except OSError:
            continue
    if font is None:
        return None
    im = Image.new("L", (target_size, target_size), 0)
    dr = ImageDraw.Draw(im)
    bbox = dr.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if tw <= 0 or th <= 0:
        return None
    ox = (target_size - tw) // 2 - bbox[0]
    oy = (target_size - th) // 2 - bbox[1]
    dr.text((ox, oy), ch, fill=255, font=font)
    arr = np.asarray(im, dtype=np.uint8)
    return arr > 110


@dataclass
class GlyphInstance:
    cell_id: str
    char: str
    canon: str
    bbox_px: list[int]
    crop: Image.Image
    mask: np.ndarray
    conf: float


class SameSteleGlyphBank:
    """Indexes high-confidence intact carved glyph instances on the same stele."""

    def __init__(self, target_size: int = 64):
        self.target_size = target_size
        self.by_canon: dict[str, list[GlyphInstance]] = defaultdict(list)

    @classmethod
    def build_from_cells(
        cls,
        image: Image.Image,
        cells: list[dict[str, Any]],
        *,
        target_size: int = 64,
        min_conf: float = 0.65,
        require_no_dgl_damage: bool = True,
    ) -> "SameSteleGlyphBank":
        bank = cls(target_size=target_size)
        for c in cells:
            ch = c.get("visual_char")
            if not ch:
                continue
            if c.get("visual_status") != "intact":
                continue
            if require_no_dgl_damage and (c.get("dgl_draft") or {}).get("damaged"):
                continue
            if float(c.get("visual_conf", 1.0)) < min_conf:
                continue
            x0, y0, x1, y1 = c["bbox_px"]
            crop = image.crop((x0, y0, x1, y1)).convert("RGB")
            mask = _extract_stroke_mask(crop, target_size=target_size)
            if mask.sum() < 20:
                continue
            ck = canonical_char(ch)
            if not ck:
                continue
            bank.by_canon[ck].append(GlyphInstance(
                cell_id=c["cell_id"],
                char=ch,
                canon=ck,
                bbox_px=list(c["bbox_px"]),
                crop=crop,
                mask=mask,
                conf=float(c.get("visual_conf", 1.0)),
            ))
        for ck in bank.by_canon:
            bank.by_canon[ck].sort(key=lambda g: -g.conf)
        return bank

    def find_same_glyph(self, ch: str, *, exclude_cell_id: str | None = None, limit: int = 4) -> list[GlyphInstance]:
        ck = canonical_char(ch)
        if not ck or ck not in self.by_canon:
            return []
        insts = [g for g in self.by_canon[ck] if g.cell_id != exclude_cell_id]
        return insts[:limit]

    def stats(self) -> dict[str, Any]:
        return {
            "unique_chars": len(self.by_canon),
            "total_instances": sum(len(v) for v in self.by_canon.values()),
            "repeated_chars": sum(1 for v in self.by_canon.values() if len(v) >= 2),
        }

    def match_residual_strokes(
        self,
        target_crop: Image.Image,
        candidate_char: str,
        *,
        exclude_cell_id: str | None = None,
        use_font_fallback: bool = True,
        max_shift: int = 3,
    ) -> dict[str, Any]:
        """Score compatibility of a candidate character against observed surviving strokes."""
        obs_mask = _extract_stroke_mask(target_crop, target_size=self.target_size)
        same_insts = self.find_same_glyph(candidate_char, exclude_cell_id=exclude_cell_id, limit=5)
        if same_insts:
            best_res = None
            best_ref = None
            for inst in same_insts:
                res = _best_shift_residual_score(obs_mask, inst.mask, max_shift=max_shift)
                if best_res is None or res["score"] > best_res["score"]:
                    best_res = res
                    best_ref = inst
            return {
                "char": candidate_char,
                "source": "same_stele",
                "ref_cell_id": best_ref.cell_id if best_ref else None,
                "ref_char": best_ref.char if best_ref else None,
                "num_same_stele_refs": len(same_insts),
                **best_res,  # type: ignore[arg-type]
            }
        if use_font_fallback:
            fmask = _render_modern_font_mask(candidate_char, target_size=self.target_size)
            if fmask is not None:
                res = _best_shift_residual_score(obs_mask, fmask, max_shift=max_shift)
                return {
                    "char": candidate_char,
                    "source": "modern_font",
                    "ref_cell_id": None,
                    "ref_char": candidate_char,
                    "num_same_stele_refs": 0,
                    **res,
                }
        return {"char": candidate_char, "source": "unavailable", "score": 0.0, "obs_recall": 0.0, "dice": 0.0, "iou": 0.0, "contra": 1.0}


# ---------------------------------------------------------------------------
# Visual diagnostic tool renderers (zero-heuristic raw views & evidence panels)
# ---------------------------------------------------------------------------

def render_inspect_cell(image: Image.Image, cell: dict[str, Any], pad_ratio: float = 0.25) -> Image.Image:
    """Raw unenhanced crop of a single cell (no contrast/gamma distortion)."""
    x0, y0, x1, y1 = cell["bbox_px"]
    bw, bh = x1 - x0, y1 - y0
    box = (
        max(0, int(x0 - bw * pad_ratio)),
        max(0, int(y0 - bh * pad_ratio)),
        min(image.width, int(x1 + bw * pad_ratio)),
        min(image.height, int(y1 + bh * pad_ratio)),
    )
    crop = image.crop(box).convert("RGB")
    scale = max(1.0, 224 / max(1, min(crop.size)))
    if scale > 1.0:
        crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.LANCZOS)
    return crop


def render_inspect_context(image: Image.Image, cells: list[dict[str, Any]], target_cell: dict[str, Any], radius: int = 2) -> Image.Image:
    """Vertical column context strip showing neighboring cells above/below the target."""
    col = target_cell["column"]
    row = target_cell["row"]
    neighbors = [c for c in cells if c["column"] == col and abs(c["row"] - row) <= radius]
    neighbors.sort(key=lambda c: c["row"])
    x0 = max(0, min(c["bbox_px"][0] for c in neighbors) - 18)
    x1 = min(image.width, max(c["bbox_px"][2] for c in neighbors) + 18)
    y0 = max(0, min(c["bbox_px"][1] for c in neighbors) - 18)
    y1 = min(image.height, max(c["bbox_px"][3] for c in neighbors) + 18)
    crop = image.crop((x0, y0, x1, y1)).convert("RGB")
    dr = ImageDraw.Draw(crop)
    tx0, ty0, tx1, ty1 = target_cell["bbox_px"]
    dr.rectangle((tx0 - x0, ty0 - y0, tx1 - x0, ty1 - y0), outline=(255, 80, 0), width=3)
    return crop


def render_inspect_damage(image: Image.Image, dgl_mask: Image.Image | None, cell: dict[str, Any], pad_ratio: float = 0.6) -> Image.Image:
    """Side-by-side raw cell neighborhood and DGL damage heatmap overlay."""
    x0, y0, x1, y1 = cell["bbox_px"]
    bw, bh = x1 - x0, y1 - y0
    box = (
        max(0, int(x0 - bw * pad_ratio)),
        max(0, int(y0 - bh * pad_ratio)),
        min(image.width, int(x1 + bw * pad_ratio)),
        min(image.height, int(y1 + bh * pad_ratio)),
    )
    raw = image.crop(box).convert("RGB")
    if dgl_mask is None:
        return raw
    dm = dgl_mask.convert("L")
    if dm.size != image.size:
        dm = dm.resize(image.size, Image.Resampling.NEAREST)
    dm_crop = np.asarray(dm.crop(box), dtype=np.float32) / 255.0
    ov = np.asarray(raw, dtype=np.float32).copy()
    ov[:, :, 0] = np.clip(ov[:, :, 0] * (1 - 0.5 * dm_crop) + 255.0 * 0.5 * dm_crop, 0, 255)
    ov[:, :, 1] = np.clip(ov[:, :, 1] * (1 - 0.5 * dm_crop) + 140.0 * 0.5 * dm_crop, 0, 255)
    ov[:, :, 2] = np.clip(ov[:, :, 2] * (1 - 0.5 * dm_crop), 0, 255)
    ov_im = Image.fromarray(ov.astype(np.uint8))
    canvas = Image.new("RGB", (raw.width * 2 + 8, raw.height), (20, 20, 20))
    canvas.paste(raw, (0, 0))
    canvas.paste(ov_im, (raw.width + 8, 0))
    return canvas


def render_compare_glyph(
    image: Image.Image,
    bank: SameSteleGlyphBank,
    cell: dict[str, Any],
    candidates: list[str],
    *,
    panel_size: int = 112,
) -> Image.Image:
    """Visual strip comparing target crop against same-stele / font templates for each candidate."""
    target = render_inspect_cell(image, cell, pad_ratio=0.1).resize((panel_size, panel_size), Image.Resampling.LANCZOS)
    tiles = [target]
    for ch in candidates[:4]:
        same = bank.find_same_glyph(ch, exclude_cell_id=cell["cell_id"], limit=1)
        if same:
            tiles.append(same[0].crop.resize((panel_size, panel_size), Image.Resampling.LANCZOS))
        else:
            fm = _render_modern_font_mask(ch, target_size=panel_size)
            if fm is not None:
                tiles.append(Image.fromarray((fm.astype(np.uint8) * 255), mode="L").convert("RGB"))
            else:
                tiles.append(Image.new("RGB", (panel_size, panel_size), (40, 40, 40)))
    gap = 6
    canvas = Image.new("RGB", (len(tiles) * panel_size + (len(tiles) + 1) * gap, panel_size + 2 * gap), (18, 24, 38))
    for i, t in enumerate(tiles):
        canvas.paste(t, (gap + i * (panel_size + gap), gap))
    return canvas


def format_inspect_alignment(cell: dict[str, Any]) -> dict[str, Any]:
    """Structured tool output exposing all active alignment paths and anchor context."""
    return {
        "cell_id": cell["cell_id"],
        "visual_candidates": cell.get("visual_candidates") or [],
        "alignment": cell.get("alignment"),
        "alignment_ambiguous": bool(cell.get("alignment_ambiguous")),
        "alignment_paths": cell.get("alignment_paths") or [],
        "text_hypotheses": cell.get("text_hypotheses") or [],
    }
