"""Agent v7 Same-Stele Glyph Bank (G0-G4), soft-stroke consensus & 4 damage heatmaps (B1/B2).

Also provides DGL-independent spatial/quality tools:
  - scan_region:           CV full-page + background anomaly heatmap (no DGL needed)
  - inspect_cells_batch:   4-8 char local panel preserving neighbor stroke width & stone grain
  - compare_local_quality: quantitative stroke contrast / width / background noise vs neighbors
  - render_g4_panel:       target + aligned consensus refs + registered diff map for VLM (G4)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from benchmarks.stele_joint_eval.chinese_variants import canonical_char
from benchmarks.stele_joint_eval.glyph_bank import _extract_stroke_mask, _render_modern_font_mask


def _soft_stroke_response(crop: Image.Image, target_size: int = 64) -> np.ndarray:
    """Continuous normalized white-ink stroke response O(x,y) in [0, 1] (noise-robust vs binary)."""
    gray = crop.convert("L").resize((target_size, target_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    # Two-scale local background subtraction cancels stone brightness drift & broad smears.
    bg = np.asarray(gray.filter(ImageFilter.BoxBlur(9)), dtype=np.float32)
    resp = np.maximum(0.0, arr - bg)
    # Gentle smoothing suppresses single-pixel stone speckles before normalization.
    resp_im = Image.fromarray(np.clip(resp, 0, 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=0.8)
    )
    resp = np.asarray(resp_im, dtype=np.float32)
    hi = float(np.percentile(resp, 98.5))
    lo = float(np.percentile(resp, 55.0))
    if hi - lo < 12.0:
        return np.zeros((target_size, target_size), dtype=np.float32)
    norm = np.clip((resp - lo) / (hi - lo), 0.0, 1.0)
    # Suppress tiny residual floor noise.
    norm = np.where(norm < 0.18, 0.0, (norm - 0.18) / 0.82)
    return norm.astype(np.float32)


def _approx_distance_field(soft_mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Fast chamfer-like soft proximity field (Gaussian + MaxFilter pyramid) for stroke tolerance."""
    im = Image.fromarray(np.clip(soft_mask * 255.0, 0, 255).astype(np.uint8), mode="L")
    sm = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=max(1.0, radius * 0.65))), dtype=np.float32) / 255.0
    mx = float(sm.max())
    if mx > 1e-4:
        sm = np.clip(sm / mx, 0.0, 1.0)
    return np.maximum(soft_mask, sm * 0.85)


def _scale_pad(arr: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-3:
        return arr
    h, w = arr.shape
    nh = max(8, int(round(h * scale)))
    nw = max(8, int(round(w * scale)))
    im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
    scaled = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (w, h), 0)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas.paste(scaled, (ox, oy))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def _shift_arr(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return arr
    h, w = arr.shape
    out = np.zeros_like(arr)
    y0_d, y1_d = max(0, dy), min(h, h + dy)
    x0_d, x1_d = max(0, dx), min(w, w + dx)
    y0_s, y1_s = y0_d - dy, y1_d - dy
    x0_s, x1_s = x0_d - dx, x1_d - dx
    out[y0_d:y1_d, x0_d:x1_d] = arr[y0_s:y1_s, x0_s:x1_s]
    return out


def _soft_align_score(
    obs: np.ndarray,
    tpl: np.ndarray,
    *,
    scales: tuple[float, ...] = (1.0,),
    max_shift: int = 3,
    reliability: np.ndarray | None = None,
) -> dict[str, Any]:
    """Soft-stroke asymmetric alignment using continuous response + chamfer proximity."""
    obs_sum = float(obs.sum())
    tpl_sum = float(tpl.sum())
    if obs_sum < 12.0 or tpl_sum < 12.0:
        return {"score": 0.0, "obs_recall": 0.0, "ncc": 0.0, "scale": 1.0, "dx": 0, "dy": 0, "aligned_tpl": tpl}

    obs_df = _approx_distance_field(obs, radius=2)
    obs_zero = obs - float(obs.mean())
    obs_norm = float(np.sqrt((obs_zero ** 2).sum())) + 1e-6

    best: dict[str, Any] | None = None
    step = 1 if max_shift <= 3 else 2
    for sc in scales:
        tpl_s = _scale_pad(tpl, sc)
        tpl_df = _approx_distance_field(tpl_s, radius=2)
        rel_s = _scale_pad(reliability, sc) if reliability is not None else np.ones_like(tpl_s)
        for dy in range(-max_shift, max_shift + 1, step):
            for dx in range(-max_shift, max_shift + 1, step):
                ts = _shift_arr(tpl_s, dx, dy)
                td = _shift_arr(tpl_df, dx, dy)
                rs = _shift_arr(rel_s, dx, dy) if reliability is not None else 1.0
                # Observed surviving strokes explained by template proximity field
                obs_w = obs * rs
                obs_rec = float((obs_w * td).sum()) / max(1e-4, float(obs_w.sum()))
                # Template strokes present in observed proximity field
                tpl_w = ts * rs
                tpl_rec = float((tpl_w * obs_df).sum()) / max(1e-4, float(tpl_w.sum()))
                # Weighted normalized cross-correlation (scale-invariant!)
                tz = ts - float(ts.mean())
                ncc = float((obs_zero * tz).sum()) / (obs_norm * (float(np.sqrt((tz ** 2).sum())) + 1e-6))
                ncc_01 = max(0.0, min(1.0, (ncc + 1.0) * 0.5))
                score = 0.45 * obs_rec + 0.35 * ncc_01 + 0.20 * tpl_rec
                if best is None or score > best["score"]:
                    best = {
                        "score": round(score, 4),
                        "obs_recall": round(obs_rec, 4),
                        "tpl_recall": round(tpl_rec, 4),
                        "ncc": round(ncc, 4),
                        "scale": sc,
                        "dx": dx,
                        "dy": dy,
                        "aligned_tpl": ts,
                        "aligned_rel": rs if isinstance(rs, np.ndarray) else np.ones_like(ts),
                    }
    return best  # type: ignore[return-value]


@dataclass
class SoftGlyphInstance:
    cell_id: str
    char: str
    canon: str
    bbox_px: list[int]
    crop: Image.Image
    bin_mask: np.ndarray
    soft: np.ndarray
    conf: float


class GlyphBankV7:
    """Multi-instance soft-stroke same-stele glyph bank supporting G0-G4 + B2 damage maps."""

    def __init__(self, target_size: int = 64):
        self.target_size = target_size
        self.by_canon: dict[str, list[SoftGlyphInstance]] = defaultdict(list)

    @classmethod
    def build_from_cells(
        cls,
        image: Image.Image,
        cells: list[dict[str, Any]],
        *,
        target_size: int = 64,
        min_conf: float = 0.55,
    ) -> "GlyphBankV7":
        bank = cls(target_size=target_size)
        for c in cells:
            ch = c.get("visual_char")
            if not ch:
                continue
            integ = (c.get("v7_state") or {}).get("integrity") or (
                "intact" if c.get("visual_status") == "intact" else "other"
            )
            if integ != "intact":
                continue
            if (c.get("dgl_draft") or {}).get("damaged"):
                continue
            if float(c.get("visual_conf", 1.0)) < min_conf:
                continue
            x0, y0, x1, y1 = c["bbox_px"]
            crop = image.crop((x0, y0, x1, y1)).convert("RGB")
            soft = _soft_stroke_response(crop, target_size=target_size)
            if float(soft.sum()) < 25.0:
                continue
            bmask = _extract_stroke_mask(crop, target_size=target_size)
            ck = canonical_char(ch)
            if not ck:
                continue
            bank.by_canon[ck].append(SoftGlyphInstance(
                cell_id=c["cell_id"], char=ch, canon=ck, bbox_px=list(c["bbox_px"]),
                crop=crop, bin_mask=bmask, soft=soft, conf=float(c.get("visual_conf", 1.0)),
            ))
        for ck in bank.by_canon:
            bank.by_canon[ck].sort(key=lambda g: -g.conf)
        return bank

    def build_consensus_template(
        self,
        char: str,
        *,
        exclude_cell_id: str | None = None,
        max_refs: int = 5,
    ) -> dict[str, Any] | None:
        ck = canonical_char(char)
        refs = [g for g in self.by_canon.get(ck, []) if g.cell_id != exclude_cell_id][:max_refs]
        if not refs:
            return None
        # Register subsequent refs to the highest-conf anchor ref so strokes stack cleanly.
        base = refs[0].soft
        aligned_stack = [base]
        for g in refs[1:]:
            res = _soft_align_score(base, g.soft, scales=(0.94, 1.0, 1.06), max_shift=4)
            aligned_stack.append(res["aligned_tpl"])
        stack = np.stack(aligned_stack, axis=0)
        consensus = np.median(stack, axis=0).astype(np.float32) if len(stack) >= 3 else np.mean(stack, axis=0).astype(np.float32)
        if len(stack) >= 2:
            # High cross-instance variance -> calligraphic variation -> lower reliability weight!
            std = np.std(stack, axis=0).astype(np.float32)
            reliability = np.clip(1.0 - std * 1.8, 0.25, 1.0).astype(np.float32)
        else:
            reliability = np.ones_like(consensus, dtype=np.float32) * 0.85
        return {
            "char": refs[0].char,
            "canon": ck,
            "consensus": consensus,
            "reliability": reliability,
            "n_refs": len(refs),
            "refs": refs,
        }

    def score_candidate(
        self,
        crop: Image.Image,
        char: str,
        *,
        method: str = "G3",
        exclude_cell_id: str | None = None,
    ) -> dict[str, Any]:
        """Score a candidate char under G0 (font), G1 (binary), G2 (soft), or G3 (consensus+multi-scale)."""
        if method == "G0":
            fm = _render_modern_font_mask(char, target_size=self.target_size)
            if fm is None:
                return {"score": None, "status": "no_evidence", "source": "modern_font"}
            soft_o = _soft_stroke_response(crop, target_size=self.target_size)
            res = _soft_align_score(soft_o, fm.astype(np.float32), scales=(1.0,), max_shift=3)
            return {"score": res["score"], "status": "ok", "source": "modern_font", "obs_recall": res["obs_recall"], "ncc": res["ncc"]}

        ck = canonical_char(char)
        refs = [g for g in self.by_canon.get(ck, []) if g.cell_id != exclude_cell_id]
        if not refs:
            return {"score": None, "status": "no_evidence", "source": "same_stele"}

        if method == "G1":
            from benchmarks.stele_joint_eval.glyph_bank import _best_shift_residual_score
            obs_b = _extract_stroke_mask(crop, target_size=self.target_size)
            best = max(
                (_best_shift_residual_score(obs_b, g.bin_mask, max_shift=3) for g in refs[:5]),
                key=lambda r: r["score"],
            )
            return {"score": best["score"], "status": "ok", "source": "same_stele_bin", "obs_recall": best["obs_recall"]}

        soft_o = _soft_stroke_response(crop, target_size=self.target_size)
        if float(soft_o.sum()) < 12.0:
            return {"score": None, "status": "no_evidence", "source": "same_stele"}

        if method == "G2":
            best = max(
                (_soft_align_score(soft_o, g.soft, scales=(1.0,), max_shift=3) for g in refs[:5]),
                key=lambda r: r["score"],
            )
            return {"score": best["score"], "status": "ok", "source": "same_stele_soft", "obs_recall": best["obs_recall"], "ncc": best["ncc"]}

        # G3: multi-scale + multi-instance consensus template
        cons = self.build_consensus_template(char, exclude_cell_id=exclude_cell_id)
        if cons is None:
            return {"score": None, "status": "no_evidence", "source": "same_stele"}
        res = _soft_align_score(
            soft_o, cons["consensus"],
            scales=(0.92, 1.0, 1.08), max_shift=4,
            reliability=cons["reliability"],
        )
        return {
            "score": res["score"],
            "status": "ok",
            "source": "same_stele_consensus",
            "n_refs": cons["n_refs"],
            "obs_recall": res["obs_recall"],
            "tpl_recall": res["tpl_recall"],
            "ncc": res["ncc"],
        }

    def diagnose_damage(
        self,
        crop: Image.Image,
        candidate_char: str,
        *,
        exclude_cell_id: str | None = None,
    ) -> dict[str, Any]:
        """B2: Derive 4 diagnostic maps (missing, extra, surviving, uncertainty) from soft O vs consensus T.

        Abstains strictly with status='no_evidence' when no same-stele reference exists,
        surviving ink is insufficient, or registration fails.
        """
        cons = self.build_consensus_template(candidate_char, exclude_cell_id=exclude_cell_id)
        if cons is None:
            return {"status": "no_evidence", "reason": "no_same_stele_ref", "char": candidate_char}
        obs = _soft_stroke_response(crop, target_size=self.target_size)
        if float(obs.sum()) < 15.0:
            return {"status": "no_evidence", "reason": "too_little_ink", "char": candidate_char}

        res = _soft_align_score(
            obs, cons["consensus"],
            scales=(0.92, 1.0, 1.08), max_shift=4,
            reliability=cons["reliability"],
        )
        if res["score"] < 0.25:
            return {"status": "no_evidence", "reason": "registration_failed", "char": candidate_char, "compatibility_score": res["score"]}

        T = res["aligned_tpl"]
        R = res["aligned_rel"]
        O = obs
        # 4 B2 heatmaps
        m_missing = np.maximum(0.0, T - O) * R
        m_extra = np.maximum(0.0, O - T) * R
        m_surviving = np.minimum(O, T)
        m_uncertainty = np.clip(1.0 - R, 0.0, 1.0) * np.maximum(T, O)

        t_mass = float((T * R).sum()) + 1e-6
        o_mass = float((O * R).sum()) + 1e-6
        return {
            "status": "diagnosed",
            "char": candidate_char,
            "n_refs": cons["n_refs"],
            "compatibility_score": res["score"],
            "missing_stroke_ratio": round(float(m_missing.sum() / t_mass), 4),
            "extra_ink_ratio": round(float(m_extra.sum() / o_mass), 4),
            "surviving_ratio": round(float(m_surviving.sum() / t_mass), 4),
            "uncertainty_ratio": round(float(m_uncertainty.sum() / max(1e-6, float(np.maximum(T, O).sum()))), 4),
            "maps": {
                "missing": m_missing,
                "extra": m_extra,
                "surviving": m_surviving,
                "uncertainty": m_uncertainty,
                "consensus": T,
                "observed": O,
            },
        }


# ---------------------------------------------------------------------------
# DGL-independent spatial & relative quality tools (A2)
# ---------------------------------------------------------------------------

def scan_region_cv(image: Image.Image, cells: list[dict[str, Any]]) -> dict[str, Any]:
    """L0 DGL-independent full-page & background texture anomaly map using robust local statistics."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    g_im = Image.fromarray(gray.astype(np.uint8), mode="L")
    local_mean = np.asarray(g_im.filter(ImageFilter.BoxBlur(14)), dtype=np.float32)
    local_sq = np.asarray(Image.fromarray(np.clip((gray ** 2) / 255.0, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.BoxBlur(14)), dtype=np.float32) * 255.0
    local_std = np.sqrt(np.maximum(0.0, local_sq - local_mean ** 2))

    # Exclude bright white outer scan margins.
    non_margin = gray < 238.0
    if non_margin.sum() < 0.2 * h * w:
        non_margin = np.ones((h, w), dtype=bool)
    med_mean = float(np.median(local_mean[non_margin]))
    mad_mean = float(np.median(np.abs(local_mean[non_margin] - med_mean))) + 1.0
    # Spalled / smeared patches are unusually bright locally compared to dark stone background.
    z_bright = np.clip((local_mean - med_mean) / (3.0 * mad_mean), 0.0, 1.5)
    # Also detect dead flat smeared/blurred zones (low high-frequency edge energy inside rubbing).
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.clip(gx + gy, 0, 255).astype(np.uint8)
    local_sharp = np.asarray(Image.fromarray(grad, mode="L").filter(ImageFilter.BoxBlur(10)), dtype=np.float32)
    med_sharp = float(np.median(local_sharp[non_margin])) + 1.0
    blur_anom = np.clip((med_sharp - local_sharp) / max(1.0, 0.65 * med_sharp), 0.0, 1.0)
    med_std = float(np.median(local_std[non_margin])) + 1.0
    anom = np.clip(0.55 * z_bright + 0.30 * blur_anom + 0.15 * np.clip((local_std - med_std) / (2.5 * med_std), 0.0, 1.0), 0.0, 1.0)
    anom = anom * non_margin.astype(np.float32)

    flagged = 0
    for c in cells:
        x0, y0, x1, y1 = c["bbox_px"]
        patch = anom[y0:y1, x0:x1]
        sc = float(patch.mean()) if patch.size else 0.0
        c["region_anomaly"] = round(sc, 4)
        if sc >= 0.55:
            flagged += 1
    mask_bin = anom >= 0.48
    return {
        "anomaly_map": anom,
        "agent_bg_mask": Image.fromarray((mask_bin.astype(np.uint8) * 255), mode="L"),
        "flagged_cells": flagged,
        "mask_pixels": int(mask_bin.sum()),
    }


def compute_local_quality(image: Image.Image, cells: list[dict[str, Any]]) -> None:
    """Compare each cell's stroke contrast & local background noise against intact neighbors."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    stats = {}
    for c in cells:
        x0, y0, x1, y1 = c["bbox_px"]
        patch = gray[y0:y1, x0:x1]
        if patch.size == 0:
            stats[c["cell_id"]] = (0.0, 0.0, 0.0)
            continue
        p95, p50, p20 = float(np.percentile(patch, 95)), float(np.median(patch)), float(np.percentile(patch, 20))
        contrast = p95 - p50
        bg_noise = p50 - p20
        stats[c["cell_id"]] = (contrast, p50, bg_noise)
    # Global intact reference median
    intact_vals = [stats[c["cell_id"]] for c in cells if c.get("visual_status") == "intact" and stats[c["cell_id"]][0] > 10]
    ref_contrast = float(np.median([v[0] for v in intact_vals])) if intact_vals else 120.0
    ref_bg = float(np.median([v[1] for v in intact_vals])) if intact_vals else 35.0
    for c in cells:
        ct, bg, bn = stats[c["cell_id"]]
        c["local_quality"] = {
            "contrast": round(ct, 1),
            "bg_level": round(bg, 1),
            "relative_contrast_drop": round(max(0.0, 1.0 - ct / max(1.0, ref_contrast)), 3),
            "bg_noise_ratio": round(bg / max(10.0, ref_bg), 3),
        }


def render_inspect_cells_batch(image: Image.Image, cells: list[dict[str, Any]], batch_cells: list[dict[str, Any]]) -> Image.Image:
    """L2: 4-8 cell local panel preserving relative stroke width, clarity, and stone grain."""
    if not batch_cells:
        return Image.new("RGB", (128, 128), (20, 20, 20))
    # Place each cell with a small neighbor margin side-by-side in a horizontal labeled strip.
    tw, th, gap, hdr = 112, 112, 8, 24
    canvas = Image.new("RGB", (len(batch_cells) * tw + (len(batch_cells) + 1) * gap, th + hdr + 2 * gap), (15, 23, 42))
    dr = ImageDraw.Draw(canvas)
    for i, c in enumerate(batch_cells[:8]):
        x0, y0, x1, y1 = c["bbox_px"]
        pad = 8
        crop = image.crop((max(0, x0 - pad), max(0, y0 - pad), min(image.width, x1 + pad), min(image.height, y1 + pad))).convert("RGB")
        crop = crop.resize((tw, th), Image.Resampling.LANCZOS)
        ox = gap + i * (tw + gap)
        dr.text((ox + 4, 4), f"{i + 1}:{c['cell_id']}", fill=(248, 250, 252))
        canvas.paste(crop, (ox, hdr + gap))
    return canvas


def render_g4_comparison_panel(
    crop: Image.Image,
    diag: dict[str, Any],
    *,
    panel_size: int = 128,
) -> Image.Image:
    """G4: Show [target crop | consensus template | missing (red) | extra (cyan)] for VLM judgment."""
    tgt = crop.convert("RGB").resize((panel_size, panel_size), Image.Resampling.LANCZOS)
    maps = diag.get("maps") or {}
    if not maps:
        return tgt
    T = maps["consensus"]
    miss = maps["missing"]
    extra = maps["extra"]
    t_rgb = np.stack([T, T, T], axis=-1) * 255.0
    m_rgb = np.stack([np.clip(miss * 1.4, 0, 1) * 255.0, T * 80.0, T * 80.0], axis=-1)
    e_rgb = np.stack([T * 80.0, np.clip(extra * 1.4, 0, 1) * 255.0, np.clip(extra * 1.4, 0, 1) * 255.0], axis=-1)
    tiles = [
        tgt,
        Image.fromarray(t_rgb.astype(np.uint8)).resize((panel_size, panel_size), Image.Resampling.BILINEAR),
        Image.fromarray(m_rgb.astype(np.uint8)).resize((panel_size, panel_size), Image.Resampling.BILINEAR),
        Image.fromarray(e_rgb.astype(np.uint8)).resize((panel_size, panel_size), Image.Resampling.BILINEAR),
    ]
    gap, hdr = 6, 20
    labels = ["Target", "Consensus", "Missing(R)", "Extra(C)"]
    canvas = Image.new("RGB", (4 * panel_size + 5 * gap, panel_size + hdr + 2 * gap), (15, 23, 42))
    dr = ImageDraw.Draw(canvas)
    for i, (lbl, im) in enumerate(zip(labels, tiles)):
        x = gap + i * (panel_size + gap)
        dr.text((x + 4, 2), lbl, fill=(241, 245, 249))
        canvas.paste(im, (x, hdr + gap))
    return canvas
