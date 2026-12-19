"""Agent-callable grid auditing and discrete column box refinement tools (CPU-only).

Design principle: never ask a VLM to hallucinate raw pixel coordinates [x0, y0, x1, y1].
Instead:
  1. `locate_grid(..., elastic_snap=True)` fixes systematic carving/perspective drift via 1D Viterbi DP.
  2. `score_column_centering()` detects any remaining misaligned columns (e.g. gutters inside box center).
  3. `render_column_shift_choices()` draws discrete labeled shifts (L2 / L1 / 0 / R1 / R2) for optional VLM audit.
  4. `apply_column_shift()` applies a bounded, auditable shift (bumping `geometry_version` and recording `grid_adjustments`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def zoom_region_view(
    img: Image.Image,
    bbox_px: list[int] | tuple[int, int, int, int],
    *,
    zoom: float = 3.0,
    pad_ratio: float = 0.65,
    show_box: bool = True,
    label: str | None = None,
) -> tuple[Image.Image, list[int]]:
    """Agent local magnification tool: render side-by-side raw + autocontrast zoomed crop.

    The left panel is always 100% unoccluded raw pixels so faint carved strokes stay intact;
    the right panel shows autocontrast enhancement (and an optional green target box outline).
    Returns (composite_image, crop_bbox_px [cx0, cy0, cx1, cy1]).
    """
    w, h = img.size
    x0, y0, x1, y1 = [int(v) for v in bbox_px]
    bw, bh = max(8, x1 - x0), max(8, y1 - y0)
    pad_x = max(8, int(round(bw * pad_ratio)))
    pad_y = max(8, int(round(bh * pad_ratio)))
    cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    cx1, cy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)

    raw = img.crop((cx0, cy0, cx1, cy1)).convert("RGB")
    enh = ImageOps.autocontrast(raw.convert("L"), cutoff=1).convert("RGB")
    zw = max(64, int(round(raw.width * zoom)))
    zh = max(64, int(round(raw.height * zoom)))
    raw_z = raw.resize((zw, zh), Image.Resampling.LANCZOS)
    enh_z = enh.resize((zw, zh), Image.Resampling.LANCZOS)

    if show_box:
        ed = ImageDraw.Draw(enh_z)
        ed.rectangle(
            [(x0 - cx0) * zoom, (y0 - cy0) * zoom, (x1 - cx0) * zoom, (y1 - cy0) * zoom],
            outline=(55, 240, 160), width=2,
        )

    sep = 12
    hdr = 26 if label else 0
    canvas = Image.new("RGB", (zw * 2 + sep, zh + hdr), (20, 22, 28))
    if label:
        cd = ImageDraw.Draw(canvas)
        cd.text((8, 6), f"{label} (raw | enhanced {zoom:.1f}x)", fill=(255, 224, 110))
    canvas.paste(raw_z, (0, hdr))
    canvas.paste(enh_z, (zw + sep, hdr))
    return canvas, [cx0, cy0, cx1, cy1]


def apply_box_adjust_discrete(
    bbox_px: list[int] | tuple[int, int, int, int],
    image_size: tuple[int, int],
    *,
    dx_q: int = 0,
    dy_q: int = 0,
    dw_q: int = 0,
    dh_q: int = 0,
    pitch_x: float = 56.0,
    pitch_y: float = 54.0,
) -> list[int]:
    """Bounded discrete single-glyph box adjustment (shift + resize without raw pixel regression).

    dx_q, dy_q in {-2..2} (steps of 0.14*pitch_x / 0.18*pitch_y);
    dw_q, dh_q in {-1, 0, 1} (steps of ±0.12*pitch).
    """
    w, h = int(image_size[0]), int(image_size[1])
    x0, y0, x1, y1 = [int(v) for v in bbox_px]
    bw, bh = max(12, x1 - x0), max(12, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    dx_q = max(-2, min(2, int(dx_q)))
    dy_q = max(-2, min(2, int(dy_q)))
    dw_q = max(-1, min(1, int(dw_q)))
    dh_q = max(-1, min(1, int(dh_q)))

    nbw = int(round(max(pitch_x * 0.45, min(pitch_x * 1.30, bw + dw_q * pitch_x * 0.12))))
    nbh = int(round(max(pitch_y * 0.45, min(pitch_y * 1.30, bh + dh_q * pitch_y * 0.12))))
    ncx = cx + dx_q * max(3.0, pitch_x * 0.14)
    ncy = cy + dy_q * max(3.0, pitch_y * 0.18)

    nx0 = max(0, min(w - nbw, int(round(ncx - nbw * 0.5))))
    ny0 = max(0, min(h - nbh, int(round(ncy - nbh * 0.5))))
    return [nx0, ny0, min(w, nx0 + nbw), min(h, ny0 + nbh)]


def score_column_centering(gray: np.ndarray, col_cells: list[dict[str, Any]]) -> dict[str, float]:
    """Return stroke-energy centering score (>1.0 well centered, <0.85 riding on a column gutter)."""
    if not col_cells:
        return {"centering_ratio": 1.0, "center_energy": 0.0, "edge_energy": 0.0}
    h, w = gray.shape
    x0 = max(0, min(int(c["bbox_px"][0]) for c in col_cells))
    x1 = min(w, max(int(c["bbox_px"][2]) for c in col_cells))
    y0 = max(0, min(int(c["bbox_px"][1]) for c in col_cells))
    y1 = min(h, max(int(c["bbox_px"][3]) for c in col_cells))
    patch = gray[y0:y1, x0:x1]
    if patch.shape[1] < 10 or patch.shape[0] < 20:
        return {"centering_ratio": 1.0, "center_energy": 0.0, "edge_energy": 0.0}
    gx = np.abs(np.diff(patch, axis=1, prepend=patch[:, :1]))
    med = float(np.median(patch))
    fg = (patch >= med + 25.0).astype(np.float32)
    energy = (fg * gx).mean(axis=0)
    cw = len(energy)
    c_lo, c_hi = int(cw * 0.22), max(int(cw * 0.22) + 1, int(cw * 0.78))
    center_e = float(energy[c_lo:c_hi].mean())
    edges = np.concatenate([energy[:c_lo], energy[c_hi:]])
    edge_e = float(edges.mean()) if edges.size else 1e-6
    ratio = center_e / max(1e-6, edge_e)
    return {
        "centering_ratio": round(ratio, 3),
        "center_energy": round(center_e, 3),
        "edge_energy": round(edge_e, 3),
    }


def apply_column_shift(
    col_cells: list[dict[str, Any]],
    dx_px: int,
    image_width: int,
    *,
    reason: str = "agent_adjust_box",
    max_abs_shift: int = 36,
) -> list[dict[str, Any]]:
    """Apply a bounded horizontal shift to every cell in one column and bump geometry_version."""
    dx = int(max(-max_abs_shift, min(max_abs_shift, dx_px)))
    for c in col_cells:
        x0, y0, x1, y1 = [int(v) for v in c["bbox_px"]]
        bw = x1 - x0
        nx0 = max(0, min(image_width - bw, x0 + dx))
        nx1 = min(image_width, nx0 + bw)
        c["bbox_px"] = [nx0, y0, nx1, y1]
        c["geometry_version"] = int(c.get("geometry_version", 1)) + 1
        c.setdefault("grid_adjustments", []).append({"dx_px": dx, "reason": reason})
    return col_cells


def render_column_shift_choices(
    img: Image.Image,
    col_cells: list[dict[str, Any]],
    offsets: tuple[int, ...] = (-24, -12, 0, 12, 24),
) -> Image.Image:
    """Render side-by-side column strips overlaid with discrete candidate box shifts for VLM selection."""
    from PIL import ImageFont
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    w, h = img.size
    bx0 = min(int(c["bbox_px"][0]) for c in col_cells)
    bx1 = max(int(c["bbox_px"][2]) for c in col_cells)
    by0 = max(0, min(int(c["bbox_px"][1]) for c in col_cells))
    by1 = min(h, max(int(c["bbox_px"][3]) for c in col_cells))
    pad = max(32, max(abs(o) for o in offsets) + 12)
    cx0, cx1 = max(0, bx0 - pad), min(w, bx1 + pad)
    crop_w, crop_h = cx1 - cx0, by1 - by0
    gap = 12
    header = 44
    canvas = Image.new("RGB", (len(offsets) * crop_w + (len(offsets) - 1) * gap, crop_h + header), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        try:
            font = ImageFont.truetype(fp, 22)
            break
        except Exception:
            continue
    # Neutral identical styling (A/B/C/D/E, same color!) eliminates VLM confirmation bias
    # toward a green box labeled "0=current"!
    labels = ["A", "B", "C", "D", "E"] if len(offsets) == 5 else [str(i + 1) for i in range(len(offsets))]
    neutral_color = (255, 210, 60)
    for idx, (dx, lbl) in enumerate(zip(offsets, labels)):
        ox = idx * (crop_w + gap)
        strip = img.crop((cx0, by0, cx1, by1)).convert("RGB")
        sd = ImageDraw.Draw(strip)
        sx0 = max(0, bx0 + dx - cx0)
        sx1 = min(crop_w - 1, bx1 + dx - cx0)
        sd.rectangle([sx0, 2, sx1, crop_h - 3], outline=neutral_color, width=3)
        canvas.paste(strip, (ox, header))
        draw.text((ox + crop_w // 2 - 12, 9), lbl, fill=neutral_color, font=font)
    return canvas


def audit_grid_columns(img: Image.Image, cells: list[dict[str, Any]], *, warn_ratio: float = 0.85) -> list[dict[str, Any]]:
    """Audit all columns and report any poorly centered candidates for agent inspection."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    by_col: dict[int, list[dict[str, Any]]] = {}
    for c in cells:
        by_col.setdefault(int(c["column"]), []).append(c)
    flagged = []
    for cid in sorted(by_col):
        sc = score_column_centering(gray, by_col[cid])
        if sc["centering_ratio"] < warn_ratio:
            flagged.append({"column": cid, **sc})
    return flagged
