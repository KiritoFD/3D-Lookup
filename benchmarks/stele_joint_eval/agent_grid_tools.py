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
from PIL import Image, ImageDraw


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
    col_cells = sorted(col_cells, key=lambda c: int(c["row"]))
    w, h = img.size
    bx0 = min(int(c["bbox_px"][0]) for c in col_cells)
    bx1 = max(int(c["bbox_px"][2]) for c in col_cells)
    by0 = max(0, min(int(c["bbox_px"][1]) for c in col_cells))
    by1 = min(h, max(int(c["bbox_px"][3]) for c in col_cells))
    pad = max(32, max(abs(o) for o in offsets) + 12)
    cx0, cx1 = max(0, bx0 - pad), min(w, bx1 + pad)
    crop_w, crop_h = cx1 - cx0, by1 - by0
    gap = 10
    header = 28
    canvas = Image.new("RGB", (len(offsets) * crop_w + (len(offsets) - 1) * gap, crop_h + header), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    labels = ["L2", "L1", "0", "R1", "R2"] if len(offsets) == 5 else [str(o) for o in offsets]
    for idx, (dx, lbl) in enumerate(zip(offsets, labels)):
        ox = idx * (crop_w + gap)
        strip = img.crop((cx0, by0, cx1, by1)).convert("RGB")
        sd = ImageDraw.Draw(strip)
        sx0 = max(0, bx0 + dx - cx0)
        sx1 = min(crop_w - 1, bx1 + dx - cx0)
        sd.rectangle([sx0, 2, sx1, crop_h - 3], outline=(60, 240, 150) if dx == 0 else (255, 200, 70), width=2)
        canvas.paste(strip, (ox, header))
        draw.text((ox + 8, 6), f"{lbl} ({dx:+d}px)", fill=(235, 240, 248))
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
