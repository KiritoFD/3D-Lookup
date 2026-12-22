"""Map DGL components to eligible characters and feather edits in page coordinates."""

from __future__ import annotations

import itertools
from collections import Counter

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

SMART_MIN_BLUE = 0.35


def _blue_boxes(mask, pitch):
    """Keep single glyphs exact. Split joined blocks along both pitch axes."""
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    px, py = pitch
    for label, bounds in enumerate(ndimage.find_objects(labels), 1):
        ys, xs = bounds
        w, h = xs.stop - xs.start, ys.stop - ys.start
        if w < 0.4 * px or h < 0.4 * py:
            continue
        cols = max(1, int(w / px + 0.6))
        rows = max(1, int(h / py + 0.6))
        xedges = np.linspace(xs.start, xs.stop, cols + 1).round().astype(int)
        yedges = np.linspace(ys.start, ys.stop, rows + 1).round().astype(int)
        for y0, y1 in itertools.pairwise(yedges):
            for x0, x1 in itertools.pairwise(xedges):
                yy, xx = np.nonzero(labels[y0:y1, x0:x1] == label)
                if len(xx) < 0.18 * px * py:
                    continue
                box = [x0 + xx.min(), y0 + yy.min(), x0 + xx.max() + 1, y0 + yy.max() + 1]
                yield list(map(int, box)), "blue" if cols * rows == 1 else "split"


def _assign(boxes, proposals, pitch):
    if not boxes or not proposals:
        return {}
    a = np.asarray(boxes, dtype=float)[:, None, :]
    b = np.asarray([p[0] for p in proposals], dtype=float)[None, :, :]
    delta = (a[..., :2] + a[..., 2:] - b[..., :2] - b[..., 2:]) / (2 * pitch)
    dist = np.linalg.norm(delta, axis=-1)
    overlap = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    inter = np.maximum(overlap, 0).prod(axis=-1)
    area = (a[..., 2:] - a[..., :2]).prod(axis=-1) + (b[..., 2:] - b[..., :2]).prod(axis=-1)
    iou = inter / (area - inter)
    # Dummy columns let a slot abstain without forcing another slot off its best match.
    cost = np.where((dist <= 0.65) & (iou >= 0.18), dist + 0.25 * (1 - iou), 2.0)
    cost = np.pad(cost, ((0, 0), (0, len(boxes))), constant_values=1.0)
    ii, jj = linear_sum_assignment(cost)
    return {int(i): proposals[j] for i, j in zip(ii, jj) if j < len(proposals)}


def edit_window(box, pitch, size):
    """Two character pitches, never narrower than twice the observed glyph."""
    x0, y0, x1, y1 = box
    cx, cy = round((x0 + x1) / 2), round((y0 + y1) / 2)
    rx, ry = max(x1 - x0, round(pitch[0])), max(y1 - y0, round(pitch[1]))
    return [max(0, cx - rx), max(0, cy - ry), min(size[0], cx + rx), min(size[1], cy + ry)]


def plan_repair_boxes(ledger, mask: Image.Image | None, size, *, smart=False, min_blue=SMART_MIN_BLUE):
    """Update the live ledger or replay a saved smart ledger without another VLM call."""
    if not 0 <= min_blue <= 1:
        raise ValueError("min_blue must be in [0, 1]")
    cells = {c["cell_id"]: c for c in ledger["cells"]}
    physical = np.asarray([c["bbox_px"] for c in cells.values()], dtype=float)
    if not len(physical):
        raise ValueError("missing grid for DGL boxing")
    pitch = np.median(physical[:, 2:] - physical[:, :2], axis=0)
    if np.min(pitch) < 1:
        raise ValueError("invalid grid pitch")
    if mask is None:
        # The demo's --no-gpu path has OCR results but no DGL stage.
        smart = False
        blue = np.zeros((size[1], size[0]), dtype=bool)
    else:
        blue = np.asarray(mask.convert("L").resize(size, Image.Resampling.NEAREST)) > 127
    proposals = list(_blue_boxes(blue, pitch))
    candidates, boxes, gated = [], [], set()
    for slot in ledger["slots"]:
        evidence = slot.get("evidence_type")
        replay = smart and evidence == "hold_intact_match" and slot["disposition"] == "hold"
        if slot["disposition"] != "submit" and not replay:
            continue
        cid = slot["cell_id"]
        cell = cells.get(cid)
        box = slot.get("grid_glyph_bbox") or slot.get("glyph_bbox") or slot["bbox"]
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
            raise ValueError(f"invalid glyph box for {cid}")
        if replay or (smart and evidence == "submit_visual_text" and cell.get("visual_status") == "intact"):
            slot["disposition"] = cell["disposition"] = "hold"
            slot["evidence_type"] = cell["evidence_type"] = "hold_intact_match"
            slot["glyph_bbox"] = slot["bbox"] = box
            if "grid_cell_bbox" in slot:
                slot["cell_bbox"] = slot["grid_cell_bbox"]
            slot.pop("box_source", None)
            slot.pop("edit_bbox", None)
            cell.pop("edit_bbox_px", None)
            cell["glyph_bbox_px"] = box
            if not slot.get("recovered_character") or float(blue[y0:y1, x0:x1].mean()) < min_blue:
                continue
            gated.add(cid)
        candidates.append(slot)
        boxes.append(box)

    matches = _assign(boxes, proposals, pitch)
    counts = Counter()
    for i, slot in enumerate(candidates):
        cid = slot["cell_id"]
        if cid in gated:
            if i not in matches:
                continue
            slot["disposition"] = cells[cid]["disposition"] = "submit"
            slot["evidence_type"] = cells[cid]["evidence_type"] = "submit_visual_text"
        box, source = matches.get(i, (boxes[i], "grid"))
        # UniHIR accepts glyphs only inside cell_bbox. Preserve the original reading
        # cell separately when a better DGL box crosses its old grid boundary.
        cell_box = slot.get("grid_cell_bbox") or slot.get("cell_bbox") or boxes[i]
        envelope = [
            min(cell_box[0], box[0]),
            min(cell_box[1], box[1]),
            max(cell_box[2], box[2]),
            max(cell_box[3], box[3]),
        ]
        slot.update(
            grid_cell_bbox=cell_box,
            cell_bbox=envelope,
            grid_glyph_bbox=boxes[i],
            glyph_bbox=box,
            bbox=box,
            box_source=source,
            edit_bbox=edit_window(box, pitch, size),
        )
        if cid in cells:
            cells[cid]["glyph_bbox_px"] = box
            cells[cid]["edit_bbox_px"] = slot["edit_bbox"]
        counts[source] += 1
    ledger["submit_count"] = sum(counts.values())
    ledger["boxing"] = {
        "pitch": pitch.tolist(),
        "min_blue": min_blue if smart else None,
        "proposals": len(proposals),
        "sources": dict(counts),
    }
    return ledger["boxing"]


def window_weights(glyph, edit):
    """Full weight on the glyph, cosine falloff over the surrounding half character."""

    def axis(lo, hi, start, stop):
        centers = np.arange(start, stop, dtype=np.float32) + 0.5
        # A page edge clips the window, not the underlying taper.
        margin = max(1, lo - start, stop - hi)
        distance = np.maximum(lo - centers, centers - hi).clip(0, margin)
        return 0.5 + 0.5 * np.cos(np.pi * distance / margin)

    x0, y0, x1, y1 = glyph
    left, top, right, bottom = edit
    return axis(y0, y1, top, bottom)[:, None] * axis(x0, x1, left, right)[None, :]
