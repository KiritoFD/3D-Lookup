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


def image_damage(gray, box):
    """Run4's image proxy, measured only inside the final glyph in external polarity."""
    x0, y0, x1, y1 = box
    h, w = gray.shape
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"invalid damage assessment box {box}")
    white = float((gray[y0:y1, x0:x1] >= 170).mean())
    tier = "severe" if white >= 0.38 else "medium" if white >= 0.16 else "light"
    return tier, white


def severe_window(box, size):
    """Grow each side by 10% of the glyph's own extent before page clipping."""
    x0, y0, x1, y1 = box
    dx, dy = round((x1 - x0) / 10), round((y1 - y0) / 10)
    return [max(0, x0 - dx), max(0, y0 - dy), min(size[0], x1 + dx), min(size[1], y1 + dy)]


def apply_image_policy(ledger, gray):
    """Recompute from the source even when replaying a ledger with cached VLM scores."""
    h, w = gray.shape
    cells = {c["cell_id"]: c for c in ledger.get("cells", [])}
    pitch = ledger.get("boxing", {}).get("pitch")
    if pitch is None and cells:
        boxes = np.asarray([c["bbox_px"] for c in cells.values()])
        pitch = np.median(boxes[:, 2:] - boxes[:, :2], axis=0).tolist()
    ledger.pop("strength_summary", None)
    ledger["strength_mode"] = "image"
    for slot in ledger["slots"]:
        slot.pop("repair_strength", None)
        if slot.get("disposition") != "submit":
            continue
        box = slot.get("glyph_bbox") or slot["bbox"]
        local_pitch = pitch or (box[2] - box[0], box[3] - box[1])
        tier, white = image_damage(gray, box)
        slot["damage_bin"] = tier
        slot["white_fraction"] = white
        slot["edit_bbox"] = (
            severe_window(box, (w, h)) if tier == "severe" else edit_window(box, local_pitch, (w, h))
        )
        # For severe loss there may be no strokes to anchor the scale. Use the
        # page's row pitch instead of magnifying the whole DGL component.
        if tier == "severe":
            left, top, right, bottom = slot["edit_bbox"]
            cx, cy = round((box[0] + box[2]) / 2), round((box[1] + box[3]) / 2)
            min_side = 2 * max(cx - left, right - cx, cy - top, bottom - cy)
            side = max(round(1.35 * local_pitch[1]), min_side)
            slot["crop_side"] = side + side % 2
        else:
            slot["crop_side"] = None
        if slot["cell_id"] in cells:
            cell = cells[slot["cell_id"]]
            cell["edit_bbox_px"] = slot["edit_bbox"]
            cell["damage_bin"] = tier


def plan_repair_boxes(
    ledger, mask: Image.Image | None, size, *, smart=False, min_blue=SMART_MIN_BLUE, gray=None
):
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
        # A fresh DGL pass invalidates the comparison against the previous mask.
        slot.pop("before_y_bbox", None)
        slot.pop("y_audit", None)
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
    if gray is not None:
        apply_image_policy(ledger, gray)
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
