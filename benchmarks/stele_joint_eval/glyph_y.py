"""Bounded per-character vertical alignment after DGL matching."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmarks.stele_joint_eval.repair_boxes import apply_image_policy


def propose_y(ink, box, pitch):
    """Prefer a glyph with clear top and bottom gutters, keeping its column fixed."""
    x, y, u, v = box
    height = v - y
    limit = round(0.22 * min(pitch, height))
    if not limit or ink[y:v, x:u].mean() < 0.15:
        return 0
    inset = (u - x) // 12
    low, high = max(0, y - limit), min(ink.shape[0] - height, y + limit)
    rows = ink[low : high + height, x + inset : u - inset].mean(axis=1)
    band = max(1, int(height * 0.10))

    def score(top):
        profile = rows[top - low : top - low + height]
        boundary = (profile[:band].mean() + profile[-band:].mean()) / 2
        return profile.mean() - 0.65 * boundary - 0.13 * abs(top - y) / height

    best = max(range(low, high + 1), key=score)
    gain = score(best) - score(y)
    if abs(best - y) < max(2, round(pitch * 0.05)) or gain < 0.025:
        return 0
    return best - y


def _within_row(slot, box, pitch):
    """A shifted proposal must not drift farther towards the next reading row."""
    original = slot.get("before_y_bbox", slot["glyph_bbox"])
    anchor = slot.get("grid_glyph_bbox") or slot["cell_bbox"]
    center = (anchor[1] + anchor[3]) / 2
    before = abs((original[1] + original[3]) / 2 - center)
    after = abs((box[1] + box[3]) / 2 - center)
    return after <= before or (after <= 0.20 * pitch and abs(box[1] - original[1]) <= 0.15 * pitch)


def _crowds_neighbor(box, other, pitch):
    x, y, u, v = box
    lft, top, right, bottom = other
    if min(u, right) - max(x, lft) < 0.5 * min(u - x, right - lft):
        return False
    return min(v, bottom) - max(y, top) > 0.12 * pitch


def _pair(image, a, b):
    """Use the same crop for both candidates, and draw outside the glyph."""
    x, y, u, v = a
    h = v - y
    top = max(0, min(y, b[1]) - h // 2)
    bottom = min(image.height, max(v, b[3]) + h // 2)
    left, right = max(0, x - h // 5), min(image.width, u + h // 5)
    scale = 220 / (right - left)
    patch = (
        image.crop((left, top, right, bottom))
        .resize((220, round((bottom - top) * scale)), Image.Resampling.BICUBIC)
        .convert("RGB")
    )
    sheet = Image.new("RGB", (452, patch.height + 36), (24, 24, 24))
    pen = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    for offset, label, box in ((0, "L", a), (232, "R", b)):
        sheet.paste(patch, (offset, 36))
        pen.text((offset + 102, 3), label, font=font, fill="white")
        bounds = [
            offset + (x - left) * scale - 2,
            36 + (box[1] - top) * scale - 2,
            offset + (u - left) * scale + 1,
            36 + (box[3] - top) * scale + 1,
        ]
        pen.rectangle(bounds, outline=(255, 197, 17), width=2)
    return sheet


PROMPT = (
    "左右两图 L 和 R 是同一拓片字格的两个上下框位。哪一个黄框上下居中，完整包住中央字的顶部与底部笔画、不蹭邻字？"
    '只输出JSON：{"choice":"L|R"}'
)


def refine_glyph_y(ledger, image, ink, read, *, workers=2):
    """Only a consistent preference in both presentation orders can change a box."""
    pitch = ledger["boxing"]["pitch"][1]
    slots = [s for s in ledger["slots"] if s["disposition"] == "submit"]
    cells = {c["cell_id"]: c for c in ledger["cells"]}
    originals = [s.get("before_y_bbox", s["glyph_bbox"]) for s in slots]

    def judge(slot):
        original = slot.get("before_y_bbox", slot["glyph_bbox"])
        x, y, u, v = original
        dy = propose_y(ink, original, pitch)
        audit = {"dy_proposed": dy, "dy": 0, "decision": "no_proposal"}
        if not dy:
            return original, audit
        proposed = [x, y + dy, u, v + dy]
        if not _within_row(slot, proposed, pitch):
            audit["decision"] = "row_guard"
            return original, audit
        try:
            votes = []
            for a, b in ((original, proposed), (proposed, original)):
                result = read(PROMPT, _pair(image, a, b))
                votes.append(
                    str(result.get("choice", "")).upper().strip() if isinstance(result, dict) else ""
                )
        except (URLError, TimeoutError, ConnectionError, ValueError, KeyError, IndexError) as exc:
            audit.update(decision="error", error=type(exc).__name__)
            return original, audit
        audit["votes"] = votes
        if votes == ["R", "L"]:
            audit.update(dy=dy, decision="move")
            return proposed, audit
        audit["decision"] = "keep" if votes == ["L", "R"] else "uncertain"
        return original, audit

    with ThreadPoolExecutor(max_workers=workers) as pool:
        decisions = list(pool.map(judge, slots))
    # Reject conflicts against both frozen and proposed neighbors. Applying the
    # moves sequentially would let an earlier row claim a later row's strokes.
    for i, (box, audit) in enumerate(decisions):
        if audit["dy"] and any(
            _crowds_neighbor(box, neighbor, pitch)
            for j, (trial, _) in enumerate(decisions)
            if i != j
            for neighbor in (originals[j], trial)
        ):
            audit.update(dy=0, decision="neighbor_guard")
    counts = Counter()
    for slot, (box, audit) in zip(slots, decisions, strict=True):
        slot.setdefault("before_y_bbox", slot["glyph_bbox"])
        if not audit["dy"]:
            box = slot["before_y_bbox"]
        slot["y_audit"] = audit
        counts[audit["decision"]] += 1
        slot["bbox"] = slot["glyph_bbox"] = box
        base = slot.get("grid_cell_bbox") or slot["cell_bbox"]
        slot["cell_bbox"] = [
            min(base[0], box[0]),
            min(base[1], box[1]),
            max(base[2], box[2]),
            max(base[3], box[3]),
        ]
        if slot["cell_id"] in cells:
            cells[slot["cell_id"]]["glyph_bbox_px"] = box
    apply_image_policy(ledger, np.asarray(image.convert("L")))
    ledger["boxing"]["glyph_y"] = dict(counts)
    return dict(counts)
