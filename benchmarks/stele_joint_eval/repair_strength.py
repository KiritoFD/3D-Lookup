"""Estimate per-glyph stroke loss on the final boxes, independent of OCR confidence."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError

from PIL import Image, ImageDraw, ImageFont


def strength_condition(pct, *, blue_target=False):
    """Keep the raw VLM estimate and map it into the run4 simulation bands."""
    if type(pct) is not int or not 0 <= pct <= 100:
        raise ValueError("loss_pct must be an integer between 0 and 100")
    # The training template for "none" explicitly forbids edits. A submitted
    # blue target with a zero estimate still needs the lightest repair prompt.
    if pct == 0 and not blue_target:
        tier, value = "none", 0
    elif pct <= 16:
        tier, value = "light", min(15, max(4, pct))
    elif pct <= 36:
        tier, value = "medium", min(32, max(18, pct))
    else:
        tier, value = "severe", min(58, max(40, pct))
    return {"source": "vlm", "loss_pct": pct, "damage_bin": tier, "effective_stroke_loss_ratio": value / 100}


def bind_joint_strength(slots, *, model):
    """Use the most specific valid reading of this cell, without another VLM call."""
    priority = {"column_read": 1, "local_crop": 2, "verify_recheck": 3}
    missing, bins = [], Counter()
    for slot in slots:
        if slot["disposition"] != "submit":
            continue
        observations = [
            o
            for o in slot.get("observations", [])
            if o.get("source") in priority and type(o.get("loss_pct")) is int and 0 <= o["loss_pct"] <= 100
        ]
        if not observations:
            missing.append(slot["cell_id"])
            continue
        best = max(reversed(observations), key=lambda o: priority[o["source"]])
        condition = strength_condition(
            best["loss_pct"], blue_target=slot.get("box_source") in ("blue", "split")
        )
        condition.update(
            source="joint", view_id=best.get("view_id"), observed_character=best.get("observed_character")
        )
        slot["repair_strength"] = condition
        bins[condition["damage_bin"]] += 1
    return {
        "model": model,
        "mode": "joint",
        "scored": sum(bins.values()),
        "bins": dict(bins),
        "fallback_ids": missing,
    }


def _sheet(image, slots):
    side = 192
    sheet = Image.new("RGB", (3 * side, ((len(slots) + 2) // 3) * (side + 32)), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    targets = []
    for i, slot in enumerate(slots):
        x0, y0, x1, y1 = slot["glyph_bbox"]
        glyph = image.crop((x0, y0, x1, y1))
        scale = side / max(glyph.size)
        glyph = glyph.resize(tuple(round(d * scale) for d in glyph.size), Image.Resampling.BICUBIC)
        x, y = (i % 3) * side, (i // 3) * (side + 32)
        draw.text((x + side // 2 - 8, y + 1), str(i + 1), fill="red", font=font)
        sheet.paste(glyph, (x + (side - glyph.width) // 2, y + 32 + (side - glyph.height) // 2))
        targets.append(f"{i + 1}={slot['recovered_character']}")
    prompt = (
        "逐格判断碑刻拓片字的损伤。红色编号对应应有字形："
        + "，".join(targets)
        + "。估计每字因白斑、剥落、裂缝、风化导致缺失或不可辨的笔画占完整字笔画的百分比。"
        "正常白色笔画不算损坏。不要用白色面积或识字置信度代替。完整为0，轻微约10，中度约30，"
        "重度约60，完全抹去为100。每格一次，保留编号，loss_pct为0至100的整数，无法判断填null。"
        '只输出JSON，格式为{"rows":[{"id":1,"loss_pct":30}]}。'
    )
    return prompt, sheet


def annotate_strength(image, slots, read, *, model, workers=2):
    """Invalid or absent rows stay unscored so the renderer can use its image fallback."""
    targets = [s for s in slots if s.get("disposition") == "submit"]
    batches = [targets[i : i + 9] for i in range(0, len(targets), 9)]

    def score(batch):
        prompt, sheet = _sheet(image, batch)
        try:
            result = read(prompt, sheet)
        except (URLError, TimeoutError, ConnectionError, ValueError, KeyError, IndexError) as exc:
            return [f"{batch[0]['cell_id']}: {type(exc).__name__}"]
        rows = result.get("rows") if isinstance(result, dict) else None
        if not isinstance(rows, list):
            return [f"{batch[0]['cell_id']}: missing rows"]
        valid = [r for r in rows if isinstance(r, dict) and type(r.get("id")) is int]
        counts = Counter(r["id"] for r in valid)
        for row in valid:
            idx = row["id"]
            if 1 <= idx <= len(batch) and counts[idx] == 1:
                try:
                    slot = batch[idx - 1]
                    slot["repair_strength"] = strength_condition(
                        row.get("loss_pct"), blue_target=slot.get("box_source") in ("blue", "split")
                    )
                except ValueError:
                    continue
        return []

    for slot in targets:
        slot.pop("repair_strength", None)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        errors = [msg for messages in pool.map(score, batches) for msg in messages]
    missing = [s["cell_id"] for s in targets if "repair_strength" not in s]
    bins = Counter(s["repair_strength"]["damage_bin"] for s in targets if "repair_strength" in s)
    return {
        "model": model,
        "mode": "separate",
        "scored": sum(bins.values()),
        "bins": dict(bins),
        "fallback_ids": missing,
        "errors": errors,
    }
