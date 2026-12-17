"""Unified damage-analysis schema and evaluation metrics for UniHIR and 3D-Lookup."""

from dataclasses import asdict, dataclass
import json
import re
from typing import Iterable


BOX_PATTERN = re.compile(r"<\|box_start\|>(\d+),(\d+),(\d+),(\d+),([^<]*)<\|box_end\|>")
JSON_ARRAY_PATTERN = re.compile(r"\[.*\]", re.DOTALL)
JSON_OBJ_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class RegionAnalysisRecord:
    bbox: list[int]
    character: str = ""
    damage_type: str = ""
    remaining_strokes: str = ""
    missing_strokes: str = ""
    repair_instruction: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "RegionAnalysisRecord":
        bbox = payload.get("bbox", [0, 0, 0, 0])
        if len(bbox) != 4:
            raise ValueError(f"bbox must have 4 ints, got {bbox!r}")
        return cls(
            bbox=[int(v) for v in bbox],
            character=str(payload.get("character") or "").strip(),
            damage_type=str(payload.get("damage_type") or "").strip(),
            remaining_strokes=str(payload.get("remaining_strokes") or "").strip(),
            missing_strokes=str(payload.get("missing_strokes") or "").strip(),
            repair_instruction=str(payload.get("repair_instruction") or "").strip(),
        )


def parse_text_merge_to_records(
    text_merge: str, image_size: tuple[int, int] | None = None
) -> list[RegionAnalysisRecord]:
    """Convert UniHIR DGL/HSR text_merge boxes into unified RegionAnalysisRecord items."""
    final_start = text_merge.rfind("这张古籍图像")
    if final_start >= 0:
        text_merge = text_merge[final_start:]
    records = []
    for x1, y1, x2, y2, ch in BOX_PATTERN.findall(text_merge):
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
        if image_size is not None:
            w, h = image_size
            ix1 = max(0, min(w, int(ix1 * w / 1000)))
            iy1 = max(0, min(h, int(iy1 * h / 1000)))
            ix2 = max(0, min(w, int(ix2 * w / 1000)))
            iy2 = max(0, min(h, int(iy2 * h / 1000)))
        if ix2 > ix1 and iy2 > iy1:
            records.append(
                RegionAnalysisRecord(
                    bbox=[ix1, iy1, ix2, iy2],
                    character=ch.strip(),
                    damage_type="字符破损",
                )
            )
    return records


def parse_caption_json_to_records(raw_text: str) -> list[RegionAnalysisRecord]:
    """Parse caption_only JSON output (list or single object) into RegionAnalysisRecord list."""
    text = raw_text.strip()
    arr_match = JSON_ARRAY_PATTERN.search(text)
    if arr_match:
        try:
            data = json.loads(arr_match.group(0))
            if isinstance(data, list):
                return [RegionAnalysisRecord.from_dict(item) for item in data if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass
    obj_match = JSON_OBJ_PATTERN.search(text)
    if obj_match:
        try:
            data = json.loads(obj_match.group(0))
            if isinstance(data, dict):
                return [RegionAnalysisRecord.from_dict(data)]
        except json.JSONDecodeError:
            pass
    return []


def box_iou(a: Iterable[int], b: Iterable[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_predictions(
    preds: list[RegionAnalysisRecord],
    gts: list[RegionAnalysisRecord],
    iou_threshold: float = 0.5,
) -> dict:
    """Evaluate localization F1, character accuracy, damage-type accuracy, and caption fact match."""
    matched_gt = set()
    tp = 0
    char_total = 0
    char_correct = 0
    dmg_total = 0
    dmg_correct = 0
    fact_total = 0
    fact_correct = 0

    for pred in preds:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(gts):
            if idx in matched_gt:
                continue
            iou = box_iou(pred.bbox, gt.bbox)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx < 0:
            continue
        matched_gt.add(best_idx)
        tp += 1
        gt = gts[best_idx]
        if gt.character:
            char_total += 1
            if pred.character == gt.character:
                char_correct += 1
        if gt.damage_type:
            dmg_total += 1
            if pred.damage_type == gt.damage_type:
                dmg_correct += 1
        if gt.missing_strokes or gt.remaining_strokes:
            fact_total += 1
            rem_ok = (not gt.remaining_strokes) or (gt.remaining_strokes in pred.remaining_strokes)
            mis_ok = (not gt.missing_strokes) or (gt.missing_strokes in pred.missing_strokes)
            if rem_ok and mis_ok:
                fact_correct += 1

    prec = tp / len(preds) if preds else (1.0 if not gts else 0.0)
    rec = tp / len(gts) if gts else (1.0 if not preds else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "pred_count": len(preds),
        "gt_count": len(gts),
        "matched_tp": tp,
        "loc_precision": round(prec, 4),
        "loc_recall": round(rec, 4),
        "loc_f1": round(f1, 4),
        "char_accuracy": round(char_correct / char_total, 4) if char_total else None,
        "damage_type_accuracy": round(dmg_correct / dmg_total, 4) if dmg_total else None,
        "caption_fact_accuracy": round(fact_correct / fact_total, 4) if fact_total else None,
    }
