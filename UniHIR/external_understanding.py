"""Adapter bridging 3D-Lookup structured ledgers into UniHIR's AR conditioning interface."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

from PIL import Image


@dataclass
class ExternalRepairRecord:
    bbox_1000: list[int]
    observed_character: str | None
    recovered_character: str | None
    damage_type: str
    evidence_type: str
    source_ids: list[str]
    view_ids: list[str]
    repair_status: str  # "accepted" | "ambiguous_hold" | "skipped"

    def to_dict(self) -> dict:
        return asdict(self)


def to_bbox_1000(bbox: list[int | float], image_size: tuple[int, int]) -> list[int]:
    w, h = max(1, image_size[0]), max(1, image_size[1])
    x0, y0, x1, y1 = [float(v) for v in bbox]
    return [
        max(0, min(999, round(x0 * 1000.0 / w))),
        max(0, min(999, round(y0 * 1000.0 / h))),
        max(1, min(1000, round(x1 * 1000.0 / w))),
        max(1, min(1000, round(y1 * 1000.0 / h))),
    ]


def ledger_to_external_records(
    slots: Iterable[dict],
    image_size: tuple[int, int],
) -> list[ExternalRepairRecord]:
    records: list[ExternalRepairRecord] = []
    for s in slots:
        dmg = str(s.get("damage_type") or "intact")
        obs = s.get("observed_character")
        cands = s.get("candidate_characters") or []
        has_recovered = isinstance(s.get("recovered_character"), str) and len(s.get("recovered_character").strip()) == 1 and s.get("recovered_character").strip() != "□"
        has_observed = isinstance(obs, str) and len(obs.strip()) == 1 and obs.strip() != "□"
        disposition = s.get("disposition")
        if disposition is not None and disposition != "submit":
            # v5 deterministic gate: hold/blank/intact cells are never drawable
            # even if they carry an observed or recovered character.
            status = "ambiguous_hold" if disposition == "hold" else "skipped"
            target = None
        elif dmg == "intact" and has_observed and isinstance(s.get("recovered_character"), str) and obs.strip() == s["recovered_character"].strip():
            continue
        elif has_recovered:
            status = "accepted"
            target = s["recovered_character"].strip()
        elif dmg != "intact" and has_observed:
            # Legacy ledgers without disposition: kept for backward compatibility.
            status = "accepted"
            target = obs.strip()
        elif len(cands) > 1:
            status = "ambiguous_hold"
            target = None
        elif dmg == "intact":
            continue
        else:
            status = "skipped"
            target = None

        bbox_1000 = s["bbox_1000"] if "bbox_1000" in s else to_bbox_1000(s["bbox"], image_size)
        records.append(
            ExternalRepairRecord(
                bbox_1000=[int(v) for v in bbox_1000],
                observed_character=obs,
                recovered_character=target,
                damage_type=dmg,
                evidence_type=str(s.get("evidence_type") or "visual"),
                source_ids=list(s.get("source_ids") or []),
                view_ids=list(s.get("view_ids") or []),
                repair_status=status,
            )
        )
    return records


def build_text_merge(records: Iterable[ExternalRepairRecord]) -> str:
    """Compile accepted repair records into UniHIR `<|box_start|>x1,y1,x2,y2,char<|box_end|>`."""
    tags = []
    for r in records:
        if r.repair_status != "accepted" or not r.recovered_character:
            continue
        x1, y1, x2, y2 = r.bbox_1000
        tags.append(f"<|box_start|>{x1},{y1},{x2},{y2},{r.recovered_character}<|box_end|>")
    return "".join(tags)


def run_external_ar(
    inf,
    internal_img: Image.Image,
    slots: Iterable[dict],
    *,
    mode: str = "full",
    num_timesteps: int = 50,
    seed: int = 42,
    output_dir: str | None = None,
    roi_size: int = 512,
    context: int = 48,
    latent_inpaint: bool = False,
) -> dict:
    """Execute UniHIR Full AR or Local Phase B directly from an external 3D-Lookup ledger."""
    records = ledger_to_external_records(slots, internal_img.size)
    text_merge = build_text_merge(records)
    if not text_merge:
        return {
            "text_merge": "",
            "records": [r.to_dict() for r in records],
            "repaired_image": internal_img.copy(),
            "condition_image": internal_img.copy(),
            "accepted_count": 0,
        }

    if mode == "local_phase_b":
        from local_ar import run_cached_ar
        repaired, plan = run_cached_ar(
            inf,
            internal_img,
            text_merge,
            output_dir=output_dir,
            mode="local",
            num_timesteps=num_timesteps,
            seed=seed,
            # True: blue box + standard-glyph comparison image with the
            # trained prompt. The frozen BAGEL was trained on that condition;
            # an unmarked crop + coordinate instruction yields blank cells
            # (verified: local slot bright-pixel fraction 0.0 on steles S2/S3).
            mask_hint=True,
            roi_size=roi_size,
            context=context,
            latent_inpaint=latent_inpaint,
        )
        return {
            "text_merge": text_merge,
            "records": [r.to_dict() for r in records],
            "repaired_image": repaired,
            "plan": plan,
            "accepted_count": sum(1 for r in records if r.repair_status == "accepted"),
        }

    annotations = inf.anno_render.parse_stepref_annotations(text_merge, internal_img.size)
    condition_img = inf.anno_render.create_comparison_image(internal_img, annotations)
    repaired = inf.run_ar_conditioned_image(
        condition_img,
        num_timesteps=num_timesteps,
        seed=seed,
    )
    return {
        "text_merge": text_merge,
        "records": [r.to_dict() for r in records],
        "repaired_image": repaired,
        "condition_image": condition_img,
        "accepted_count": sum(1 for r in records if r.repair_status == "accepted"),
    }
