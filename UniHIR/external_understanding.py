"""Adapter bridging 3D-Lookup structured ledgers into UniHIR's AR conditioning interface."""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Iterable

from PIL import Image


@dataclass
class ExternalRepairRecord:
    # bbox_1000 is the glyph/editing box compiled into text_merge. cell_bbox_1000
    # keeps the physical reading-order cell; glyph_bbox_1000 is the render box.
    bbox_1000: list[int]
    observed_character: str | None
    recovered_character: str | None
    damage_type: str
    evidence_type: str
    source_ids: list[str]
    view_ids: list[str]
    repair_status: str  # "accepted" | "ambiguous_hold" | "skipped"
    cell_bbox_1000: list[int] = field(default_factory=list)
    glyph_bbox_1000: list[int] = field(default_factory=list)
    glyph_bbox_px: list[int] = field(default_factory=list)
    document_id: str | None = None
    alignment_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _valid_char(value) -> bool:
    return isinstance(value, str) and len(value.strip()) == 1 and value.strip() != "□"


def _valid_bbox_1000(bbox) -> bool:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    try:
        x1, y1, x2, y2 = (int(v) for v in bbox)
    except (TypeError, ValueError):
        return False
    return 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000


def _valid_bbox_px(bbox, image_size: tuple[int, int]) -> bool:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    try:
        x1, y1, x2, y2 = (int(v) for v in bbox)
    except (TypeError, ValueError):
        return False
    width, height = max(1, int(image_size[0])), max(1, int(image_size[1]))
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def to_bbox_1000(bbox: list[int | float], image_size: tuple[int, int]) -> list[int]:
    w, h = max(1, image_size[0]), max(1, image_size[1])
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"bbox must have four coordinates: {bbox!r}")
    x0, y0, x1, y1 = [float(v) for v in bbox]
    return [
        max(0, min(999, round(x0 * 1000.0 / w))),
        max(0, min(999, round(y0 * 1000.0 / h))),
        max(1, min(1000, round(x1 * 1000.0 / w))),
        max(1, min(1000, round(y1 * 1000.0 / h))),
    ]


def _record_provenance(slot: dict) -> tuple[list[str], list[str]]:
    source_ids: list[str] = []
    for key in ("source_ids",):
        for value in slot.get(key) or []:
            text = str(value)
            if text and text not in source_ids:
                source_ids.append(text)
    for key in ("document_id", "alignment_id"):
        value = slot.get(key)
        if value is not None and str(value) and str(value) not in source_ids:
            source_ids.append(str(value))
    view_ids: list[str] = []
    for value in slot.get("view_ids") or []:
        text = str(value)
        if text and text not in view_ids:
            view_ids.append(text)
    for obs in slot.get("observations") or []:
        for key in ("view_id", "view_group"):
            value = obs.get(key)
            if value is not None and str(value) and str(value) not in view_ids:
                view_ids.append(str(value))
    return source_ids, view_ids


def ledger_to_external_records(
    slots: Iterable[dict],
    image_size: tuple[int, int],
) -> list[ExternalRepairRecord]:
    """Convert slots to records; production path strictly requires disposition=submit."""
    records: list[ExternalRepairRecord] = []
    for s in slots:
        disposition = s.get("disposition")
        if disposition == "intact":
            continue
        dmg = str(s.get("damage_type") or "intact")
        obs = s.get("observed_character") if _valid_char(s.get("observed_character")) else None
        obs = obs.strip() if obs else None
        recovered = s.get("recovered_character") if _valid_char(s.get("recovered_character")) else None
        recovered = recovered.strip() if recovered else None
        # Reject mismatched cell/glyph identities rather than silently drawing
        # the wrong physical cell.
        cell_px = s.get("cell_bbox", s.get("bbox"))
        glyph_px = s.get("glyph_bbox", s.get("bbox"))
        pixel_ok = (
            (cell_px is None or _valid_bbox_px(cell_px, image_size))
            and (glyph_px is None or _valid_bbox_px(glyph_px, image_size))
        )
        if pixel_ok and cell_px is not None and glyph_px is not None:
            try:
                # cell bbox must contain (or equal) the glyph box; otherwise
                # reading-order identity and drawn glyph disagree.
                cx0, cy0, cx1, cy1 = (int(v) for v in cell_px)
                gx0, gy0, gx1, gy1 = (int(v) for v in glyph_px)
                pixel_ok = cx0 <= gx0 and cy0 <= gy0 and gx1 <= cx1 and gy1 <= cy1
            except (TypeError, ValueError):
                pixel_ok = False
        try:
            if "cell_bbox_1000" in s:
                cell_bbox = [int(v) for v in s["cell_bbox_1000"]]
            elif cell_px is not None:
                cell_bbox = to_bbox_1000(cell_px, image_size)
            else:
                cell_bbox = [int(v) for v in s["bbox_1000"]]
            if "glyph_bbox_1000" in s:
                glyph_bbox = [int(v) for v in s["glyph_bbox_1000"]]
            elif glyph_px is not None:
                glyph_bbox = to_bbox_1000(glyph_px, image_size)
            else:
                glyph_bbox = [int(v) for v in s["bbox_1000"]]
        except (KeyError, TypeError, ValueError):
            cell_bbox, glyph_bbox = [], []
        glyph_px_list: list[int] = []
        if glyph_px is not None and _valid_bbox_px(glyph_px, image_size):
            glyph_px_list = [int(v) for v in glyph_px]
        bbox_ok = pixel_ok and _valid_bbox_1000(cell_bbox) and _valid_bbox_1000(glyph_bbox)
        source_ids, view_ids = _record_provenance(s)
        document_id = s.get("document_id")
        alignment_id = s.get("alignment_id")
        evidence_type = str(s.get("evidence_type") or "visual")

        if disposition != "submit":
            if disposition == "hold":
                status = "ambiguous_hold"
            else:
                status = "skipped"
                if disposition is None:
                    evidence_type = "legacy_missing_disposition"
            target = None
        elif not bbox_ok:
            status = "skipped"
            target = None
            evidence_type = "invalid_bbox"
        elif recovered is None:
            status = "skipped"
            target = None
            evidence_type = "missing_recovered_character"
        else:
            status = "accepted"
            target = recovered

        records.append(
            ExternalRepairRecord(
                bbox_1000=glyph_bbox,
                observed_character=obs,
                recovered_character=target,
                damage_type=dmg,
                evidence_type=evidence_type,
                source_ids=source_ids,
                view_ids=view_ids,
                repair_status=status,
                cell_bbox_1000=cell_bbox,
                glyph_bbox_1000=glyph_bbox,
                glyph_bbox_px=glyph_px_list,
                document_id=str(document_id) if document_id is not None else None,
                alignment_id=str(alignment_id) if alignment_id is not None else None,
            )
        )
    return records


def build_text_merge(records: Iterable[ExternalRepairRecord]) -> str:
    """Compile accepted repair records into UniHIR `<|box_start|>x1,y1,x2,y2,char<|box_end|>`."""
    tags = []
    for r in records:
        if r.repair_status != "accepted" or not _valid_char(r.recovered_character):
            continue
        bbox = r.glyph_bbox_1000 or r.bbox_1000
        if not _valid_bbox_1000(bbox):
            continue
        x1, y1, x2, y2 = bbox
        tags.append(f"<|box_start|>{x1},{y1},{x2},{y2},{r.recovered_character.strip()}<|box_end|>")
    return "".join(tags)


def generate_dgl_draft_artifacts(
    inf,
    internal_img: Image.Image,
    *,
    num_timesteps: int = 50,
    seed: int = 42,
    blue_threshold: float = 18.0,
    min_area: int = 120,
) -> dict:
    """Run UniHIR Stage-1 DGL Flow only and extract blue-mask localization artifacts."""
    from dgl_draft import extract_dgl_blue_heatmap, extract_dgl_draft_boxes

    draft_img = inf.generate_dgl_draft(internal_img, num_timesteps=num_timesteps, seed=seed)
    blue_map, mask_l = extract_dgl_blue_heatmap(
        draft_img,
        source_internal_img=internal_img,
        target_size=internal_img.size,
        blue_threshold=blue_threshold,
    )
    boxes = extract_dgl_draft_boxes(mask_l, blue_map=blue_map, min_area=min_area)
    return {
        "draft_image": draft_img,
        "draft_mask": mask_l,
        "blue_map": blue_map,
        "boxes": boxes,
    }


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
    exact_glyph_boxes: bool = False,
    preserve_outside_mask: bool = False,
    mask_border: int = 2,
    mask_feather: int = 6,
) -> dict:
    """Execute UniHIR Full AR or Local Phase B directly from an external 3D-Lookup ledger."""
    records = ledger_to_external_records(slots, internal_img.size)
    text_merge = build_text_merge(records)
    accepted_records = [
        r for r in records
        if r.repair_status == "accepted" and _valid_char(r.recovered_character)
    ]
    if not text_merge:
        return {
            "text_merge": "",
            "records": [r.to_dict() for r in records],
            "repaired_image": internal_img.copy(),
            "condition_image": internal_img.copy(),
            "accepted_count": 0,
            "unsupported_chars": [],
        }

    unsupported = []
    if hasattr(inf.anno_render, "unsupported_chars"):
        unsupported = inf.anno_render.unsupported_chars(
            r.recovered_character.strip() for r in accepted_records
        )
        if unsupported:
            print(f"[external-ar] WARNING: characters missing from stele fonts: {unsupported}", flush=True)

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
            mask_border=mask_border,
            mask_feather=mask_feather,
            latent_inpaint=latent_inpaint,
        )
        return {
            "text_merge": text_merge,
            "records": [r.to_dict() for r in records],
            "repaired_image": repaired,
            "plan": plan,
            "accepted_count": len(accepted_records),
            "unsupported_chars": unsupported,
        }

    if exact_glyph_boxes and all(len(r.glyph_bbox_px) == 4 for r in accepted_records) and hasattr(
        inf.anno_render, "parse_pixel_annotations"
    ):
        annotations = inf.anno_render.parse_pixel_annotations(
            [
                (
                    r.glyph_bbox_px[0],
                    r.glyph_bbox_px[1],
                    r.glyph_bbox_px[2],
                    r.glyph_bbox_px[3],
                    r.recovered_character.strip(),
                )
                for r in accepted_records
            ],
            internal_img.size,
            pad=0,
            adjust_overlap=True,
        )
    else:
        annotations = inf.anno_render.parse_stepref_annotations(text_merge, internal_img.size)

    condition_img = inf.anno_render.create_comparison_image(internal_img, annotations)
    repaired = inf.run_ar_conditioned_image(
        condition_img,
        num_timesteps=num_timesteps,
        seed=seed,
    )
    if preserve_outside_mask:
        from dgl_draft import compose_with_edit_mask

        repaired = compose_with_edit_mask(
            internal_img,
            repaired,
            [a[:4] for a in annotations],
            border=mask_border,
            feather=mask_feather,
        )
    return {
        "text_merge": text_merge,
        "records": [r.to_dict() for r in records],
        "repaired_image": repaired,
        "condition_image": condition_img,
        "accepted_count": len(accepted_records),
        "unsupported_chars": unsupported,
    }
