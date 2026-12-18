import numpy as np
from PIL import Image, ImageChops, ImageDraw

from dgl_draft import (
    compose_with_edit_mask,
    extract_dgl_blue_heatmap,
    extract_dgl_draft_boxes,
    score_cells_with_dgl_draft,
)
from external_understanding import run_external_ar
from modeling.infer import AnnotationRenderer


def test_dgl_blue_mask_detrends_global_tint_and_extracts_boxes():
    # Slight global cool tint (B=235 vs R=G=230) must not trigger false detections.
    src = Image.new("RGB", (200, 100), (230, 230, 235))
    draft = src.copy()
    draw = ImageDraw.Draw(draft)
    draw.rectangle([20, 20, 55, 60], fill=(100, 150, 255))

    blue_map, mask = extract_dgl_blue_heatmap(draft, source_internal_img=src, target_size=(200, 100))
    boxes = extract_dgl_draft_boxes(mask, blue_map=blue_map, min_area=100)
    assert len(boxes) == 1
    assert boxes[0]["bbox_px"] == [18, 18, 58, 63]


def test_score_cells_and_compose_with_edit_mask():
    draft = Image.new("RGB", (120, 60), (245, 245, 245))
    ImageDraw.Draw(draft).rectangle([12, 10, 48, 46], fill=(95, 145, 255))
    cells = [
        {"cell_id": "A", "bbox_px": [0, 0, 60, 60]},
        {"cell_id": "B", "bbox_px": [60, 0, 120, 60]},
    ]
    summary = score_cells_with_dgl_draft(cells, draft, image_size=(120, 60))
    assert summary["damaged_cells"] == 1
    assert cells[0]["dgl_draft"]["damaged"] is True
    assert cells[1]["dgl_draft"]["damaged"] is False

    src = Image.new("RGB", (120, 60), (200, 200, 200))
    full_gen = Image.new("RGB", (120, 60), (50, 60, 70))
    comp = compose_with_edit_mask(src, full_gen, [[12, 10, 48, 46]], border=2, feather=4)
    diff = np.asarray(ImageChops.difference(src, comp))
    # Pixels well outside the box must remain bit-identical to source.
    assert int(diff[:, 65:, :].sum()) == 0
    assert int(diff[20:35, 20:35, :].sum()) > 0


def test_annotation_renderer_pixel_mode_and_external_ar_mask_preserve():
    renderer = AnnotationRenderer()
    assert renderer.has_glyph("說")
    assert renderer.unsupported_chars(["說", "佛"]) == []

    class _StubInf:
        def __init__(self):
            self.anno_render = renderer
            self.seen_condition = None

        def run_ar_conditioned_image(self, condition, **kwargs):
            self.seen_condition = condition
            return Image.new("RGB", condition.size, (10, 10, 10))

    inf = _StubInf()
    internal = Image.new("RGB", (120, 80), (240, 240, 240))
    slots = [
        {
            "bbox": [10, 10, 50, 50],
            "glyph_bbox": [14, 14, 46, 46],
            "damage_type": "partial",
            "observed_character": "说",
            "recovered_character": "說",
            "disposition": "submit",
        }
    ]
    res = run_external_ar(
        inf,
        internal,
        slots,
        mode="full",
        exact_glyph_boxes=True,
        preserve_outside_mask=True,
        mask_border=2,
        mask_feather=4,
    )
    assert res["accepted_count"] == 1
    assert res["unsupported_chars"] == []
    diff = np.asarray(ImageChops.difference(internal, res["repaired_image"]))
    # Outside mask (e.g. x >= 60) must be bit-identical despite Full AR returning (10,10,10) everywhere.
    assert int(diff[:, 60:, :].sum()) == 0
    assert int(diff[20:40, 20:40, :].sum()) > 0
