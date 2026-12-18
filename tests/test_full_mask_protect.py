import numpy as np
from PIL import Image, ImageDraw

from benchmarks.stele_joint_eval.full_mask_protect import (
    apply_mask_protection,
    compute_image_metrics,
)


def test_mask_protection_strategies_m0_to_m4():
    src = Image.new("RGB", (120, 120), (30, 30, 30))
    dr = ImageDraw.Draw(src)
    # Intact bright stroke outside char box.
    dr.line([(85, 20), (85, 100)], fill=(230, 230, 230), width=3)
    # Broad pale spalled patch inside rubbing away from char box.
    dr.rectangle([65, 65, 105, 105], fill=(175, 175, 175))
    # Re-draw crisp intact stroke passing inside/next to spall.
    dr.line([(75, 15), (75, 55)], fill=(245, 245, 245), width=3)

    gen = Image.new("RGB", (120, 120), (10, 180, 90))
    boxes = [[10, 10, 40, 40]]

    m0, em0 = apply_mask_protection(src, gen, boxes, "M0")
    assert em0 is None
    assert np.asarray(m0)[100, 10].tolist() == [10, 180, 90]

    m1, em1 = apply_mask_protection(src, gen, boxes, "M1")
    met1 = compute_image_metrics(m1, src, edit_mask_l=em1, char_boxes_px=boxes)
    assert met1["changed_outside_edit_mask"] == 0
    assert np.asarray(m1)[50, 50].tolist() == [30, 30, 30]

    m2, em2 = apply_mask_protection(src, gen, boxes, "M2", border=2, feather=4)
    met2 = compute_image_metrics(m2, src, edit_mask_l=em2, char_boxes_px=boxes)
    assert met2["changed_outside_edit_mask"] == 0

    m3, em3 = apply_mask_protection(src, gen, boxes, "M3", border=2, feather=4)
    m4, em4 = apply_mask_protection(src, gen, boxes, "M4", border=2, feather=4)
    met3 = compute_image_metrics(m3, src, edit_mask_l=em3, char_boxes_px=boxes)
    met4 = compute_image_metrics(m4, src, edit_mask_l=em4, char_boxes_px=boxes)
    assert met3["changed_outside_edit_mask"] == 0
    assert met4["changed_outside_edit_mask"] == 0
    # M4 protects intact strokes so its stroke MAE <= M3 stroke MAE.
    assert met4["intact_stroke_mae_vs_before"] <= met3["intact_stroke_mae_vs_before"]
