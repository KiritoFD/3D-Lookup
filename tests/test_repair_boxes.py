"""CPU regression tests for DGL geometry, joint OCR and the rendering contract."""

import numpy as np
import pytest
from PIL import Image

from benchmarks.stele_joint_eval import run_real_vlm_agent5 as reader
from benchmarks.stele_joint_eval.agent_v5_core import (
    finalize_ledger,
    update_visual_consensus,
)
from benchmarks.stele_joint_eval.repair_boxes import (
    apply_image_policy,
    edit_window,
    plan_repair_boxes,
    window_weights,
)
from benchmarks.stele_joint_eval.repair_strength import (
    annotate_strength,
    bind_joint_strength,
    strength_condition,
)
from demo.restore_demo import server
from UniHIR.external_understanding import ledger_to_external_records


def grid(n=2):
    return [
        {
            "cell_id": f"C01_R{i + 1:02}",
            "column": 1,
            "row": i + 1,
            "bbox_px": [20, 20 + 40 * i, 60, 60 + 40 * i],
            "observations": [],
            "alignment": {"character": "石"},
            "dgl_draft": {"damaged": True},
        }
        for i in range(n)
    ]


def read_ledger(n=2):
    cells = grid(n)
    for c in cells:
        reader._add_observation(
            c, c["cell_id"], "column_read", {"char": "石", "status": "intact", "conf": 0.99, "loss_pct": 25}
        )
    update_visual_consensus(cells)
    return finalize_ledger(cells, gate_mode="dgl_assisted", image_size=(120, 160))


def test_replay_smart_keeps_identity_and_ignores_blue_spill():
    ledger = read_ledger()
    mask = np.zeros((160, 120), np.uint8)
    mask[28:68, 29:69] = 255
    blue = Image.fromarray(mask)
    plan_repair_boxes(ledger, blue, blue.size, smart=True, min_blue=0.85)
    assert ledger["submit_count"] == 0
    plan_repair_boxes(ledger, blue, blue.size, smart=True)
    assert ledger["submit_count"] == 1
    first, second = ledger["slots"]
    assert first["glyph_bbox"] == [29, 28, 69, 68]
    assert first["grid_cell_bbox"] == ledger["cells"][0]["bbox_px"] == [20, 20, 60, 60]
    assert first["edit_bbox"] == [9, 8, 89, 88]
    assert second["disposition"] == "hold"
    records = ledger_to_external_records(ledger["slots"], blue.size)
    assert [r.glyph_bbox_px for r in records if r.repair_status == "accepted"] == [first["glyph_bbox"]]
    plan_repair_boxes(ledger, blue, blue.size, smart=True, min_blue=0.85)
    assert ledger["submit_count"] == 0 and "edit_bbox" not in first


def test_split_merged_and_never_promote_unaligned():
    ledger = read_ledger(3)
    ledger["slots"][2].update(disposition="hold", evidence_type="no_alignment")
    mask = np.zeros((160, 120), np.uint8)
    mask[24:144, 26:66] = 255
    plan_repair_boxes(ledger, Image.fromarray(mask), (120, 160), smart=True)
    assert ledger["boxing"]["sources"] == {"split": 2}
    assert [s["glyph_bbox"] for s in ledger["slots"][:2]] == [[26, 24, 66, 64], [26, 64, 66, 104]]
    assert ledger["slots"][2]["disposition"] == "hold"


def test_one_blue_component_cannot_be_claimed_twice():
    ledger = read_ledger()
    mask = np.zeros((160, 120), np.uint8)
    mask[39:79, 20:60] = 255
    plan_repair_boxes(ledger, Image.fromarray(mask), (120, 160), smart=True)
    assert ledger["submit_count"] == 1
    assert ledger["slots"][0]["box_source"] == "blue"
    assert ledger["slots"][1]["disposition"] == "hold"


def test_no_dgl_and_clipped_window():
    ledger = read_ledger(1)
    plan_repair_boxes(ledger, None, (120, 160), smart=True)
    assert ledger["slots"][0]["box_source"] == "grid"
    box = [0, 0, 40, 40]
    edit = edit_window(box, (40, 40), (120, 160))
    assert edit == [0, 0, 60, 60]
    alpha = window_weights(box, edit)
    assert np.all(alpha[:40, :40] == 1)
    assert np.all(np.diff(alpha[0, 39:]) < 0) and alpha[0, -1] < 0.002


def test_joint_rows_and_strength_use_same_observation(monkeypatch):
    calls = []

    def read(endpoint, model, prompt, image, **kwargs):
        calls.append(prompt)
        return {
            "rows": [
                {"row": 2, "char": None, "status": "erased", "conf": 0, "loss_pct": 100},
                {"row": 1, "char": "石", "status": "partial", "conf": 1, "loss_pct": 35},
            ]
        }

    monkeypatch.setattr(reader, "chat_json", read)
    cells = grid()
    rows = reader._read_column_half("", "", Image.new("RGB", (120, 160)), cells, 1, 2, joint=True)
    for row in rows:
        reader._add_observation(cells[row["row"] - 1], str(row["row"]), "column_read", row)
    update_visual_consensus(cells)
    slots = finalize_ledger(cells, gate_mode="dgl_assisted", image_size=(120, 160))["slots"]
    summary = bind_joint_strength(slots, model="test")
    assert len(calls) == 1 and "loss_pct" in calls[0] and "char" in calls[0]
    assert summary["bins"] == {"medium": 1, "severe": 1}
    assert slots[0]["repair_strength"]["loss_pct"] == 35
    assert slots[1]["repair_strength"]["effective_stroke_loss_ratio"] == 0.58
    assert slots[1]["recovered_character"] == "石"
    reader._add_observation(slots[0], "recheck", "verify_recheck", {"char": "石", "loss_pct": 12})
    bind_joint_strength(slots, model="test")
    assert slots[0]["repair_strength"]["view_id"] == "recheck"


def test_duplicate_reading_rows_rejected(monkeypatch):
    duplicate = {"rows": [{"row": 1, "char": "石", "conf": 1, "status": "partial", "loss_pct": 10}] * 2}
    monkeypatch.setattr(reader, "chat_json", lambda *args, **kwargs: duplicate)
    image = Image.new("RGB", (120, 160))
    with pytest.raises(ValueError, match="row IDs"):
        reader._read_column_half("", "", image, grid(), 1, 2, joint=True)
    monkeypatch.setattr(server, "_safe_chat_json", lambda *args, **kwargs: duplicate)
    with pytest.raises(ValueError, match="row IDs"):
        server._read_plain_column("", "", "", image, grid())


def test_zero_guard_and_invalid_estimates():
    assert strength_condition(0)["damage_bin"] == "none"
    assert strength_condition(0, blue_target=True)["effective_stroke_loss_ratio"] == 0.04
    for bad in (None, True, -1, 101, "40", 0.5):
        with pytest.raises(ValueError):
            strength_condition(bad)
    slots = read_ledger()["slots"]
    for s in slots:
        s["observations"][0].pop("loss_pct")
    assert bind_joint_strength(slots, model="test")["scored"] == 0
    scores = annotate_strength(
        Image.new("RGB", (120, 160)),
        slots,
        lambda *_: {"rows": [{"id": 1, "loss_pct": 30}] * 2},
        model="test",
    )
    assert scores["fallback_ids"] == ["C01_R01", "C01_R02"]


def test_m4_feather_preserves_held_chalk_and_paper():
    ledger = read_ledger()
    plan_repair_boxes(ledger, None, (120, 160))
    src = Image.new("RGB", (120, 160), "black")
    raw = Image.new("RGB", src.size, "white")
    paper = np.zeros((160, 120), bool)
    paper[:, :8] = True
    ledger["cells"][1]["chalk_fraction"] = 0.9
    _, mask = server._apply_m4_stele(
        src, raw, Image.new("L", src.size), ledger["cells"], ledger["slots"][:1], paper
    )
    alpha = np.asarray(mask)
    assert alpha[40, 40] == 255 and 0 < alpha[40, 12] < 255
    assert alpha[65, 40] == alpha[40, 5] == alpha[40, 81] == 0


def test_two_character_composite_is_order_independent():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import (
        composite_outputs,
        crop_with_pad,
    )

    base = np.full((130, 180), 30, dtype=np.uint8)
    slots, crops = [], []
    for box in ([40, 40, 80, 80], [80, 40, 120, 80]):
        slots.append({"target_bbox": box, "edit_bbox": edit_window(box, (40, 40), (180, 130))})
        _, info, _ = crop_with_pad(base, box, 3.2, 128)
        crops.append(info)
    restored = [Image.new("L", (128, 128), value) for value in (220, 110)]
    _, out = composite_outputs(base, slots, crops, restored)
    _, reverse = composite_outputs(base, slots[::-1], crops[::-1], restored[::-1])
    np.testing.assert_array_equal(out, reverse)
    assert out[60, 60] == 220 and out[60, 100] == 110
    assert 30 < out[60, 30] < 220
    assert np.all(out[:, :20] == 30) and np.all(out[:, 140:] == 30)


def test_demo_ocr_ignores_vlm_damage(monkeypatch):
    calls = []
    row = {"row": 1, "char": "石", "status": "erased", "conf": 0.9, "loss_pct": 100}

    def read(endpoint, model, prompt, image, **kwargs):
        calls.append(prompt)
        return {"rows": [row]} if "rows" in prompt else row

    image = Image.new("RGB", (120, 160))
    cells = grid(1)
    monkeypatch.setattr(server, "_safe_chat_json", read)
    rows, text = server._read_plain_column("", "", "", image, cells)
    assert text == "石"
    server._record_ocr(cells[0], "a", "column_read", rows[0])
    for verify in (True, False):
        item = server._read_local_ocr({"endpoint": "", "api_key": "", "model": ""}, image, cells[0], verify)
        server._record_ocr(cells[0], "b", "local_crop", item)
    assert len(calls) == 3 and all("loss_pct" not in p and "status" not in p and "char" in p for p in calls)
    for obs in cells[0]["observations"]:
        assert obs["observed_character"] == "石"
        assert obs["status"] == "intact" and "loss_pct" not in obs


def test_image_only_severe_edit_uses_120_percent():
    ledger = read_ledger(3)
    gray = np.zeros((160, 120), np.uint8)
    for s, n_white in zip(ledger["slots"], (608, 607, 100), strict=True):
        s["repair_strength"] = {"source": "joint", "loss_pct": 0}
        x, y, u, v = s["glyph_bbox"]
        gray[y:v, x:u].flat[:n_white] = 170
    apply_image_policy(ledger, gray)
    heavy, medium, light = ledger["slots"]
    assert [s["damage_bin"] for s in ledger["slots"]] == ["severe", "medium", "light"]
    assert all("repair_strength" not in s for s in ledger["slots"])
    assert heavy["glyph_bbox"] == [20, 20, 60, 60]
    assert heavy["edit_bbox"] == [16, 16, 64, 64]
    assert ledger["cells"][0]["edit_bbox_px"] == heavy["edit_bbox"]
    assert medium["edit_bbox"] == [0, 40, 80, 120]
    assert light["edit_bbox"] == [0, 80, 80, 160]


def test_severe_composite_fits_odd_glyph_and_stays_inside_expanded_window():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import (
        composite_outputs,
        crop_with_pad,
    )

    gray = np.full((160, 140), 180, np.uint8)
    box = [41, 39, 98, 102]
    slot = {"cell_id": "A", "disposition": "submit", "glyph_bbox": box, "target_bbox": box}
    apply_image_policy({"slots": [slot], "boxing": {"pitch": [57, 53]}}, gray)
    assert slot["edit_bbox"] == [35, 33, 104, 108]
    _, info, _ = crop_with_pad(gray, box, 3.2, 512, crop_side=slot["crop_side"])
    assert info[-1] == 76
    for output in composite_outputs(gray, [slot], [info], [Image.new("L", (512, 512), 255)]):
        assert output[64, 64] == 255
        assert 180 < output[64, 40] < 255
        output[33:108, 35:104] = 180
        np.testing.assert_array_equal(output, gray)


def test_severe_edit_clips_at_page_boundary():
    slot = {"cell_id": "A", "disposition": "submit", "glyph_bbox": [0, 0, 50, 50]}
    apply_image_policy({"slots": [slot]}, np.full((70, 70), 190, np.uint8))
    assert slot["edit_bbox"] == [0, 0, 55, 55]


def test_m4_background_dilation_cannot_expand_severe_box():
    ledger = read_ledger(1)
    image = np.zeros((120, 120), dtype=np.uint8)
    image[20:60, 20:60] = 220
    plan_repair_boxes(ledger, None, (120, 120), gray=image)
    base = Image.new("L", (120, 120))
    base.paste(255, (15, 15, 65, 65))
    src = Image.fromarray(image).convert("RGB")
    _, mask = server._apply_m4_stele(src, src, base, ledger["cells"], ledger["slots"], image == 255)
    assert mask.getbbox() == (16, 16, 64, 64)


def test_vertical_refinement_after_matching(monkeypatch):
    from benchmarks.stele_joint_eval import glyph_y

    ledger = read_ledger(1)
    gray = np.zeros((120, 120), np.uint8)
    plan_repair_boxes(ledger, None, (120, 120), gray=gray)
    slot = ledger["slots"][0]
    slot["glyph_bbox"] = [20, 28, 60, 68]
    ink = np.zeros_like(gray, dtype=bool)
    ink[24:56, 26:54] = True
    # Actual ink profile must propose an upward correction.
    assert glyph_y.propose_y(ink, slot["glyph_bbox"], 40) < 0
    monkeypatch.setattr(glyph_y, "propose_y", lambda *_: -8)
    image = Image.fromarray(gray)
    votes = iter(["R", "L"])
    result = glyph_y.refine_glyph_y(ledger, image, ink, lambda *_: {"choice": next(votes)})
    assert result == {"move": 1}
    assert slot["glyph_bbox"] == slot["bbox"] == [20, 20, 60, 60]
    assert slot["edit_bbox"] == [0, 0, 80, 80]
    assert slot["cell_id"] == "C01_R01" and slot["recovered_character"] == "石"
    assert ledger["cells"][0]["glyph_bbox_px"] == slot["glyph_bbox"]
    result = glyph_y.refine_glyph_y(ledger, image, ink, lambda *_: {"choice": "L"})
    assert result == {"uncertain": 1} and slot["glyph_bbox"] == [20, 28, 60, 68]


def test_vertical_guard_blocks_neighbor_and_rejects_drift(monkeypatch):
    from benchmarks.stele_joint_eval import glyph_y

    ledger = read_ledger()
    gray = np.zeros((120, 120), np.uint8)
    plan_repair_boxes(ledger, None, (120, 120))
    image = Image.fromarray(gray)
    monkeypatch.setattr(glyph_y, "propose_y", lambda _, box, pitch: 6 if box[1] == 20 else -6)
    votes = iter(["R", "L", "R", "L"])
    counts = glyph_y.refine_glyph_y(ledger, image, gray, lambda *_: {"choice": next(votes)}, workers=1)
    assert counts == {"neighbor_guard": 2}
    assert all(s["glyph_bbox"] == s["grid_glyph_bbox"] for s in ledger["slots"])
    monkeypatch.setattr(glyph_y, "propose_y", lambda *_: 9)
    counts = glyph_y.refine_glyph_y(ledger, image, gray, lambda *_: pytest.fail("invalid candidate"))
    assert counts == {"row_guard": 2}
