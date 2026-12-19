"""Unit tests for Agent v6 modules (evidence separation, multi-candidate alignment, glyph bank, scheduler)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from benchmarks.stele_joint_eval.agent_v6_align import (
    clear_stale_alignments,
    evidence_aware_align,
)
from benchmarks.stele_joint_eval.agent_v6_evidence import (
    add_conditioned_verification,
    add_independent_observation,
    aggregate_independent_visual,
    classify_uncertainty,
)
from benchmarks.stele_joint_eval.agent_v6_scheduler import schedule_actions
from benchmarks.stele_joint_eval.glyph_bank import SameSteleGlyphBank


def test_visual_candidate_distribution_and_evidence_separation():
    cell = {"cell_id": "C01_R01", "bbox_px": [0, 0, 60, 60], "ink_fraction": 0.12}
    # Three independent reads with ambiguity: 觀 / 勸 / 歡
    add_independent_observation(cell, "v1", "column_read", {
        "candidates": [{"char": "觀", "score": 0.8}, {"char": "勸", "score": 0.6}],
        "status": "partial", "conf": 0.7, "visible_radicals": "見",
    })
    add_independent_observation(cell, "v2", "local_crop", {
        "candidates": [{"char": "勸", "score": 0.7}, {"char": "觀", "score": 0.65}, {"char": "歡", "score": 0.4}],
        "status": "partial", "conf": 0.65,
    })
    res = aggregate_independent_visual(cell)
    canons = [c["canon"] for c in res["visual_candidates"]]
    assert "观" in canons and "劝" in canons and "欢" in canons
    assert res["visual_ambiguous"] is True
    assert res["visual_status"] == "partial"  # decoupled from candidate reading

    # Inject a WRONG candidate-conditioned verification (e.g. 迦)
    before_char = cell["visual_char"]
    add_conditioned_verification(cell, "ver1", "verify_recheck", ["迦"], {
        "char": "迦", "status": "partial", "matches_candidate": True, "conf": 0.99,
    })
    after = aggregate_independent_visual(cell)
    assert after["visual_char"] == before_char
    assert all(c["char"] != "迦" for c in after["visual_candidates"])
    assert len(cell["conditioned_verifications"]) == 1


def test_evidence_aware_alignment_uses_top3_and_recovers_erased_and_head():
    # Passage: 佛言世尊我今欲說
    passage = "佛言世尊我今欲說"
    cells = [
        # Column head completely erased (ink=0, DGL damaged!)
        {"cell_id": "C1_R1", "visual_candidates": [], "visual_char": None, "visual_status": "erased", "ink_fraction": 0.0, "dgl_draft": {"damaged": True}},
        {"cell_id": "C1_R2", "visual_candidates": [{"char": "言", "canon": "言", "norm_share": 1.0}], "visual_char": "言", "visual_status": "intact"},
        {"cell_id": "C1_R3", "visual_candidates": [{"char": "世", "canon": "世", "norm_share": 1.0}], "visual_char": "世", "visual_status": "intact"},
        # Ambiguous cell: top-1 is wrong (尊->遵), but correct 尊 is rank-2!
        {"cell_id": "C1_R4", "visual_candidates": [{"char": "遵", "canon": "遵", "norm_share": 0.55}, {"char": "尊", "canon": "尊", "norm_share": 0.45}], "visual_char": "遵", "visual_status": "partial", "visual_ambiguous": True},
        # Completely erased interior cell between anchors
        {"cell_id": "C1_R5", "visual_candidates": [], "visual_char": None, "visual_status": "erased", "ink_fraction": 0.0, "dgl_draft": {"damaged": True}},
        {"cell_id": "C1_R6", "visual_candidates": [{"char": "今", "canon": "今", "norm_share": 1.0}], "visual_char": "今", "visual_status": "intact"},
        {"cell_id": "C1_R7", "visual_candidates": [{"char": "欲", "canon": "欲", "norm_share": 1.0}], "visual_char": "欲", "visual_status": "intact"},
        {"cell_id": "C1_R8", "visual_candidates": [{"char": "說", "canon": "说", "norm_share": 1.0}], "visual_char": "說", "visual_status": "intact"},
    ]
    res = evidence_aware_align(cells, passage)
    assert res.cell_to_text[0] == "佛"  # head recovered!
    assert res.cell_to_text[3] == "尊"  # rank-2 matched!
    assert res.cell_to_text[4] == "我"  # erased interior filled!
    assert res.cell_to_reason[0] in ("erased_slot_filled", "head_anchor_extrapolated")
    assert res.cell_to_reason[3] == "candidate_rank2plus_match"
    assert res.cell_to_reason[4] == "erased_slot_filled"

    # With zero erased_diag_bonus, head anchor extrapolation still recovers column head.
    res_ext = evidence_aware_align(cells, passage, erased_diag_bonus=0.0)
    assert res_ext.cell_to_text[0] == "佛"
    assert res_ext.cell_to_reason[0] == "head_anchor_extrapolated"

    cells[0]["alignment"] = {"character": "stale"}
    clear_stale_alignments(cells)
    assert cells[0]["alignment"] is None and cells[0]["alignment_paths"] == []


def test_same_stele_glyph_bank_residual_matching():
    # Draw two distinct white-ink glyphs on a dark rubbing canvas
    canvas = Image.new("RGB", (200, 100), (25, 25, 25))
    dr = ImageDraw.Draw(canvas)
    # Glyph A ("十"): cross at [10,10,70,70]
    dr.line([(40, 18), (40, 62)], fill=(235, 235, 235), width=6)
    dr.line([(18, 40), (62, 40)], fill=(235, 235, 235), width=6)
    # Glyph B ("口"): square at [110,10,170,70]
    dr.rectangle([(122, 22), (158, 58)], outline=(235, 235, 235), width=6)

    cells = [
        {"cell_id": "A1", "bbox_px": [10, 10, 70, 70], "visual_char": "十", "visual_status": "intact", "visual_conf": 0.95},
        {"cell_id": "B1", "bbox_px": [110, 10, 170, 70], "visual_char": "口", "visual_status": "intact", "visual_conf": 0.95},
    ]
    bank = SameSteleGlyphBank.build_from_cells(canvas, cells)
    assert bank.stats()["unique_chars"] == 2

    # Damaged "十" (bottom half erased) should still match "十" >> "口"
    dmg = canvas.crop((10, 10, 70, 70)).copy()
    ImageDraw.Draw(dmg).rectangle([(0, 44), (60, 60)], fill=(25, 25, 25))
    m_a = bank.match_residual_strokes(dmg, "十", exclude_cell_id="TEST", use_font_fallback=False)
    m_b = bank.match_residual_strokes(dmg, "口", exclude_cell_id="TEST", use_font_fallback=False)
    assert m_a["source"] == "same_stele"
    assert m_a["score"] > m_b["score"] + 0.15


def test_uncertainty_scheduler_respects_budget_and_routes_tools():
    cells = [
        {"cell_id": "C1", "visual_char": "于", "visual_status": "partial", "visual_conf": 0.6, "alignment": {"character": "于"}, "dgl_draft": {"damaged": True}},
        {"cell_id": "C2", "visual_char": "佛", "visual_status": "intact", "visual_conf": 0.5, "alignment": {"character": "佛"}, "dgl_draft": {"damaged": True}},
        {"cell_id": "C3", "visual_char": "說", "visual_status": "partial", "visual_conf": 0.4, "alignment": {"character": "說"}, "text_hypotheses": [{"character": "說"}, {"character": "設"}], "alignment_ambiguous": True},
        {"cell_id": "C4", "visual_char": "如", "visual_status": "intact", "visual_conf": 0.95, "alignment": {"character": "如"}, "dgl_draft": {"damaged": False}},
    ]
    assert classify_uncertainty(cells[0])[0] == "script_variant"
    assert classify_uncertainty(cells[1])[0] == "damage_uncertain"
    assert classify_uncertainty(cells[2])[0] == "retrieval_multi_candidate"
    assert classify_uncertainty(cells[3])[0] == "resolved"

    acts = schedule_actions(cells, vlm_budget_left=1, mode="uncertainty")
    vlm_acts = [a for a in acts if a.consumes_vlm]
    assert len(vlm_acts) == 1
    assert any(a.cell_id == "C3" and not a.consumes_vlm for a in acts)
