"""Unit tests verifying all Agent v7 bug fixes and new modules."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from benchmarks.stele_joint_eval.agent_v7_align import (
    anchored_semiglobal_align,
    find_topk_distinct_paths,
)
from benchmarks.stele_joint_eval.agent_v7_state import (
    decide_v7_ledger,
    record_conditioned_verification,
    record_dgl_conditioned_obs,
    record_independent_obs,
    update_v7_cell_states,
)
from benchmarks.stele_joint_eval.glyph_bank_v7 import GlyphBankV7, scan_region_cv


def test_v7_decoupled_state_and_dgl_inspect_only():
    # Cell 1: DGL flagged, but independent visual says intact & no local weakness -> must NOT submit under inspect_only!
    c1 = {"cell_id": "C1", "bbox_px": [0, 0, 50, 50], "ink_fraction": 0.15, "dgl_draft": {"damaged": True}}
    record_independent_obs(c1, "v1", "column_read", {"candidates": [{"char": "佛", "score": 0.9}], "integrity": "intact", "contamination": "clean", "conf": 0.9})
    c1["alignment"] = {"character": "佛", "source_character": "佛", "document_id": "d", "alignment_id": "a", "alignment_score": 100.0, "text_offset": 10}
    c1["text_hypotheses"] = [{"character": "佛"}]

    # Cell 2: DGL NOT flagged, independent visual sees missing strokes -> MUST submit under inspect_only & none!
    c2 = {"cell_id": "C2", "bbox_px": [60, 0, 110, 50], "ink_fraction": 0.08, "dgl_draft": {"damaged": False}}
    record_independent_obs(c2, "v2", "inspect_cell", {"candidates": [{"char": "說", "score": 0.8}], "integrity": "partial_stroke", "contamination": "noisy_smeared", "conf": 0.8})
    c2["alignment"] = {"character": "說", "source_character": "說", "document_id": "d", "alignment_id": "a", "alignment_score": 100.0, "text_offset": 11}
    c2["text_hypotheses"] = [{"character": "說"}]

    # Cell 3: DGL-conditioned obs stored separately and does NOT pollute independent_obs!
    record_dgl_conditioned_obs(c1, "dm1", "inspect_damage", {"dgl_confirmed_damage": False, "integrity": "intact", "conf": 0.8})
    # Wrong candidate-conditioned verification does NOT mutate visual_char!
    record_conditioned_verification(c2, "ver1", "g4_panel_verify", ["設"], {"char": "設", "matches_candidate": True, "compatibility": "high", "integrity": "partial_stroke"})

    out = decide_v7_ledger([c1, c2], dgl_role="inspect_only")
    assert c1["disposition"] == "intact" and c1["repair_action"] == "keep"
    assert c2["disposition"] == "submit" and c2["repair_action"] == "stroke_repair"
    assert c2["visual_char"] == "說"  # isolated from wrong '設'
    assert len(c1["dgl_conditioned_obs"]) == 1


def test_v7_true_semiglobal_and_distinct_topk_offsets():
    # Duplicate passage with two occurrences separated by >40 chars
    passage = "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏" + "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳" + "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏"
    q = "天地玄黃宇宙洪荒"
    cells = [
        {"cell_id": f"C{i}", "ink_fraction": 0.15, "visual_char": ch, "visual_candidates": [{"char": ch, "canon": ch, "norm_share": 1.0}], "v7_state": {"occupancy": "occupied", "integrity": "intact"}}
        for i, ch in enumerate(q)
    ]
    paths = find_topk_distinct_paths(cells, passage, doc_id="doc1", k=2, min_separation=16)
    assert len(paths) >= 1
    assert paths[0].cell_to_text[0] == "天"
    assert paths[0].cell_to_offset[0] in (0, 40)

    # Full semi-global aligns an interior erased cell monotonically without zero reset
    q_cells = [dict(c) for c in cells]
    q_cells[3] = {"cell_id": "C3", "ink_fraction": 0.0, "visual_char": None, "visual_candidates": [], "v7_state": {"occupancy": "occupied", "integrity": "severe_missing"}}
    p = anchored_semiglobal_align(q_cells, passage[:20], doc_id="doc1")
    assert p.cell_to_text[3] == "黄" or p.cell_to_text[3] == "黃"
    assert p.cell_to_reason[3] == "erased_slot_filled"


def test_v7_glyph_bank_consensus_damage_maps_and_abstention():
    canvas = Image.new("RGB", (300, 100), (24, 24, 24))
    dr = ImageDraw.Draw(canvas)
    # Two intact instances of "十"
    for ox in (10, 90):
        dr.line([(ox + 30, 16), (ox + 30, 64)], fill=(235, 235, 235), width=6)
        dr.line([(ox + 12, 40), (ox + 48, 40)], fill=(235, 235, 235), width=6)
    cells = [
        {"cell_id": "T1", "bbox_px": [10, 10, 70, 70], "visual_char": "十", "visual_status": "intact", "visual_conf": 0.95},
        {"cell_id": "T2", "bbox_px": [90, 10, 150, 70], "visual_char": "十", "visual_status": "intact", "visual_conf": 0.92},
    ]
    bank = GlyphBankV7.build_from_cells(canvas, cells)
    # Damaged copy: bottom half missing -> M_missing should be high
    dmg = canvas.crop((10, 10, 70, 70)).copy()
    ImageDraw.Draw(dmg).rectangle([(0, 44), (60, 60)], fill=(24, 24, 24))
    diag = bank.diagnose_damage(dmg, "十", exclude_cell_id="TEST")
    assert diag["status"] == "diagnosed"
    assert diag["missing_stroke_ratio"] > 0.15
    assert set(diag["maps"].keys()) >= {"missing", "extra", "surviving", "uncertainty"}

    # Abstention when no same-stele ref exists
    ab = bank.diagnose_damage(dmg, "龍", exclude_cell_id="TEST")
    assert ab["status"] == "no_evidence"

    # Independent CV scan_region produces anomaly map without DGL
    sr = scan_region_cv(canvas, cells)
    assert sr["anomaly_map"].shape == (100, 300)
