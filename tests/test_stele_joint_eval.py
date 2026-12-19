"""Unit tests for benchmarks.stele_joint_eval."""

import json
from pathlib import Path
from PIL import ImageFont

from benchmarks.stele_joint_eval.make_visual_tasks import build_one_stele
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever
from benchmarks.stele_joint_eval.run_visual_eval import score_stele


def test_joint_retriever_unique_vs_ambiguous(tmp_path: Path):
    chunks = tmp_path / "chunks.jsonl"
    rows = [
        {
            "chunk_id": "d1_c0", "doc_id": "d1", "title": "碑一", "juan": "1",
            "edition": "e1", "url": "", "text": "府君諱明字文遠太原人也", "norm_text": "府君讳明字文远太原人也",
        },
        {
            "chunk_id": "d2_c0", "doc_id": "d2", "title": "碑二", "juan": "1",
            "edition": "e2", "url": "", "text": "府君諱朋字文遠太原人也", "norm_text": "府君讳朋字文远太原人也",
        },
        {
            "chunk_id": "d3_c0", "doc_id": "d3", "title": "千字文", "juan": "1",
            "edition": "e3", "url": "", "text": "天地玄黃宇宙洪荒日月盈昃", "norm_text": "天地玄黄宇宙洪荒日月盈昃",
        },
    ]
    chunks.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    ret = JointRetriever(chunks)

    u = ret.search_with_status("天地玄黃宇宙□荒日月盈昃")
    assert u["status"] == "unique"
    assert u["unique_answer"] == "洪"

    a = ret.search_with_status("府君諱□字文遠")
    assert a["status"] == "ambiguous"
    assert set(a["candidates"]) == {"明", "朋"}

    n = ret.search_with_status("甲乙丙丁□戊己庚辛")
    assert n["status"] == "no_match"


def test_build_one_stele_and_score(tmp_path: Path):
    font_path = Path("UniHIR/font/KaiXinSongA.ttf")
    if not font_path.is_file():
        return
    pub = tmp_path / "public"
    gt = tmp_path / "private_gt"
    passage = "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏"
    meta = build_one_stele(
        "S2_00", "S2", True, passage, {"doc_id": "d0", "title": "测试"}, str(font_path), pub, gt, seed=7, rows=6, cols=4, grid_h=384
    )
    assert (pub / "S2_00" / "ortho_2d.png").is_file()
    assert (pub / "S2_00" / "depth_3d.png").is_file()
    assert (pub / "S2_00" / "normal_3d.png").is_file()
    assert (pub / "S2_00" / "oblique_3d.png").is_file()
    assert not (pub / "S2_00" / "gt.json").exists()
    gt_obj = json.loads((gt / "S2_00" / "gt.json").read_text(encoding="utf-8"))
    preds = {s["slot_id"]: {"slot_id": s["slot_id"], "observed_character": s["gt_char"], "damage_type": s["damage_type"]} for s in gt_obj["slots"]}
    sc = score_stele("S2", gt_obj["slots"], preds)
    assert sc["intact_ok"] == sc["intact_n"]
    assert sc["damaged_rec_ok"] == sc["damaged_n"]


def test_multi_gap_query_and_search(tmp_path: Path):
    from benchmarks.stele_joint_eval.retrieval_eval import parse_multi_gap_query

    segs, gaps = parse_multi_gap_query("天地□黃宇宙□□荒")
    assert segs == ["天地", "黄宇宙", "荒"]
    assert gaps == [1, 2]

    chunks = tmp_path / "chunks.jsonl"
    rows = [
        {
            "chunk_id": "d3_c0", "doc_id": "d3", "title": "千字文", "juan": "1",
            "edition": "e3", "url": "", "text": "天地玄黃宇宙洪荒日月盈昃", "norm_text": "天地玄黄宇宙洪荒日月盈昃",
        },
    ]
    chunks.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    ret = JointRetriever(chunks)
    res = ret.search_with_status("天地□黃宇宙□荒", target_gap_index=1)
    assert res["status"] == "unique"
    assert res["unique_answer"] == "洪"


def test_locate_slots_on_synthetic_stele(tmp_path: Path):
    from PIL import Image
    from benchmarks.stele_joint_eval.lookup_tools import locate_slots

    font_path = Path("UniHIR/font/KaiXinSongA.ttf")
    if not font_path.is_file():
        return
    pub = tmp_path / "public"
    gt = tmp_path / "private_gt"
    passage = "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏"
    build_one_stele(
        "S0_00", "S0", True, passage, {"doc_id": "d0", "title": "测试"}, str(font_path), pub, gt, seed=7, rows=6, cols=4, grid_h=384
    )
    img = Image.open(pub / "S0_00" / "ortho_2d.png")
    slots = locate_slots(img)
    gt_slots = json.loads((gt / "S0_00" / "gt.json").read_text(encoding="utf-8"))["slots"]
    assert len(slots) == len(gt_slots)

    def iou(a, b):
        x0, y0 = max(a[0], b[0]), max(a[1], b[1])
        x1, y1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x1 - x0) * max(0, y1 - y0)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / max(1, union)

    best = [max(iou(g["bbox"], s["bbox"]) for s in slots) for g in gt_slots]
    assert sum(best) / len(best) > 0.75


def test_external_understanding_build_text_merge():
    from UniHIR.external_understanding import ledger_to_external_records, build_text_merge

    slots = [
        {"bbox": [0, 0, 100, 100], "damage_type": "intact", "observed_character": "天", "recovered_character": "天", "disposition": "intact"},
        {"bbox": [100, 100, 200, 200], "damage_type": "missing", "observed_character": None, "recovered_character": "玄", "disposition": "submit"},
        {"bbox": [200, 200, 300, 300], "damage_type": "missing", "observed_character": None, "recovered_character": None, "disposition": "hold", "candidate_characters": ["宇", "宙"]},
    ]
    records = ledger_to_external_records(slots, (1000, 1000))
    assert len(records) == 2
    assert records[0].repair_status == "accepted"
    assert records[1].repair_status == "ambiguous_hold"
    merged = build_text_merge(records)
    assert merged == "<|box_start|>100,100,200,200,玄<|box_end|>"

    # Legacy ledgers without disposition are not accepted in the production path.
    legacy = ledger_to_external_records(
        [{"bbox": [0, 0, 10, 10], "damage_type": "partial", "observed_character": "天", "recovered_character": "天"}],
        (1000, 1000),
    )
    assert legacy[0].repair_status == "skipped"
    assert legacy[0].recovered_character is None
    assert build_text_merge(legacy) == ""

    # submit with invalid recovered char or invalid bbox is rejected.
    bad = ledger_to_external_records(
        [
            {"bbox": [0, 0, 10, 10], "damage_type": "partial", "observed_character": "天", "recovered_character": "天地", "disposition": "submit"},
            {"bbox": [10, 10, 5, 20], "damage_type": "partial", "observed_character": "天", "recovered_character": "天", "disposition": "submit"},
        ],
        (100, 100),
    )
    assert [r.repair_status for r in bad] == ["skipped", "skipped"]
    assert build_text_merge(bad) == ""

    gated = ledger_to_external_records(
        [
            {
                "bbox": [0, 0, 10, 10], "damage_type": "partial", "observed_character": "天",
                "recovered_character": "天", "disposition": "submit",
                "document_id": "doc", "alignment_id": "align",
                "observations": [{"view_id": "v1", "source": "column_read"}],
            },
            {"bbox": [10, 10, 20, 20], "damage_type": "partial", "observed_character": "地", "recovered_character": "地", "disposition": "hold"},
            {"bbox": [20, 20, 30, 30], "damage_type": "erased", "observed_character": None, "recovered_character": "玄", "disposition": "blank"},
        ],
        (100, 100),
    )
    assert [r.repair_status for r in gated] == ["accepted", "ambiguous_hold", "skipped"]
    assert gated[1].recovered_character is None and gated[2].recovered_character is None
    assert gated[0].source_ids == ["doc", "align"]
    assert gated[0].view_ids == ["v1"]
    assert gated[0].cell_bbox_1000 == gated[0].glyph_bbox_1000 == gated[0].bbox_1000


def test_agent_v5_dp_and_dispositions():
    from benchmarks.stele_joint_eval.agent_v5_core import finalize_ledger, smith_waterman, update_visual_consensus

    # extra cell + erased cell: DP should keep physical indices stable
    res = smith_waterman(["佛", "说", "X", None, "昧", "海"], "佛说三昧海经")
    assert res.cell_to_text[0] == "佛"
    assert res.cell_to_text[1] == "说"
    assert res.cell_to_text[3] == "三"
    assert res.cell_to_text[4] == "昧"
    assert res.cell_to_text[5] == "海"

    cells = []
    for cid, bbox, obs, status, hyp in [
        ("C01_R01", [0, 0, 10, 10], None, "erased", "昧"),
        ("C01_R02", [0, 10, 10, 20], "海", "partial", "海"),
        ("C01_R03", [0, 20, 10, 30], "經", "intact", None),
    ]:
        cell = {
            "cell_id": cid, "bbox_px": bbox, "observations": [],
            "text_hypotheses": ([{"character": hyp}] if hyp else []),
            "alignment": ({"character": hyp, "document_id": "d", "alignment_id": "a"} if hyp else None),
        }
        if obs is not None or status != "intact":
            cell["observations"].append({"view_id": "v", "source": "column_read", "observed_character": obs, "status": status, "conf": 0.9})
        cells.append(cell)
    update_visual_consensus(cells)
    ledger = finalize_ledger(cells)
    assert [(s["cell_id"], s["disposition"], s.get("recovered_character")) for s in ledger["slots"]] == [
        ("C01_R01", "submit", "昧"),
        ("C01_R02", "submit", "海"),
    ]


def test_agent_v5_policy_gates_and_glyph_preservation():
    from benchmarks.stele_joint_eval.agent_v5_core import finalize_ledger, update_visual_consensus

    cells = []
    for cid, col_status, local_status, obs, hyp, source, status in [
        ("C01_R01", "partial", "partial", "難", "难", "難", "partial"),
        ("C01_R02", "erased", "erased", "云", "说", "說", "conflict"),
        ("C01_R03", "intact", "erased", "林", "殊", "殊", "conflict"),
        ("C01_R04", "intact", "intact", "佛", "佛", "佛", "intact"),
    ]:
        cell = {
            "cell_id": cid, "bbox_px": [0, 0, 10, 10],
            "observations": [
                {"view_id": "col", "source": "column_read", "status": col_status, "conf": 0.9},
                {"view_id": "loc", "source": "local_crop", "status": local_status, "conf": 0.9},
            ],
            "text_hypotheses": [{"character": hyp, "source_character": source}],
            "alignment": {"character": hyp, "source_character": source, "document_id": "d", "alignment_id": "a"},
        }
        cells.append(cell)
    update_visual_consensus(cells)
    # restore observed chars (consensus picks them from observations)
    for cell, ch in zip(cells, ["難", "云", "林", "佛"]):
        if ch:
            cell["visual_char"] = ch
    col_primary = finalize_ledger(json.loads(json.dumps(cells)), "col_primary", image_size=(10, 10))
    assert col_primary["submit_count"] == 2
    assert [(s["cell_id"], s["recovered_character"]) for s in col_primary["slots"] if s["disposition"] == "submit"] == [
        ("C01_R01", "難"), ("C01_R02", "說")
    ]
    col_or_local = finalize_ledger(json.loads(json.dumps(cells)), "col_or_local_erased", image_size=(10, 10))
    assert col_or_local["submit_count"] == 3
    assert [(s["cell_id"], s["recovered_character"]) for s in col_or_local["slots"] if s["disposition"] == "submit"] == [
        ("C01_R01", "難"), ("C01_R02", "說"), ("C01_R03", "殊")
    ]
    # Coordinate check rejects out-of-bounds/non-unique cells.
    bad_cells = json.loads(json.dumps(cells[:1]))
    bad_cells[0]["bbox_px"] = [0, 0, 20, 10]
    bad = finalize_ledger(bad_cells, "col_primary", image_size=(10, 10))
    assert bad["submit_count"] == 0
    dup_cells = json.loads(json.dumps(cells[:1]))
    dup_cells[0]["text_hypotheses"].append({"character": "雨"})
    dup = finalize_ledger(dup_cells, "col_primary", image_size=(10, 10))
    assert dup["submit_count"] == 0


def test_chinese_variants_and_cross_script_retrieval(tmp_path: Path):
    from benchmarks.stele_joint_eval.chinese_variants import (
        is_ambiguous_s2t,
        is_same_char_cs,
        prefer_traditional_glyph,
        s2t_candidates,
        to_simplified_canonical,
    )
    from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever

    assert to_simplified_canonical("地生蓮花臺上繫念遶佛七帀") == "地生莲花台上系念绕佛七匝"
    assert is_same_char_cs("說", "说")
    assert is_same_char_cs("帀", "匝")
    assert is_same_char_cs("𫝹", "念")
    assert is_ambiguous_s2t("于")
    assert "於" in s2t_candidates("于") and "于" in s2t_candidates("于")
    assert prefer_traditional_glyph(["说"]) == "說"
    assert prefer_traditional_glyph(["于", "於"]) == "於"

    chunks = tmp_path / "chunks.jsonl"
    # Intentionally store stale norm_text lacking 蓮/臺/繫/遶 to verify on-load re-canonicalization.
    rows = [
        {
            "chunk_id": "g_c0", "doc_id": "g", "title": "观佛", "juan": "9",
            "edition": "cbeta", "url": "",
            "text": "作此勸時地生蓮花七寶臺上繫念遶佛七匝",
            "norm_text": "作此劝时地生蓮花七宝臺上繫念遶佛七匝",
        },
        {
            "chunk_id": "g_c1", "doc_id": "g2", "title": "观佛异本", "juan": "9",
            "edition": "simp", "url": "",
            "text": "作此劝时地生莲花七宝台上系念绕佛七匝",
            "norm_text": "作此劝时地生莲花七宝台上系念绕佛七匝",
        },
    ]
    chunks.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    ret = JointRetriever(chunks)

    res = ret.search_with_status("作此劝时地生□花七宝台上系念绕佛七匝")
    assert res["status"] == "unique"
    assert res["unique_answer"] == "莲"
    assert res["original_answer"] == "蓮"


def test_agent_v5_dgl_draft_and_verify_recheck():
    import numpy as np
    from PIL import Image, ImageDraw
    from benchmarks.stele_joint_eval.agent_v5_core import (
        attach_dgl_draft,
        finalize_ledger,
        select_disputed,
        update_visual_consensus,
    )

    draft = Image.new("RGB", (120, 60), (240, 240, 240))
    draw = ImageDraw.Draw(draft)
    # Blue DGL highlight in cell C01_R01 [0, 0, 60, 60] only.
    draw.rectangle([10, 12, 48, 50], fill=(100, 150, 255))

    cells = [
        {
            "cell_id": "C01_R01",
            "bbox_px": [0, 0, 60, 60],
            "ink_fraction": 0.15,
            "observations": [
                {"view_id": "col", "source": "column_read", "observed_character": None, "status": "erased", "conf": 0.9},
            ],
            "text_hypotheses": [{"character": "说", "source_character": "說"}],
            "alignment": {"character": "说", "source_character": "說", "document_id": "d", "alignment_id": "a"},
        },
        {
            "cell_id": "C01_R02",
            "bbox_px": [60, 0, 120, 60],
            "ink_fraction": 0.25,
            "observations": [
                {"view_id": "col", "source": "column_read", "observed_character": "于", "status": "intact", "conf": 0.9},
            ],
            "text_hypotheses": [{"character": "于", "source_character": "于"}],
            "alignment": {"character": "于", "source_character": "于", "document_id": "d", "alignment_id": "a"},
        },
    ]
    dgl_info = attach_dgl_draft(cells, draft, image_size=(120, 60))
    assert dgl_info["damaged_cells"] == 1
    assert cells[0]["dgl_draft"]["damaged"] is True
    assert cells[1]["dgl_draft"]["damaged"] is False
    # Tightened glyph_bbox stays inside cell bbox and tracks blue mask.
    assert cells[0]["glyph_bbox_px"] == [8, 10, 51, 53]

    update_visual_consensus(cells)
    # C01_R01 is DGL-damaged & erased; C01_R02 has 1-to-many '于' without locked Traditional form.
    disputed = select_disputed(cells, set(), max_crops=10, allow_recheck=True)
    assert [c["cell_id"] for c in disputed] == ["C01_R01", "C01_R02"]

    # Simulate verify_recheck resolving C01_R02 as intact '於' and confirming C01_R01 as partial '說'.
    cells[0]["observations"].append(
        {"view_id": "v1", "source": "verify_recheck", "observed_character": "说", "status": "partial", "conf": 0.95}
    )
    cells[1]["observations"].append(
        {"view_id": "v2", "source": "verify_recheck", "observed_character": "於", "status": "intact", "conf": 0.95}
    )
    update_visual_consensus(cells)
    assert cells[1]["visual_char"] == "於"
    assert cells[1]["visual_status"] == "intact"

    ledger = finalize_ledger(cells, gate_mode="dgl_assisted", image_size=(120, 60))
    assert [(s["cell_id"], s["disposition"], s["recovered_character"], s["glyph_bbox"]) for s in ledger["slots"]] == [
        ("C01_R01", "submit", "說", [8, 10, 51, 53])
    ]

    # Regression: Traditional-only wrong observation ('無') must never override target alignment ('身').
    from benchmarks.stele_joint_eval.agent_v5_core import _render_glyph
    assert _render_glyph("無", "身", "身", visual_agree=False) == "身"


def test_boundary_extrapolation_and_ooc_visual_fallback():
    from benchmarks.stele_joint_eval.agent_v5_core import (
        AlignResult,
        extrapolate_alignment_boundaries,
        finalize_ledger,
    )

    # Layout: C01_R01 (outside title), C02_R01 (aligned '修'), C02_R02 (damaged tail '三'),
    #         C03_R01 (outside colophon blank), C03_R02 (outside colophon high-conf damaged '別').
    cells = [
        {
            "cell_id": "C01_R01", "column": 1, "row": 1, "bbox_px": [10, 10, 50, 50],
            "ink_fraction": 0.25, "visual_char": "經", "visual_status": "partial", "visual_conf": 0.6,
            "dgl_draft": {"damaged": True},
            "observations": [
                {"source": "column_read", "observed_character": "無", "status": "partial", "conf": 0.5},
                {"source": "ooc_column_read", "observed_character": "經", "is_blank": False, "status": "partial", "conf": 0.90},
                {"source": "ooc_cell_read", "observed_character": "经", "is_blank": False, "status": "partial", "conf": 0.85},
            ],
            "text_hypotheses": [], "alignment": None,
        },
        {
            "cell_id": "C02_R01", "column": 2, "row": 1, "bbox_px": [60, 10, 100, 50],
            "ink_fraction": 0.30, "visual_char": "修", "visual_status": "intact", "visual_conf": 0.95,
            "dgl_draft": {"damaged": False},
            "observations": [{"source": "column_read", "observed_character": "修", "status": "intact", "conf": 0.95}],
            "text_hypotheses": [{"character": "修", "source_character": "修", "document_id": "d1", "rank": 0}],
            "alignment": {"character": "修", "source_character": "修", "document_id": "d1", "alignment_id": "a1", "alignment_score": 100.0},
        },
        {
            "cell_id": "C02_R02", "column": 2, "row": 2, "bbox_px": [60, 55, 100, 95],
            "ink_fraction": 0.15, "visual_char": "寺", "visual_status": "erased", "visual_conf": 0.4,
            "dgl_draft": {"damaged": True},
            "observations": [{"source": "column_read", "observed_character": "寺", "status": "erased", "conf": 0.4}],
            "text_hypotheses": [], "alignment": None,
        },
        {
            "cell_id": "C03_R01", "column": 3, "row": 1, "bbox_px": [110, 10, 150, 50],
            "ink_fraction": 0.01, "visual_char": None, "visual_status": "obscured", "visual_conf": 0.0,
            "dgl_draft": {"damaged": True},
            "observations": [
                {"source": "ooc_column_read", "observed_character": None, "is_blank": True, "status": "blank", "conf": 0.0},
            ],
            "text_hypotheses": [], "alignment": None,
        },
        {
            "cell_id": "C03_R02", "column": 3, "row": 2, "bbox_px": [110, 55, 150, 95],
            "ink_fraction": 0.20, "visual_char": "別", "visual_status": "partial", "visual_conf": 0.85,
            "dgl_draft": {"damaged": True},
            "observations": [
                {"source": "ooc_column_read", "observed_character": "別", "is_blank": False, "status": "partial", "conf": 0.86},
                {"source": "ooc_cell_read", "observed_character": "別", "is_blank": False, "status": "partial", "conf": 0.84},
            ],
            "text_hypotheses": [], "alignment": None,
        },
    ]
    # Extrapolate tail: must recover C02_R02 -> '三' and MUST NOT bleed into C03_R01!
    best = AlignResult(score=100.0, pairs=[(1, 1)], text_offset=0, doc_id="d1")
    ext = extrapolate_alignment_boundaries(cells, best, "廣修三十七", source_text="廣修三十七", max_steps=2)
    assert ext == [2]
    assert cells[2]["alignment"]["character"] == "三"
    assert cells[2]["alignment"]["source"] == "boundary_extrapolation"
    assert cells[3]["alignment"] is None

    # Default (allow_ooc_visual=False): only C02_R02 submits; C01_R01 & C03_R02 stay hold.
    led_strict = finalize_ledger([dict(c) for c in cells], gate_mode="dgl_assisted", image_size=(200, 120))
    assert [(s["cell_id"], s["disposition"], s["recovered_character"]) for s in led_strict["slots"] if s["disposition"] == "submit"] == [
        ("C02_R02", "submit", "三")
    ]

    # Enabled (allow_ooc_visual=True): C01_R01 ('經', trad), C02_R02 ('三', body ext), C03_R02 ('別', ooc) submit;
    # C03_R01 (blank stone) stays hold!
    led_ooc = finalize_ledger([dict(c) for c in cells], gate_mode="dgl_assisted", image_size=(200, 120), allow_ooc_visual=True)
    subs = [(s["cell_id"], s["recovered_character"], s["evidence_type"]) for s in led_ooc["slots"] if s["disposition"] == "submit"]
    assert subs == [
        ("C01_R01", "經", "submit_ooc_visual_only"),
        ("C02_R02", "三", "submit_dgl_assisted"),
        ("C03_R02", "別", "submit_ooc_visual_only"),
    ]
    c03_r01 = next(s for s in led_ooc["slots"] if s["cell_id"] == "C03_R01")
    assert c03_r01["disposition"] == "hold"

