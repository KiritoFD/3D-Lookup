"""Unit tests for Stage3-v2 frontend fusion (banded SW, weak extension, calibration, B8 parser, fusion)."""
import numpy as np

from benchmarks.stele_joint_eval.stage3_frontend_v2 import (
    FastTaishoRetriever,
    banded_smith_waterman,
    calibrate_threshold_grade_reweighted,
    column_locked_weak_extend,
    fuse_stage3_v2_cells,
    normalize_stele_variant,
    parse_b8_json_reply,
)


def test_banded_sw_recovers_exact_alignment():
    doc = "如是我闻一时佛在舍卫国祇树给孤独园与大比丘众千二百五十人俱"
    cells = list(doc)
    cells[5] = None
    cells[12] = "错"
    sc, pairs = banded_smith_waterman(cells, "前文填充字符" + doc + "后文填充", band=20)
    assert sc > 40.0
    assert len(pairs) >= len(doc) - 2


def test_fast_taisho_retriever_and_weak_extend_skips_title_and_colophon():
    sutra = "大方广佛华严经尔时世尊在摩竭提国阿兰若法菩提场中始成正觉其地坚固金刚所成上妙宝轮及众宝华清净摩尼以为严饰诸色相海无边显现" * 3
    ret = FastTaishoRetriever.from_docs([("T0279", sutra)], win_len=120, stride=60)
    # Build 120 cells: C01 title (8 chars, unrelated) + body (100 chars from sutra, first 12 heavily corrupted) + C09 colophon (8 chars)
    cells = []
    for r in range(8):
        cells.append({"cell_id": f"C01_R{r+1:02d}", "column": 1, "row": r + 1, "visual_char": "某"[0]})
    body_start = 10
    for idx in range(110):
        col = 2 + idx // 17
        row = 1 + idx % 17
        ch = sutra[body_start + idx]
        # Heavily corrupt col 2 (keep 3 hits out of 17 -> weak extension should recover all 17!)
        if col == 2 and row not in (2, 7, 13):
            vis = "乱"
        else:
            vis = ch
        cells.append({"cell_id": f"C{col:02d}_R{row:02d}", "column": col, "row": row, "visual_char": vis, "top10_chars": [vis]})
    for r, ch in enumerate("施主陈国别驾开元"):
        cells.append({"cell_id": f"C09_R{r+1:02d}", "column": 9, "row": r + 1, "visual_char": ch})

    out = ret.align_cells(cells, lambda s: s.strip(), min_pairs=60, min_score=30.0)
    assert out.doc_id == "T0279"
    # C01 title & C09 donor colophon must NOT be overwritten
    assert "C01_R01" not in out.ext_map
    assert "C09_R01" not in out.ext_map
    # Heavily corrupted col 2 must be recovered via column-locked weak extension!
    assert out.ext_map.get("C02_R01") == sutra[body_start]


def test_grade_reweighted_threshold_and_fusion():
    rng = np.random.default_rng(0)
    p0 = rng.uniform(0.0, 0.35, 1000)
    p1 = rng.uniform(0.45, 0.80, 200)
    p2 = rng.uniform(0.75, 0.99, 400)
    p3 = rng.uniform(0.92, 1.00, 400)
    probs = np.concatenate([p0, p1, p2, p3])
    grades = np.array([0] * 1000 + [1] * 200 + [2] * 400 + [3] * 400)
    thr, f1 = calibrate_threshold_grade_reweighted(probs, grades, np.array([0.80, 0.05, 0.12, 0.03]))
    assert 0.35 <= thr <= 0.60
    assert f1 > 0.90

    cells = [
        {"cell_id": "C01_R01", "visual_char": "旧"},
        {"cell_id": "C02_R01", "visual_char": "错"},
        {"cell_id": "C02_R02", "visual_char": "好"},
    ]
    fused = fuse_stage3_v2_cells(
        cells,
        {"C01_R01": (0.80, "medium"), "C02_R01": (0.90, "severe"), "C02_R02": (0.10, "light")},
        aligned_map={"C02_R01": "佛"},
        b8_overrides={"C01_R01": "經"},
        thr=0.55,
    )
    assert fused[0]["recovered_character"] == "經" and fused[0]["evidence_type"] == "b8_forensic_agent"
    assert fused[1]["recovered_character"] == "佛" and fused[1]["evidence_type"] == "taisho_aligned"
    assert fused[2]["disposition"] == "hold" and fused[2]["damage_bin"] == "intact"


def test_b8_parser_and_stele_variant():
    ch, conf, clause = parse_b8_json_reply('{"clause":"施主陳國別駕","char":"陳","conf":0.95}')
    assert (ch, conf, clause) == ("陳", 0.95, "施主陳國別駕")
    assert normalize_stele_variant("𬼘𦘕𭐴") == "此画多"
