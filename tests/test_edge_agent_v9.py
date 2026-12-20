"""Unit & real-rubbing regression tests for Edge Agent v9."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.stele_joint_eval.edge_agent_v8 import locate_grid_v8
from benchmarks.stele_joint_eval.edge_agent_v9 import (
    bridge_anchored_gaps_v9,
    clamp_uniform_glyph_boxes_v9,
    enforce_colophon_collinearity_v9,
    enforce_non_overlapping_cols,
    enforce_non_overlapping_vertical_boxes_v9,
    extract_json_tolerant,
    filter_terminal_extrapolation_v9,
    find_terminal_extrapolations_v9,
    reanchor_shifted_tail_alignment_v9,
    snap_title_boxes_to_ink_v9,
)

REPO = Path(__file__).resolve().parents[1]


def _count_overlaps(cells: list[dict]) -> int:
    by_row: dict[int, list[dict]] = {}
    for c in cells:
        by_row.setdefault(int(c["row"]), []).append(c)
    ov = 0
    for rc in by_row.values():
        rc.sort(key=lambda c: 0.5 * (c["bbox_px"][0] + c["bbox_px"][2]))
        for k in range(len(rc) - 1):
            if rc[k]["bbox_px"][2] > rc[k + 1]["bbox_px"][0]:
                ov += 1
    return ov


def test_non_overlapping_cols_real_fs159_fs138():
    for fn in ("FS_12_159_2.jpg", "FS_12_138_2.jpg"):
        p = REPO / "UniHIR" / "examples" / fn
        if not p.exists():
            continue
        g = locate_grid_v8(p, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
        assert _count_overlaps(g["cells"]) == 0, f"Overlap found on {fn}!"


def test_bridge_anchored_gaps_fs159_c27_and_50_synthetic():
    doc = "蓮華上。爾時文殊師利法王子。既已坐竟白佛言。世尊。我今自欲說於往昔本生因緣。唯願世尊加我威神。"
    # Exact reproduction of FS159 C27 R09..R17 break!
    raw_seq = [
        (9, "說", "说", 1.0, None),
        (10, "生", "生", 1.0, "submit_visual_text"),      # SW-hijacked! Should be 於!
        (11, "住", None, 0.0, "no_alignment"),
        (12, "安", None, 0.0, "no_alignment"),
        (13, "無", None, 0.0, "no_alignment"),
        (14, "上", None, 0.0, "no_alignment"),
        (15, "肉", "因", 0.5, "non_unique_alignment"),
        (16, "形", "缘", 0.5, "non_unique_alignment"),
        (17, "唯", "唯", 1.0, None),
    ]
    cells = []
    for r, vch, ach, sc, ev in raw_seq:
        cells.append({
            "cell_id": f"C27_R{r:02d}", "column": 27, "row": r,
            "visual_char": vch, "evidence_type": ev,
            "dgl_draft": {"damaged": True},
            "alignment": ({"character": ach, "doc_id": "guanfo287", "score": sc} if ach else None),
        })
    from benchmarks.stele_joint_eval.agent_v5_core import _sim
    bridged = bridge_anchored_gaps_v9(cells, doc, doc_id="guanfo287")
    got = "".join(c["alignment"]["character"] for c in cells)
    assert _sim(got) == _sim("說於往昔本生因緣唯")
    assert cells[1]["alignment"]["character"] == "於"  # fixed SW-hijack '生->於'!
    assert cells[6]["alignment"]["unique"] is True and cells[6]["evidence_type"] is None  # promoted non-unique '因'!
    assert cells[7]["alignment"]["unique"] is True and cells[7]["evidence_type"] is None  # promoted non-unique '緣'!
    assert len(bridged) == 7

    # 50-case synthetic SW-hijack stress test
    rng = random.Random(2026)
    base_sutra = "念佛故十方諸佛常立其前為說正法此人即為能生三世諸如來種何況具足念佛色身如來亦有無量法身十力無畏三昧解脫諸神通事如此妙處非汝凡夫所學境界但當深心起隨喜想起是想色當復繫念"
    ok_cases = 0
    for trial in range(50):
        st = rng.randint(0, len(base_sutra) - 22)
        seg = base_sutra[st:st + 17]
        gap_s = rng.randint(1, 7)
        gap_len = rng.randint(3, min(8, 15 - gap_s))
        cs = []
        for r in range(17):
            in_gap = (gap_s <= r < gap_s + gap_len)
            ch_gt = seg[r]
            if in_gap:
                vch = "□" if rng.random() < 0.5 else base_sutra[(st + r + 17) % len(base_sutra)]
                aln = None
            else:
                vch = ch_gt
                aln = {"character": ch_gt, "doc_id": "d1", "score": 1.0}
            cs.append({
                "cell_id": f"C05_R{r + 1:02d}", "column": 5, "row": r + 1,
                "visual_char": vch, "dgl_draft": {"damaged": in_gap}, "alignment": aln,
            })
        bridge_anchored_gaps_v9(cs, base_sutra, doc_id="d1")
        if "".join((c.get("alignment") or {}).get("character") or "." for c in cs) == seg:
            ok_cases += 1
    assert ok_cases >= 48, f"Expected >=48/50 bridged, got {ok_cases}/50"


def test_terminal_extrapolation_gate():
    cells = [
        {"cell_id": "C27_R01", "column": 27, "row": 1, "bbox_px": [10, 10, 50, 50], "visual_char": "佛", "alignment": {"character": "佛"}},
        {"cell_id": "C27_R02", "column": 27, "row": 2, "bbox_px": [10, 50, 50, 90], "visual_char": "", "alignment": {"character": "言"}},  # interior ext -> KEEP!
        {"cell_id": "C27_R03", "column": 27, "row": 3, "bbox_px": [10, 90, 50, 130], "visual_char": "尊", "alignment": {"character": "尊"}},
        {"cell_id": "C28_R01", "column": 28, "row": 1, "bbox_px": [60, 10, 100, 50], "visual_char": "神", "alignment": {"character": "神"}},
        {"cell_id": "C28_R02", "column": 28, "row": 2, "bbox_px": [60, 50, 100, 90], "visual_char": "", "alignment": {"character": "佛", "alignment_method": "boundary_extrapolate"}},
        {"cell_id": "C28_R03", "column": 28, "row": 3, "bbox_px": [60, 90, 100, 130], "visual_char": "", "alignment": {"character": "告", "alignment_method": "boundary_extrapolate"}},
    ]
    term = find_terminal_extrapolations_v9(cells, [1, 4, 5])
    assert term == [4, 5]  # C27_R02 MUST NOT be flagged as terminal!

    im = Image.new("RGB", (120, 160), (20, 20, 20))
    mats = {"outer_paper": np.zeros((160, 120), dtype=bool), "carved_ink": np.zeros((160, 120), dtype=bool)}
    stats = {"dark_thr": 50.0}
    kept, dropped = filter_terminal_extrapolation_v9(cells, [1, 4, 5], im, mats, stats)
    assert kept == [1]
    assert [d["cell_id"] for d in dropped] == ["C28_R02", "C28_R03"]
    assert cells[4]["alignment"] is None and cells[5]["alignment"] is None
    assert cells[1]["alignment"] is not None


def test_title_dp_snap_fs138_c01_er():
    p = REPO / "UniHIR" / "examples" / "FS_12_138_2.jpg"
    if not p.exists():
        return
    im = Image.open(p).convert("RGB")
    g = locate_grid_v8(p, elastic_x=True, elastic_y_strip=True, refine_col_tilt=True)
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    placed = [
        {"ch": "六", "cell_id": "C01_R10", "bbox_px": [1731, 555, 1787, 611]},
        {"ch": "二", "cell_id": "C01_R11", "bbox_px": [1732, 618, 1784, 670]},
    ]
    # Add gap by setting 六 above 二
    placed[0]["bbox_px"] = [1731, 555, 1787, 600]
    placed[1]["bbox_px"] = [1732, 628, 1784, 680]
    upd, adjs = snap_title_boxes_to_ink_v9(placed, gray, g["materials"], g["stats"])
    # '二' real carved ink sits around y~660..700 -> snapping must move it DOWN (or stay firmly on real ink!)
    assert upd[1]["bbox_px"][1] >= 628


def test_colophon_collinearity_and_box_clamp_and_json():
    placed = [
        {"ch": "施", "bbox_px": [71, 371, 121, 421]},
        {"ch": "主", "bbox_px": [71, 419, 121, 469]},
        {"ch": "陳", "bbox_px": [73, 475, 123, 525]},
        {"ch": "國", "bbox_px": [71, 535, 121, 585]},
        {"ch": "別", "bbox_px": [78, 583, 128, 633]},  # +7px outlier!
    ]
    enforce_colophon_collinearity_v9(placed, pitch_y=53.5, image_width=1836)
    xs = [p["bbox_px"][0] for p in placed]
    assert max(xs) - min(xs) <= 3, f"Colophon still misaligned: {xs}"

    slots = [{"bbox": [100, 100, 150, 163], "cell_bbox": [100, 100, 150, 163], "glyph_bbox": [100, 100, 150, 163], "evidence_type": "submit_visual_text"}]
    n = clamp_uniform_glyph_boxes_v9(slots, 54.0, (1800, 1000), max_h_ratio=1.04)
    assert n == 1 and (slots[0]["bbox"][3] - slots[0]["bbox"][1]) == 56

    parsed = extract_json_tolerant('{"groups":[{"text":"願世尊","start_row":1,"end_row":7')
    assert parsed is not None and parsed["groups"][0]["text"] == "願世尊"


def test_bridge_never_corrupts_clean_repeated_buddhist_text():
    # Regression guard for v9 Round-1 bug where repeated '威/儀/現/火/乳' got overwritten
    doc = "念佛故威儀現火乳供養定以念聞一切眾生威儀現火乳供養定以念"
    seg = "威儀現火乳供養"
    cells = [
        {
            "cell_id": f"C17_R{r + 1:02d}", "column": 17, "row": r + 1,
            "visual_char": ch, "dgl_draft": {"damaged": False},
            "alignment": {"character": ch, "doc_id": "d1", "score": 1.0, "unique": True},
        }
        for r, ch in enumerate(seg)
    ]
    bridged = bridge_anchored_gaps_v9(cells, doc, doc_id="d1")
    assert bridged == []
    assert "".join(c["alignment"]["character"] for c in cells) == seg


def test_vertical_non_overlap_and_shifted_tail_reanchor():
    # 1. C29 vertical 2-4px overlaps must split cleanly to 0 overlap
    placed = [
        {"ch": "施", "bbox_px": [34, 218, 86, 272]},
        {"ch": "主", "bbox_px": [33, 268, 85, 322]},
        {"ch": "陳", "bbox_px": [34, 318, 86, 372]},
        {"ch": "別", "bbox_px": [34, 434, 86, 488]},
        {"ch": "駕", "bbox_px": [34, 486, 86, 540]},
    ]
    fixed = enforce_non_overlapping_vertical_boxes_v9(placed)
    assert fixed == 3
    for i in range(len(placed) - 1):
        assert placed[i]["bbox_px"][3] <= placed[i + 1]["bbox_px"][1]

    # 2. FS159 C16 pattern: R16 unaligned ('理'), R17 empty visual with reconstructed '釋'
    cells = [
        {"cell_id": "C16_R15", "column": 16, "row": 15, "bbox_px": [10, 10, 60, 60], "visual_char": "哉", "alignment": {"character": "哉", "source_character": "哉"}},
        {"cell_id": "C16_R16", "column": 16, "row": 16, "bbox_px": [10, 60, 60, 110], "visual_char": "理", "alignment": None, "evidence_type": "no_alignment"},
        {"cell_id": "C16_R17", "column": 16, "row": 17, "bbox_px": [10, 110, 60, 160], "visual_char": None, "alignment": {"character": "釋", "source_character": "釋"}, "text_hypotheses": [{"character": "釋"}]},
    ]
    im = Image.new("RGB", (80, 180), (100, 100, 100))
    mats = {"outer_paper": np.zeros((180, 80), dtype=bool), "carved_ink": np.ones((180, 80), dtype=bool)}
    stats = {"dark_thr": 40.0}

    # If swap-invariant judge picks B (R17 holds char), NOTHING moves
    moved_b = reanchor_shifted_tail_alignment_v9(cells, im, mats, stats, vlm_swap_pick_fn=lambda *a: "B")
    assert moved_b == [] and cells[2]["alignment"]["character"] == "釋"

    # If swap-invariant judge picks A (R16 holds real carved '釋'), move it cleanly from R17 -> R16!
    moved_a = reanchor_shifted_tail_alignment_v9(cells, im, mats, stats, vlm_swap_pick_fn=lambda *a: "A")
    assert len(moved_a) == 1 and moved_a[0]["from"] == "C16_R17" and moved_a[0]["to"] == "C16_R16"
    assert cells[1]["alignment"]["character"] == "釋" and cells[1]["evidence_type"] is None
    assert cells[2]["alignment"] is None and cells[2]["evidence_type"] == "no_alignment"

    # If bottom slot actually has a visual char (e.g. FS138 C22_R17 '歡'), never touch it!
    cells2 = [
        {"cell_id": "C22_R16", "column": 22, "row": 16, "bbox_px": [10, 10, 60, 60], "visual_char": "歡", "alignment": {"character": "歡"}},
        {"cell_id": "C22_R17", "column": 22, "row": 17, "bbox_px": [10, 60, 60, 110], "visual_char": "歡", "alignment": None},
    ]
    assert reanchor_shifted_tail_alignment_v9(cells2, im, mats, stats, vlm_swap_pick_fn=lambda *a: "A") == []
