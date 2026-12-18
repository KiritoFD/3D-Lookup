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
        {"bbox": [0, 0, 100, 100], "damage_type": "intact", "observed_character": "天", "recovered_character": "天"},
        {"bbox": [100, 100, 200, 200], "damage_type": "missing", "observed_character": None, "recovered_character": "玄"},
        {"bbox": [200, 200, 300, 300], "damage_type": "missing", "observed_character": None, "recovered_character": None, "candidate_characters": ["宇", "宙"]},
    ]
    records = ledger_to_external_records(slots, (1000, 1000))
    assert len(records) == 2
    assert records[0].repair_status == "accepted"
    assert records[1].repair_status == "ambiguous_hold"
    merged = build_text_merge(records)
    assert merged == "<|box_start|>100,100,200,200,玄<|box_end|>"

    recovered_intact = ledger_to_external_records(
        [{"bbox": [0, 0, 10, 10], "damage_type": "intact", "observed_character": None, "recovered_character": "死"}],
        (1000, 1000),
    )
    assert len(recovered_intact) == 1
    assert recovered_intact[0].repair_status == "accepted"

    gated = ledger_to_external_records(
        [
            {"bbox": [0, 0, 10, 10], "damage_type": "partial", "observed_character": "天", "recovered_character": "天", "disposition": "submit"},
            {"bbox": [10, 10, 20, 20], "damage_type": "partial", "observed_character": "地", "recovered_character": "地", "disposition": "hold"},
            {"bbox": [20, 20, 30, 30], "damage_type": "erased", "observed_character": None, "recovered_character": "玄", "disposition": "blank"},
        ],
        (1000, 1000),
    )
    assert [r.repair_status for r in gated] == ["accepted", "ambiguous_hold", "skipped"]
    assert gated[1].recovered_character is None and gated[2].recovered_character is None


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
