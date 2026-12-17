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
