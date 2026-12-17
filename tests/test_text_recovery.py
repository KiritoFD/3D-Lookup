from pathlib import Path

from benchmarks.text_recovery.corpus_builder import build_corpus, to_simplified
from benchmarks.text_recovery.retriever import BM25GramRetriever, parse_wildcard_query


def test_to_simplified_and_wildcard_parse():
    assert to_simplified("觀佛三昧海經") == "观佛三昧海经"
    parsed = parse_wildcard_query("天地玄黃宇宙□荒")
    assert parsed == ("天地玄黄宇宙", "荒", 1)
    parsed3 = parse_wildcard_query("天地玄黃□□□荒")
    assert parsed3 == ("天地玄黄", "荒", 3)


def test_build_corpus_and_wildcard_search(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "sutra1.txt").write_text(
        "觀佛三昧海經卷第九。爾時世尊告文殊師利法王子汝今在坐作此勸時地生蓮花縱廣正等滿一由旬。",
        encoding="utf-8",
    )
    out_dir = tmp_path / "corpus"
    meta = build_corpus(raw_dir, out_dir, holdout_ratio=0.0, chunk_size=128, overlap=32)
    assert meta["in_corpus_chunks"] >= 1

    ret = BM25GramRetriever(out_dir / "corpus_in.jsonl")
    hits = ret.search_text("告文殊□□法王子", top_k=3)
    assert len(hits) >= 1
    assert hits[0]["matched_fill"] == "師利"

    hits3 = ret.search_text("文殊□□□王子", top_k=3)
    assert len(hits3) >= 1
    assert hits3[0]["matched_fill"] == "師利法"
