"""Track B (B0-B4): Retrieval ablation over Track A ledgers and oracle upper bound."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever
from benchmarks.stele_joint_eval.run_visual_eval import _build_query_from_ledger
from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


def _eval_ledger_retrieval(retriever: JointRetriever, data_dir: Path, ledger_dir: Path, ledger_arm: str, steles: list[str]) -> dict:
    t0 = time.perf_counter()
    total_dmg = 0
    r5_hits = 0
    unique_total = 0
    unique_ok = 0
    s3_ok = 0
    s3_tot = 0

    for sid in steles:
        gt = json.loads((data_dir / "private_gt" / sid / "gt.json").read_text(encoding="utf-8"))
        cat = gt["category"]
        if ledger_arm == "ORACLE":
            ordered = [{"slot_id": s["slot_id"], "observed_character": s["gt_char"] if s["damage_type"] == "intact" else None} for s in gt["slots"]]
        else:
            l_path = ledger_dir / f"{sid}_{ledger_arm}.json"
            if not l_path.is_file():
                continue
            ordered = json.loads(l_path.read_text(encoding="utf-8"))["slots"]

        for idx, g in enumerate(gt["slots"]):
            if g["damage_type"] == "intact":
                continue
            total_dmg += 1
            q_str = _build_query_from_ledger(ordered, idx)
            ret = retriever.search_with_status(q_str, top_k=5)
            hit_doc = any(h["doc_id"] == gt["doc_id"] or h["title"] == gt["title"] for h in ret["hits"])
            r5_hits += int(hit_doc)
            gt_ch = to_simplified(compact(g["gt_char"]))[:1]
            if ret["status"] == "unique" and ret["unique_answer"]:
                unique_total += 1
                if to_simplified(compact(ret["unique_answer"]))[:1] == gt_ch:
                    unique_ok += 1
            if cat == "S3":
                s3_tot += 1
                if ret["unique_answer"] and to_simplified(compact(ret["unique_answer"]))[:1] == gt_ch:
                    s3_ok += 1

    return {
        "ledger_arm": ledger_arm,
        "damaged_slots": total_dmg,
        "recall@5": round(r5_hits / max(1, total_dmg), 4),
        "unique_precision": round(unique_ok / max(1, unique_total), 4),
        "unique_count": unique_total,
        "s3_recovery_acc": round(s3_ok / max(1, s3_tot), 4) if s3_tot else None,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--ledger-dir", required=True)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--core-only", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if args.core_only:
        manifest = [m for m in manifest if m["is_core"]]
    steles = [m["stele_id"] for m in manifest]

    retriever = JointRetriever(Path(args.chunks))
    out_rows = []
    for name, l_arm in [("B1_col", "A1"), ("B2_2d_lookup", "A2"), ("B3_2d3d_lookup", "A4"), ("B4_oracle_ctx", "ORACLE")]:
        res = _eval_ledger_retrieval(retriever, data_dir, Path(args.ledger_dir), l_arm, steles)
        res["arm"] = name
        out_rows.append(res)
        print(f"[track-b] {json.dumps(res, ensure_ascii=False)}", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
