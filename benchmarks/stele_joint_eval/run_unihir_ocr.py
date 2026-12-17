"""Evaluate UniHIR understanding branch (pure 2D OCR, no retrieval) on core steles."""

from __future__ import annotations

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import sys
import time

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "UniHIR") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "UniHIR"))

from benchmarks.text_recovery.corpus_builder import to_simplified
from stele3d.retrieval import compact


OCR_PROMPT = (
    "请按竖排从右到左、从上到下的顺序识读图中的全部碑刻文字，"
    "只输出识别到的汉字，看不清或缺失的字用□代替，不要输出其他解释。"
)


def align_ocr_to_slots(pred_raw: str, gt_slots: list[dict]) -> dict[int, dict]:
    """Align predicted character stream (preserving □) to GT slot sequence."""
    # Keep CJK chars and □
    pred_seq = [
        to_simplified(ch)[0] if ch != "□" else "□"
        for ch in pred_raw
        if ch == "□" or "\u4e00" <= ch <= "\u9fff"
    ]
    gt_seq = [to_simplified(s["gt_char"])[0] for s in gt_slots]

    sm = SequenceMatcher(None, gt_seq, pred_seq, autojunk=False)
    slot_chars: dict[int, str | None] = {s["slot_id"]: None for s in gt_slots}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                sid = gt_slots[i1 + k]["slot_id"]
                slot_chars[sid] = pred_seq[j1 + k]
        elif tag == "replace":
            n = min(i2 - i1, j2 - j1)
            for k in range(n):
                sid = gt_slots[i1 + k]["slot_id"]
                ch = pred_seq[j1 + k]
                slot_chars[sid] = None if ch == "□" else ch

    return {
        sid: {
            "slot_id": sid,
            "observed_character": ch,
            "recovered_character": ch,
            "damage_type": "unknown",
        }
        for sid, ch in slot_chars.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default=str(REPO_ROOT / "UniHIR" / "UniHIR"))
    parser.add_argument("--residency", default="expert", choices=["expert", "legacy"])
    parser.add_argument("--core-only", action="store_true")
    args = parser.parse_args()

    from benchmarks.stele_joint_eval.run_visual_eval import score_stele
    from utils import UniHIRInferencer, load_model  # noqa: E402

    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if args.core_only:
        manifest = [m for m in manifest if m.get("is_core")]

    model, tok, vae, vt, vtg, vitt, ntid = load_model(args.model_path, residency=args.residency)
    inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)

    t_all = time.perf_counter()
    rows_out = []
    raw_logs = []
    for m in manifest:
        sid = m["stele_id"]
        cat = m["category"]
        img = Image.open(data_dir / "public" / sid / "ortho_2d.png").convert("RGB")
        gt = json.loads((data_dir / "private_gt" / sid / "gt.json").read_text(encoding="utf-8"))

        t0 = time.perf_counter()
        raw_text = inf.caption_only(img, OCR_PROMPT, max_length=256)
        sec = round(time.perf_counter() - t0, 2)

        pred_slots = align_ocr_to_slots(raw_text, gt["slots"])
        sc = score_stele(cat, gt["slots"], pred_slots)
        sc["stele_id"] = sid
        sc["category"] = cat
        sc["seconds"] = sec
        rows_out.append(sc)
        raw_logs.append({"stele_id": sid, "seconds": sec, "gt": gt["passage"], "raw_pred": raw_text})
        print(f"[unihir-v0] {sid} ({sec}s): intact={sc['intact_ok']}/{sc['intact_n']} dmg={sc['damaged_obs_ok']}/{sc['damaged_n']}", flush=True)

    wall = round(time.perf_counter() - t_all, 2)
    by_cat = defaultdict(list)
    for r in rows_out:
        by_cat[r["category"]].append(r)
        by_cat["ALL"].append(r)

    summary = {"arm": "V0_unihir_und", "model": "UniHIR-und", "steles": len(rows_out), "wall_seconds": wall}
    for ck, items in sorted(by_cat.items()):
        in_n = sum(x["intact_n"] for x in items)
        dm_n = sum(x["damaged_n"] for x in items)
        summary[ck] = {
            "intact_acc": round(sum(x["intact_ok"] for x in items) / max(1, in_n), 4),
            "damaged_obs_acc": round(sum(x["damaged_obs_ok"] for x in items) / max(1, dm_n), 4) if dm_n else None,
            "damaged_rec_acc": round(sum(x["damaged_rec_ok"] for x in items) / max(1, dm_n), 4) if dm_n else None,
            "damage_type_acc": None,
            "s5_false_certain": sum(x["false_certain_s5"] for x in items),
        }

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "visual_summary.json").write_text(json.dumps([summary], ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "unihir_ocr_logs.json").write_text(json.dumps(raw_logs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[unihir-v0] SUMMARY: {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
