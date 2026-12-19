"""Controlled 3-stele x 2-edge-column x 5-strategy rollout for OOC slot-counted reasoning:
  - USER_IMG (C01, C29)
  - FS159    (C01, C29)
  - FS138    (C01, C29)
Strategies:
  - S1_blind_grid_ocr:          body grid, blind OCR
  - S2_slot_blind_ocr:          detected slot boxes + slot_count, blind OCR
  - S3_slot_doc_context:        S2 + doc_title + inferred real 卷第X + chars_into_juan
  - S4_slot_doc_history_3tier:  S3 + epigraphic/historical reasoning + 3-tier tags + Top-K
  - S5_two_stage_verify:        S4 + independent second-stage verification
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.edge_ooc_reasoner import (  # noqa: E402
    build_edge_prompt,
    build_verify_prompt,
    detect_edge_segments_and_slots,
    infer_doc_juan_context,
    render_slot_annotated_strip,
)
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import chat_json  # noqa: E402

STRATEGIES = (
    "S1_blind_grid_ocr",
    "S2_slot_blind_ocr",
    "S3_slot_doc_context",
    "S4_slot_doc_history_3tier",
)


def _body_pitch_y(cells: list[dict[str, Any]]) -> float:
    hs = [c["bbox_px"][3] - c["bbox_px"][1] for c in cells if c.get("bbox_px")]
    return float(np.median(hs)) if hs else 56.0


def _anchor_offset(cells: list[dict[str, Any]], doc_id: str) -> int:
    for c in cells:
        hyps = [h for h in (c.get("text_hypotheses") or []) if h.get("document_id") == doc_id and h.get("rank", 0) == 0]
        if hyps and int(hyps[0].get("document_offset", -1)) >= 0:
            return int(hyps[0]["document_offset"])
    return 0


def _format_seq(slots: list[dict[str, Any]] | None) -> str:
    if not slots:
        return ""
    out = []
    for s in slots:
        ch = s.get("char")
        if ch and str(ch).lower() != "null":
            out.append(str(ch).strip())
        else:
            out.append("□")
    return "".join(out)


def _tier_counts(slots: list[dict[str, Any]] | None) -> dict[str, int]:
    cnt: dict[str, int] = {}
    for s in slots or []:
        t = str(s.get("tier") or "untagged")
        cnt[t] = cnt.get(t, 0) + 1
    return cnt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunks", default="/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl")
    ap.add_argument("--out-dir", default="/root/Test/results/user_infer_gpu3_20261219/edge_ooc_rollout")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strips_dir = out_dir / "strips"
    strips_dir.mkdir(exist_ok=True)

    targets = [
        {
            "name": "USER_IMG",
            "image": "/root/Test/results/user_infer_gpu3_20261219/input.png",
            "ledger": "/root/Test/results/user_infer_gpu3_20261219/agent_v5_ooc/ledger.json",
            "dgl_mask": "/root/Test/results/user_infer_gpu3_20261219/dgl_draft/dgl_mask.png",
            "cols": [1, 29],
        },
        {
            "name": "FS159",
            "image": "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
            "ledger": "/root/Test/results/full_pipeline_16h/agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json",
            "dgl_mask": "/root/Test/results/dgl_draft_fs159_20261218/dgl_mask.png",
            "cols": [1, 29],
        },
        {
            "name": "FS138",
            "image": "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
            "ledger": "/root/Test/results/full_pipeline_16h/agent_rollouts/wave2_holdout/fs138_U2_dgl_full/ledger.json",
            "dgl_mask": "/root/Test/results/full_pipeline_16h/holdout/dgl_FS138/dgl_mask.png",
            "cols": [1, 29],
        },
    ]

    doc_cache: dict[str, dict[str, Any]] = {}
    t_all = time.perf_counter()
    prepared: list[dict[str, Any]] = []

    for t in targets:
        img = Image.open(t["image"]).convert("RGB")
        led = json.loads(Path(t["ledger"]).read_text(encoding="utf-8"))
        cells = led["cells"]
        dgl = np.asarray(Image.open(t["dgl_mask"]).convert("L")) if Path(t["dgl_mask"]).exists() else None
        pitch_y = _body_pitch_y(cells)
        al = [i for i, c in enumerate(cells) if (c.get("alignment") or {}).get("character")]
        doc_id = (cells[al[0]].get("alignment") or {}).get("document_id") if al else "guanfo287"
        anc_off = _anchor_offset(cells, doc_id)
        juan_ctx = infer_doc_juan_context(Path(args.chunks), doc_id, anc_off, doc_cache=doc_cache)
        print(f"[prep] {t['name']}: doc={doc_id} juan={juan_ctx['juan_full']} chars_into_juan={juan_ctx['chars_into_juan']} pitch_y={pitch_y:.1f}", flush=True)

        for col in t["cols"]:
            col_cells = [c for c in cells if int(c["column"]) == col]
            seg_info = detect_edge_segments_and_slots(img, col_cells, body_pitch_y=pitch_y, dgl_mask=dgl)
            strip_boxed = render_slot_annotated_strip(img, seg_info, show_boxes=True, upscale=2)
            strip_plain = render_slot_annotated_strip(img, seg_info, show_boxes=False, upscale=2)
            strip_boxed.save(strips_dir / f"{t['name']}_C{col:02d}_slots.png")
            strip_plain.save(strips_dir / f"{t['name']}_C{col:02d}_plain.png")
            print(
                f"       C{col:02d}: small={seg_info['is_small_font']} est_pitch={seg_info['estimated_pitch_y']:.1f} "
                f"segs={[(s['segment_id'], s['slot_count'], s['slot_count_range']) for s in seg_info['segments']]}",
                flush=True,
            )
            prepared.append({
                "stele": t["name"],
                "col": col,
                "key": f"{t['name']}_C{col:02d}",
                "seg_info": seg_info,
                "juan_ctx": juan_ctx,
                "strip_boxed": strip_boxed,
                "strip_plain": strip_plain,
            })

    # Run S1-S4 in parallel across GPU2 4 slots.
    tasks = []
    for p in prepared:
        for strat in STRATEGIES:
            tasks.append((p, strat))

    results: dict[str, dict[str, Any]] = {p["key"]: {"seg_info": p["seg_info"], "juan_ctx": p["juan_ctx"], "strategies": {}} for p in prepared}

    def _run_one(p: dict[str, Any], strat: str) -> tuple[str, str, dict[str, Any]]:
        t0 = time.perf_counter()
        prompt = build_edge_prompt(strat, p["seg_info"], p["juan_ctx"])
        strip = p["strip_plain"] if strat == "S1_blind_grid_ocr" else p["strip_boxed"]
        res = chat_json(args.endpoint, args.model, prompt, strip, max_tokens=1600)
        wall = round(time.perf_counter() - t0, 2)
        slots = res.get("slots") if isinstance(res, dict) else []
        if not isinstance(slots, list):
            slots = []
        return p["key"], strat, {
            "wall_s": wall,
            "column_role": res.get("column_role") if isinstance(res, dict) else None,
            "slots": slots,
            "seq": _format_seq(slots),
            "tier_counts": _tier_counts(slots) if strat.startswith("S4") else None,
            "raw_ok": isinstance(res, dict) and bool(slots),
        }

    print(f"[rollout] running {len(tasks)} S1-S4 calls (workers={args.workers})...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one, p, strat) for p, strat in tasks]
        for fut in as_completed(futs):
            key, strat, rec = fut.result()
            results[key]["strategies"][strat] = rec
            print(f"  DONE {key:12s} {strat:26s} wall={rec['wall_s']:5.2f}s seq={rec['seq']}", flush=True)

    # Run S5 two-stage verification on top of S4 proposals!
    print(f"[rollout] running {len(prepared)} S5 verification calls...", flush=True)
    def _run_verify(p: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        t0 = time.perf_counter()
        s4_slots = results[p["key"]]["strategies"].get("S4_slot_doc_history_3tier", {}).get("slots") or []
        prompt = build_verify_prompt(p["seg_info"], s4_slots, p["juan_ctx"])
        res = chat_json(args.endpoint, args.model, prompt, p["strip_boxed"], max_tokens=1600)
        wall = round(time.perf_counter() - t0, 2)
        slots = res.get("slots") if isinstance(res, dict) else []
        if not isinstance(slots, list):
            slots = []
        changed = [s.get("slot_id") for s in slots if s.get("changed")]
        return p["key"], {
            "wall_s": wall,
            "slots": slots,
            "seq": _format_seq(slots),
            "tier_counts": _tier_counts(slots),
            "changed_slots": changed,
            "raw_ok": isinstance(res, dict) and bool(slots),
        }

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_verify, p) for p in prepared]
        for fut in as_completed(futs):
            key, rec = fut.result()
            results[key]["strategies"]["S5_two_stage_verify"] = rec
            print(f"  DONE {key:12s} {'S5_two_stage_verify':26s} wall={rec['wall_s']:5.2f}s changed={rec['changed_slots']} seq={rec['seq']}", flush=True)

    payload = {
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "n_columns": len(prepared),
        "strategies": [*STRATEGIES, "S5_two_stage_verify"],
        "results": results,
    }
    (out_dir / "rollout_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[rollout] ALL DONE total_wall={payload['total_wall_s']}s saved to {out_dir / 'rollout_results.json'}", flush=True)


if __name__ == "__main__":
    main()
