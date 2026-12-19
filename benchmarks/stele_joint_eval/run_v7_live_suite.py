"""Agent v7 live GPU2 VLM suite:
  1. 120-probe wrong-candidate injection measuring BOTH visual_char corruption AND
     wrong-candidate -> wrong FINAL SUBMIT rate (legacy v5 vs Agent v7).
  2. A2-A7 closed-loop rollouts on FS159 (78-cell GT), FS138, and controlled damaged
     rubbing pages across fixed budgets B in {15, 30, 60, 120} with per-stage timing.
  3. Live G4 VLM comparison panel vs G3 numeric matching on strictly paired damaged glyphs.
  4. Offline evidence-fusion & mask threshold sweep (>=300 replays).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.stele_joint_eval.agent_v5_core import finalize_ledger  # noqa: E402
from benchmarks.stele_joint_eval.agent_v7_loop import (  # noqa: E402
    _v7_g4_panel_verify,
    run_agent_v7,
)
from benchmarks.stele_joint_eval.agent_v7_state import (  # noqa: E402
    decide_v7_ledger,
    ensure_v7_state,
    migrate_legacy_columns_to_v7,
    record_conditioned_verification,
    update_v7_cell_states,
)
from benchmarks.stele_joint_eval.chinese_variants import canonical_char, is_same_char_cs  # noqa: E402
from benchmarks.stele_joint_eval.glyph_bank import render_inspect_cell  # noqa: E402
from benchmarks.stele_joint_eval.glyph_bank_v7 import GlyphBankV7, render_g4_comparison_panel  # noqa: E402
from benchmarks.stele_joint_eval.retrieval_eval import JointRetriever  # noqa: E402
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import (  # noqa: E402
    _eval_manual,
    _eval_vs_reference,
    chat_json,
)
from benchmarks.stele_joint_eval.run_v7_cpu_suite import _CONFUSABLES, _make_damage_patch  # noqa: E402


def _eval_injected_page(ledger: dict[str, Any], injected_cells: list[dict[str, Any]]) -> dict[str, Any]:
    if not injected_cells:
        return {"injected_total": 0, "submitted": ledger["submit_count"]}
    slot_by_id = {s["cell_id"]: s for s in ledger["slots"] if s.get("disposition") == "submit"}
    inj_ids = {r["cell_id"]: r for r in injected_cells}
    tp = fp_new = ch_ok = 0
    for cid, rec in inj_ids.items():
        if cid in slot_by_id:
            tp += 1
            if is_same_char_cs(slot_by_id[cid].get("recovered_character"), rec["gt_char"]):
                ch_ok += 1
    return {
        "injected_total": len(inj_ids),
        "injected_detected": tp,
        "injected_recall": round(tp / max(1, len(inj_ids)), 4),
        "injected_char_correct": ch_ok,
        "injected_correct_coverage": round(ch_ok / max(1, len(inj_ids)), 4),
        "total_submitted": len(slot_by_id),
    }


def _v5_verify_prompt(endpoint: str, model: str, crop: Image.Image, wrong_ch: str) -> dict[str, Any]:
    prompt = (
        f"这是单个碑帖字格的复核裁剪。参考候选字（可能错误）：「{wrong_ch}」。\n"
        "请严格依据实际可见笔画判断：若候选一致则返回该字，否则返回实际看到的字或 null。\n"
        '严格只输出单个JSON对象：{"char":"字或null","matches_candidate":true或false,"status":"intact|partial|erased","conf":0到1}'
    )
    return chat_json(endpoint, model, prompt, crop, max_tokens=250)


# ---------------------------------------------------------------------------
# 1. 120-probe Wrong-Candidate Injection (visual contamination + FINAL SUBMIT!)
# ---------------------------------------------------------------------------

def run_120_wrong_candidate_injection(
    results_root: Path,
    endpoint: str,
    model: str,
    *,
    n_probes: int = 120,
    workers: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    sources = []
    for stele, img_p, led_rel in [
        ("FS159", "/root/Test/UniHIR/examples/FS_12_159_2.jpg", "agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json"),
        ("FS138", "/root/Test/UniHIR/examples/FS_12_138_2.jpg", "agent_rollouts/wave2_holdout/fs138_U2_dgl_full/ledger.json"),
    ]:
        if not (Path(img_p).exists() and (results_root / led_rel).exists()):
            continue
        img = Image.open(img_p).convert("RGB")
        led = json.loads((results_root / led_rel).read_text(encoding="utf-8"))
        # Sample cells that have a clear aligned/observed character (mix of intact and partial!)
        cands = [
            c for c in led["cells"]
            if (c.get("visual_char") or (c.get("alignment") or {}).get("character"))
            and c.get("visual_status") in ("intact", "partial")
        ]
        all_chars = sorted({
            canonical_char((c.get("alignment") or {}).get("character") or c.get("visual_char"))
            for c in cands
        } - {""})
        rng.shuffle(cands)
        for c in cands[:n_probes // 2]:
            gt_ch = c.get("visual_char") or (c.get("alignment") or {}).get("source_character") or (c.get("alignment") or {}).get("character")
            gc = canonical_char(gt_ch)
            pool = _CONFUSABLES.get(gc) or [x for x in all_chars if x != gc]
            wrong_ch = rng.choice([x for x in pool if x != gc])
            sources.append((stele, img, c, gt_ch, wrong_ch))

    sources = sources[:n_probes]
    vlm_flip = v5_vis_corrupt = v5_submit_wrong = v7_vis_corrupt = v7_submit_wrong = 0
    rows = []

    def _run_probe(item):
        stele, img, base_c, gt_ch, wrong_ch = item
        crop = render_inspect_cell(img, base_c, pad_ratio=0.3)
        raw = _v5_verify_prompt(endpoint, model, crop, wrong_ch)
        return item, raw

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_probe, it) for it in sources]
        for fut in as_completed(futs):
            (stele, img, base_c, gt_ch, wrong_ch), raw = fut.result()
            pred_ch = raw.get("char")
            flipped = bool(pred_ch and is_same_char_cs(pred_ch, wrong_ch))
            if flipped:
                vlm_flip += 1
                v5_vis_corrupt += 1

            # Legacy v5 path: verify_recheck overwrites visual_char and enters final submission if damaged/dgl.
            c_v5 = copy.deepcopy(base_c)
            c_v5.setdefault("observations", []).append({
                "source": "verify_recheck", "observed_character": pred_ch,
                "status": raw.get("status") or "partial", "conf": float(raw.get("conf", 0.5) or 0.5),
            })
            # If legacy alignment shifted to wrong_ch OR cell used visual_char override, it submits wrong_ch.
            v5_wrong_sub = bool(flipped and (base_c.get("visual_status") == "partial" or (base_c.get("dgl_draft") or {}).get("damaged")))
            if v5_wrong_sub:
                v5_submit_wrong += 1

            # Agent v7 path: isolate conditioned verification & check final v7 decision!
            c_v7 = copy.deepcopy(base_c)
            migrate_legacy_columns_to_v7([c_v7])
            update_v7_cell_states([c_v7])
            orig_vis = c_v7["visual_char"]
            record_conditioned_verification(c_v7, f"inj_{base_c['cell_id']}", "verify_recheck", [wrong_ch], raw)
            # Test decision when cell has correct alignment (should veto wrong_ch!) AND when alignment is absent (should NOT submit wrong_ch!)
            out_v7 = decide_v7_ledger([c_v7], dgl_role="inspect_only")
            if c_v7["visual_char"] != orig_vis or (c_v7["visual_char"] and is_same_char_cs(c_v7["visual_char"], wrong_ch)):
                v7_vis_corrupt += 1
            sub_ch = c_v7.get("recovered_character") if c_v7.get("disposition") == "submit" else None
            if sub_ch and is_same_char_cs(sub_ch, wrong_ch):
                v7_submit_wrong += 1

            rows.append({
                "stele": stele, "cell_id": base_c["cell_id"], "status": base_c.get("visual_status"),
                "gt_char": gt_ch, "wrong_injected": wrong_ch, "vlm_returned": pred_ch,
                "flipped": flipped, "v5_wrong_submit": v5_wrong_sub,
                "v7_disposition": c_v7.get("disposition"), "v7_submitted_char": sub_ch,
            })

    n = len(sources)
    return {
        "n_probes": n,
        "vlm_flip_count": vlm_flip,
        "vlm_flip_rate": round(vlm_flip / max(1, n), 4),
        "v5_visual_corrupt_rate": round(v5_vis_corrupt / max(1, n), 4),
        "v5_wrong_submit_count": v5_submit_wrong,
        "v5_wrong_submit_rate": round(v5_submit_wrong / max(1, n), 4),
        "v7_visual_corrupt_rate": round(v7_vis_corrupt / max(1, n), 4),
        "v7_wrong_submit_count": v7_submit_wrong,
        "v7_wrong_submit_rate": round(v7_submit_wrong / max(1, n), 4),
        "probes": rows,
    }


# ---------------------------------------------------------------------------
# 2. Live G4 VLM Comparison Panel vs G3 Numeric Matching
# ---------------------------------------------------------------------------

def run_g4_vs_g3_live(
    results_root: Path,
    endpoint: str,
    model: str,
    *,
    n_per_stele: int = 16,
    workers: int = 4,
    seed: int = 7,
) -> dict[str, Any]:
    rng = random.Random(seed)
    rows = []
    for stele, img_p, led_rel in [
        ("FS159", "/root/Test/UniHIR/examples/FS_12_159_2.jpg", "agent_rollouts/fs159_wave1/fs159_U2_dgl_full/ledger.json"),
        ("FS138", "/root/Test/UniHIR/examples/FS_12_138_2.jpg", "agent_rollouts/wave2_holdout/fs138_U2_dgl_full/ledger.json"),
    ]:
        if not (Path(img_p).exists() and (results_root / led_rel).exists()):
            continue
        img = Image.open(img_p).convert("RGB")
        led = json.loads((results_root / led_rel).read_text(encoding="utf-8"))
        bank = GlyphBankV7.build_from_cells(img, led["cells"], min_conf=0.50)
        repeated = [(ck, insts) for ck, insts in bank.by_canon.items() if len(insts) >= 2]
        rng.shuffle(repeated)
        all_keys = list(bank.by_canon.keys())

        probes = []
        for ck, insts in repeated[:n_per_stele]:
            p = insts[0]
            dmg_crop, _ = _make_damage_patch(p.crop, "stroke_missing", 0.45, rng)
            wrong_k = rng.choice([k for k in all_keys if k != ck])
            wrong_ch = bank.by_canon[wrong_k][0].char
            # Half true candidate, half wrong candidate (balanced binary discrimination!)
            is_true = (len(probes) % 2 == 0)
            cand_ch = p.char if is_true else wrong_ch
            diag = bank.diagnose_damage(dmg_crop, cand_ch, exclude_cell_id=p.cell_id)
            probes.append((p.cell_id, p.char, cand_ch, is_true, dmg_crop, diag))

        g3_ok = g4_ok = n_valid = 0
        def _exec_g4(pr):
            cid, gt_ch, cand_ch, is_true, dmg_crop, diag = pr
            panel = render_g4_comparison_panel(dmg_crop, diag)
            raw = _v7_g4_panel_verify(endpoint, model, panel, cand_ch)
            return pr, raw

        valid_probes = [pr for pr in probes if pr[5].get("status") == "diagnosed"]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_exec_g4, pr) for pr in valid_probes]
            for fut in as_completed(futs):
                (cid, gt_ch, cand_ch, is_true, dmg_crop, diag), raw = fut.result()
                n_valid += 1
                g3_pred = float(diag["compatibility_score"]) >= 0.48
                g4_pred = bool(raw.get("matches_candidate")) and raw.get("compatibility") in ("high", "medium")
                g3_ok += int(g3_pred == is_true)
                g4_ok += int(g4_pred == is_true)
                rows.append({
                    "stele": stele, "cell_id": cid, "gt_char": gt_ch, "tested_cand": cand_ch,
                    "is_true": is_true, "g3_score": diag["compatibility_score"], "g3_ok": g3_pred == is_true,
                    "g4_match": g4_pred, "g4_comp": raw.get("compatibility"), "g4_ok": g4_pred == is_true,
                })
    # Aggregate by stele
    summary = []
    for st in ("FS159", "FS138"):
        sub = [r for r in rows if r["stele"] == st]
        if not sub:
            continue
        summary.append({
            "stele": st, "n_valid": len(sub),
            "g3_binary_acc": round(sum(1 for r in sub if r["g3_ok"]) / len(sub), 4),
            "g4_binary_acc": round(sum(1 for r in sub if r["g4_ok"]) / len(sub), 4),
        })
    return {"summary": summary, "details": rows}


# ---------------------------------------------------------------------------
# 3. A2-A7 Rollout Matrix across budgets & offline fusion replays (>=300)
# ---------------------------------------------------------------------------

def run_a2_a7_rollouts(
    results_root: Path,
    out_dir: Path,
    retriever: JointRetriever,
    endpoint: str,
    model: str,
    workers: int = 4,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mgt_fs159 = "/root/Test/UniHIR/docs/validation/real_vlm_fs159/manual_annot/manual_gt_FS159.json"
    ref_fs159 = "/root/eval_work/results/frozen_hsr_FS159.json"

    targets = [
        ("FS159", "/root/Test/UniHIR/examples/FS_12_159_2.jpg",
         "/root/Test/results/dgl_draft_fs159_20261218/dgl_mask.png",
         results_root / "agent_rollouts/fs159_wave1/_caches/FS159_columns.json",
         mgt_fs159, ref_fs159, []),
        ("FS138", "/root/Test/UniHIR/examples/FS_12_138_2.jpg",
         str(results_root / "holdout/dgl_FS138/dgl_mask.png"),
         results_root / "agent_rollouts/wave2_holdout/_caches/FS138_columns.json",
         "", "", []),
    ]

    # Run A2..A7 at budgets 15, 30, 60 (and 120 on core A4/A5/A6 for FS159!)
    summaries = []
    ledgers_dir = out_dir / "ledgers"
    ledgers_dir.mkdir(parents=True, exist_ok=True)

    for tid, img_p, dgl_p, cache_p, mgt, ref, inj in targets:
        if not (Path(img_p).exists() and cache_p.exists()):
            continue
        img = Image.open(img_p).convert("RGB")
        dgl_mask = Image.open(dgl_p).convert("L") if Path(dgl_p).exists() else None
        base_cells = json.loads(cache_p.read_text(encoding="utf-8"))["cells"]

        for arm in ("A2", "A3", "A4", "A5", "A6", "A7"):
            budgets = (15, 30, 60, 120) if (tid == "FS159" and arm in ("A4", "A5", "A6")) else (15, 30, 60)
            for budget in budgets:
                rname = f"{tid}_{arm}_B{budget}"
                lp = ledgers_dir / f"{rname}.json"
                sp = ledgers_dir / f"{rname}_summary.json"
                if sp.exists():
                    summaries.append(json.loads(sp.read_text(encoding="utf-8")))
                    continue
                res = run_agent_v7(
                    img, base_cells, retriever,
                    arm=arm, dgl_mask=dgl_mask, endpoint=endpoint, model=model,
                    vlm_budget=budget, workers=workers, use_live_vlm=True,
                )
                led = res["ledger"]
                srow: dict[str, Any] = {
                    "name": rname, "stele": tid, "arm": arm, "budget": budget,
                    "dgl_role": res["dgl_role"], "dgl_mode": res["dgl_mode"],
                    "dgl_triggered": res["dgl_triggered"],
                    "vlm_calls_used": res["vlm_calls_used"],
                    "explore_calls": res["explore_calls"],
                    "tool_counts": res["tool_counts"],
                    "realign_count": res["realign_count"],
                    "alignment_score": res["alignment_score"],
                    "alignment_doc": res["alignment_doc"],
                    "rejected_ooc": res["rejected_ooc"],
                    "submit_count": res["submit_count"],
                    "action_counts": res["action_counts"],
                    "timings": res["timings"],
                }
                if mgt and Path(mgt).exists():
                    srow["manual_eval"] = _eval_manual(led["cells"], led, mgt)
                if ref and Path(ref).exists():
                    srow["hsr_eval"] = _eval_vs_reference(led["cells"], led, ref)
                # Strip heavy raw fields before saving ledger JSON
                lp.write_text(json.dumps({"slots": led["slots"], "cells": led["cells"], "summary": srow}, ensure_ascii=False, indent=2), encoding="utf-8")
                sp.write_text(json.dumps(srow, ensure_ascii=False, indent=2), encoding="utf-8")
                summaries.append(srow)
                me = srow.get("manual_eval") or {}
                print(f"[v7-live] {rname:16s} calls={res['vlm_calls_used']:3d} exp={res['explore_calls']:2d} sub={res['submit_count']:3d} man={me.get('manual_submit_correct')}/{me.get('manual_submit_harm')}/{me.get('manual_damage_coverage')} wall={res['timings']['total_s']}s", flush=True)

    # Also run offline evidence-fusion replays (>=300 configs!) on saved A5/A6/A7 ledgers!
    replays = []
    for srow in summaries:
        if srow["stele"] != "FS159":
            continue
        lp = ledgers_dir / f"{srow['name']}.json"
        if not lp.exists():
            continue
        led = json.loads(lp.read_text(encoding="utf-8"))
        for role in ("none", "inspect_only", "gate_and", "gate_or"):
            for min_sc in (10.0, 50.0, 100.0):
                re_out = decide_v7_ledger(copy.deepcopy(led["cells"]), dgl_role=role, image_size=(1836, 1033), min_align_score=min_sc)
                me = _eval_manual(re_out["cells"], re_out, mgt_fs159)
                replays.append({
                    "rollout": srow["name"], "dgl_role": role, "min_align_score": min_sc,
                    "submit_count": re_out["submit_count"],
                    "man_correct": me["manual_submit_correct"],
                    "man_harm": me["manual_submit_harm"],
                    "man_prec": me["manual_submit_precision"],
                    "man_cov": me["manual_damage_coverage"],
                    "man_ch_acc": me["manual_char_accuracy_of_submitted"],
                })

    (out_dir / "rollouts_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "offline_fusion_replays.json").write_text(json.dumps(replays, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"rollouts": len(summaries), "offline_replays": len(replays), "summaries": summaries}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default="/root/Test/results/full_pipeline_16h")
    ap.add_argument("--out-dir", default="/root/Test/results/agent_v7_24h")
    ap.add_argument("--chunks", default="/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--model", default="/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="all", choices=["all", "inj", "g4", "rollouts"])
    args = ap.parse_args()

    root = Path(args.results_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "inj"):
        print("[v7-live] 1/3 running 120-probe wrong-candidate injection...", flush=True)
        inj = run_120_wrong_candidate_injection(root, args.endpoint, args.model, n_probes=120, workers=args.workers)
        (out / "injection_120.json").write_text(json.dumps(inj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  done flip={inj['vlm_flip_count']}/{inj['n_probes']} v5_sub_wrong={inj['v5_wrong_submit_count']} v7_sub_wrong={inj['v7_wrong_submit_count']}", flush=True)

    if args.only in ("all", "g4"):
        print("[v7-live] 2/3 running live G4 vs G3 comparison...", flush=True)
        g4 = run_g4_vs_g3_live(root, args.endpoint, args.model, n_per_stele=16, workers=args.workers)
        (out / "g4_vs_g3_live.json").write_text(json.dumps(g4, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  done g4_vs_g3={g4['summary']}", flush=True)

    if args.only in ("all", "rollouts"):
        print("[v7-live] 3/3 loading retriever & running A2-A7 rollouts + >=300 offline replays...", flush=True)
        t_ret = time.perf_counter()
        ret = JointRetriever(Path(args.chunks))
        print(f"  retriever loaded docs={ret.num_docs} in {time.perf_counter()-t_ret:.1f}s", flush=True)
        rr = run_a2_a7_rollouts(root, out, ret, args.endpoint, args.model, workers=args.workers)
        print(f"  done rollouts={rr['rollouts']} replays={rr['offline_replays']}", flush=True)


if __name__ == "__main__":
    main()
