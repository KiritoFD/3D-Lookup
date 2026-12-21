"""Run T1 tool consistency, C2 two-seed selection, and T2 adaptive one-retry tool loop."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from .judge import judge_output
from .run_turbo import (
    _run_b1,
    copy_result,
    load_caption,
    load_manifest,
    model_revision,
    run_turbo_job,
    save_job_result,
)
from .selector import controller_review, evaluate_candidate, select_best
from .tool import EditTool, ToolError

DEFAULT_RETRY_GLYPH = "请从原图重新修复：严格保留残存笔画和相邻完好文字，只把目标位置补全为已确认的繁体目标字，避免洗白、重影、现代印刷体或额外笔画。"
DEFAULT_RETRY_BG = "请从原图重新清理目标区域：只去除白色污染、裂纹或噪点，延续原有石面拓印纹理，绝对不要生成任何汉字或笔画，不要改动周边文字。"


def _ensure_b1(run_root: Path, case: dict) -> Path:
    d = run_root / "outputs" / case["case_id"] / "B1" / "42"
    if not (d / "metrics.json").exists():
        res = _run_b1(run_root, case, d)
        save_job_result(run_root, case, "B1", 42, res, None)
    return d


def _fallback_final(run_root: Path, case: dict, arm: str, final_dir: Path, selection: dict,
                    controller: dict | None, call_count: int) -> None:
    b1 = _ensure_b1(run_root, case)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    copy_result(b1, final_dir, arm, "final", reused_from=f"{case['case_id']}/B1/42")
    m = json.loads((final_dir / "metrics.json").read_text(encoding="utf-8"))
    m.update({
        "arm": arm, "seed": "final", "fallback_original": True, "final_selected_seed": None,
        "selector": selection, "controller_review": controller, "tool_call_count": call_count,
    })
    (final_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


def _finalize_selected(run_root: Path, case: dict, arm: str, final_dir: Path, selection: dict,
                       controller: dict | None, call_count: int) -> None:
    if selection.get("selected"):
        sel = selection["selected"]
        src = Path(sel["out_dir"])
        if final_dir.exists():
            shutil.rmtree(final_dir)
        rel = f"{case['case_id']}/{sel['arm']}/{sel['seed']}"
        copy_result(src, final_dir, arm, "final", reused_from=rel)
        m = json.loads((final_dir / "metrics.json").read_text(encoding="utf-8"))
        m.update({
            "arm": arm, "seed": "final", "fallback_original": False,
            "final_selected_seed": sel["seed"], "final_selected_arm": sel["arm"],
            "selector": selection, "controller_review": controller, "tool_call_count": call_count,
        })
        (final_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        _fallback_final(run_root, case, arm, final_dir, selection, controller, call_count)


def _copy_judge(src_dir: Path, dst_dir: Path) -> None:
    for fn in ("judge.json",):
        if (src_dir / fn).exists():
            shutil.copy2(src_dir / fn, dst_dir / fn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default="/root/bagel_exp/qwen21_turbo_24h/run01")
    ap.add_argument("--split", default="all", choices=["all", "dev", "eval"])
    ap.add_argument("--cases", default="")
    ap.add_argument("--arms", default="T1,T2,C2")
    ap.add_argument("--roi-size", type=int, default=640)
    ap.add_argument("--fresh-t1-cases", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_root = Path(args.run_root)
    rows = load_manifest(run_root)
    if args.split != "all":
        rows = [r for r in rows if r.get("split") == args.split]
    if args.cases:
        wanted = {s.strip() for s in args.cases.split(",") if s.strip()}
        rows = [r for r in rows if r["case_id"] in wanted]
    arms = {a.strip() for a in args.arms.split(",") if a.strip()}
    fresh_t1 = {s.strip() for s in args.fresh_t1_cases.split(",") if s.strip()}

    # Determine whether any live Turbo generation may be needed (T2 retry or fresh T1)
    pipe = None
    tool = EditTool(run_root, pipe=None)
    if "T1" in arms or "T2" in arms or "C2" in arms:
        # load pipeline only if a live call may be needed
        needs_pipe = bool(fresh_t1) or ("T2" in arms) or (
            "C2" in arms and any(not (run_root / "outputs" / c["case_id"] / "C2" / "123" / "metrics.json").exists() for c in rows)
        )
        if needs_pipe:
            import torch
            from diffusers import QwenImage21Pipeline
            from .run_turbo import MODEL_DIR
            print("loading Turbo pipeline for tool live calls...", flush=True)
            pipe = QwenImage21Pipeline.from_pretrained(MODEL_DIR, dtype=torch.bfloat16)
            pipe.enable_sequential_cpu_offload()
            tool.pipe = pipe
            print("pipeline loaded", flush=True)

    for case in rows:
        cid = case["case_id"]
        c1_dir = run_root / "outputs" / cid / "C1" / "42"
        if not (c1_dir / "metrics.json").exists():
            print(f"ERROR {cid}: missing C1/42, skipping", flush=True)
            continue
        cap = load_caption(run_root, cid) or {}
        cap_instr = (cap.get("structured") or {}).get("instruction") or ""

        # ---------------- T1: tool wrapper, same C1 spec ----------------
        if "T1" in arms:
            t1_dir = run_root / "outputs" / cid / "T1" / "42"
            if (t1_dir / "metrics.json").exists() and not args.force:
                print(f"skip existing T1 {cid}", flush=True)
            else:
                try:
                    if cid in fresh_t1:
                        rec = tool.edit_inscription(
                            case_id=cid, cell_id=case["cell_id"], target_char=case.get("target_char"),
                            context_mode="global_plus_roi", reference_cell_ids=case.get("reference_cell_ids") or [],
                            instruction=cap_instr, roi_size=args.roi_size, seed=42,
                            session="T1", out_arm="T1", force=True)
                    else:
                        rec = tool.edit_inscription(
                            case_id=cid, cell_id=case["cell_id"], target_char=case.get("target_char"),
                            context_mode="global_plus_roi", reference_cell_ids=case.get("reference_cell_ids") or [],
                            instruction=cap_instr, roi_size=args.roi_size, seed=42,
                            session="T1", out_arm="T1", reuse_from="C1/42")
                    if rec.get("status") == "ok":
                        c1m = json.loads((c1_dir / "metrics.json").read_text(encoding="utf-8"))
                        t1m = json.loads((t1_dir / "metrics.json").read_text(encoding="utf-8"))
                        cons = {
                            "case_id": cid, "fresh": cid in fresh_t1,
                            "c1_output_sha256": c1m.get("output_sha256"),
                            "t1_output_sha256": t1m.get("output_sha256"),
                            "identical": c1m.get("output_sha256") == t1m.get("output_sha256"),
                            "t1_reused_from": t1m.get("reused_from"),
                        }
                        (t1_dir / "consistency.json").write_text(json.dumps(cons, ensure_ascii=False, indent=2), encoding="utf-8")
                        print(f"T1 {cid} ok fresh={cons['fresh']} identical={cons['identical']}", flush=True)
                    else:
                        print(f"T1 {cid} error {rec.get('error')}", flush=True)
                except ToolError as e:
                    print(f"T1 {cid} rejected {e}", flush=True)

        # ---------------- C2: fixed C1 spec seeds 42/123, shared selector ----------------
        if "C2" in arms:
            c2_final = run_root / "outputs" / cid / "C2" / "final"
            if (c2_final / "metrics.json").exists() and not args.force:
                print(f"skip existing C2 {cid}", flush=True)
            else:
                cands = []
                # candidate 1 = C1 seed 42
                cands.append(evaluate_candidate(run_root, case, "C1", 42, c1_dir))
                c2_123 = run_root / "outputs" / cid / "C2" / "123"
                if not (c2_123 / "metrics.json").exists():
                    # generate seed 123 from original with same C1 spec
                    res = run_turbo_job(pipe, run_root, case, "C1", 123, "L1",
                                        caption_instruction=cap_instr, roi_size=args.roi_size, full_res=1024)
                    save_job_result(run_root, case, "C2", 123, res, "L1", caption=cap,
                                    extra_meta={"c2_seed": 123})
                cands.append(evaluate_candidate(run_root, case, "C2", 123, c2_123))
                selection = select_best(cands)
                _finalize_selected(run_root, case, "C2", c2_final, selection, None, 2)
                (run_root / "outputs" / cid / "C2" / "final.json").write_text(
                    json.dumps({"case_id": cid, "arm": "C2", **selection}, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"C2 {cid} selected={selection['selected_seed']} fallback={selection['fallback_original']}", flush=True)

        # ---------------- T2: first C1 candidate + controller + at most one retry ----------------
        if "T2" in arms:
            t2_dir = run_root / "outputs" / cid / "T2"
            t2_final = t2_dir / "final"
            if (t2_final / "metrics.json").exists() and not args.force:
                print(f"skip existing T2 {cid}", flush=True)
                continue
            t2_dir.mkdir(parents=True, exist_ok=True)
            # call 1: reuse C1/42, counts as one call in T2 session
            if tool.call_count(cid, "T2") == 0:
                try:
                    rec1 = tool.edit_inscription(
                        case_id=cid, cell_id=case["cell_id"], target_char=case.get("target_char"),
                        context_mode="global_plus_roi", reference_cell_ids=case.get("reference_cell_ids") or [],
                        instruction=cap_instr, roi_size=args.roi_size, seed=42,
                        session="T2", out_arm="T2", reuse_from="C1/42")
                except ToolError as e:
                    print(f"T2 {cid} call1 rejected {e}", flush=True)
                    continue
            # independent strict judge pre-check decides whether a second call is warranted;
            # Q4 controller proposes the revised instruction/context, but cannot accept a failed result.
            c1_candidate_dir = t2_dir / "42"
            cand1 = evaluate_candidate(run_root, case, "T2", 42, c1_candidate_dir)
            review_path = t2_dir / "controller_review.json"
            if review_path.exists() and not args.force:
                review = json.loads(review_path.read_text(encoding="utf-8"))
            elif cand1["success"]:
                review = {"decision": "accept", "failure_type": "none", "raw_controller_decision": "accept",
                          "forced_retry_by_judge": False, "judge_hint": None, "revised_instruction": "",
                          "context_mode": "global_plus_roi", "seed": 123,
                          "reason": "independent strict judge passed first candidate; no second call needed",
                          "raw_response": "", "elapsed_s": 0.0, "backend": "rule_from_q27_judge"}
                review_path.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                hint = f"failure_type={cand1['failure_type']}; style={cand1['style_score']}; notes={cand1['judge_notes'][:120]}"
                review = controller_review(run_root, case, c1_candidate_dir, backend="q4", judge_hint=hint)
                review["independent_first_candidate"] = cand1
                review_path.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"T2 {cid} controller={review['decision']} raw={review.get('raw_controller_decision')} type={review['failure_type']} reason={review['reason'][:80]}", flush=True)

            second_used = False
            seed2 = int(review.get("seed") or 123)
            if seed2 not in (42, 123) or seed2 == 42:
                seed2 = 123
            d2 = t2_dir / str(seed2)
            if review["decision"] != "accept":
                if (d2 / "metrics.json").exists():
                    second_used = True
                elif tool.call_count(cid, "T2") < 2:
                    instr = review.get("revised_instruction") or ""
                    if not instr:
                        instr = DEFAULT_RETRY_BG if (case.get("category") == "background" or not case.get("target_char")) else DEFAULT_RETRY_GLYPH
                    import re as _re
                    instr = _re.sub(r"(红|紅)框(内|內|位置|区域|區域|处|處|中|范围|範圍)?", "目标位置", instr)
                    ctx_mode = review.get("context_mode") or "global_plus_roi"
                    if ctx_mode == "global_plus_ref_plus_roi" and not (case.get("reference_paths") or []):
                        ctx_mode = "global_plus_roi"
                    try:
                        rec2 = tool.edit_inscription(
                            case_id=cid, cell_id=case["cell_id"], target_char=case.get("target_char"),
                            context_mode=ctx_mode, reference_cell_ids=case.get("reference_cell_ids") or [],
                            instruction=instr, roi_size=args.roi_size, seed=seed2,
                            session="T2", out_arm="T2", force=True)
                        second_used = rec2.get("status") == "ok"
                        print(f"T2 {cid} retry call2 seed={seed2} ctx={ctx_mode} status={rec2.get('status')}", flush=True)
                    except ToolError as e:
                        print(f"T2 {cid} call2 rejected {e}", flush=True)
            # evaluate candidates and choose with the same selector as C2
            cands = [evaluate_candidate(run_root, case, "T2", 42, t2_dir / "42")]
            if second_used and (d2 / "metrics.json").exists():
                cands.append(evaluate_candidate(run_root, case, "T2", seed2, d2))
            selection = select_best(cands)
            call_count = tool.call_count(cid, "T2")
            _finalize_selected(run_root, case, "T2", t2_final, selection, review, call_count)
            _copy_judge(Path(selection["selected"]["out_dir"]), t2_final) if selection.get("selected") else None
            (t2_dir / "final.json").write_text(json.dumps({
                "case_id": cid, "arm": "T2", "controller_review": review,
                "tool_call_count": call_count, "second_call_used": second_used, **selection,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"T2 {cid} selected={selection['selected_seed']} fallback={selection['fallback_original']} calls={call_count}", flush=True)


if __name__ == "__main__":
    main()
