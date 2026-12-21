"""Shared candidate selector for C2 (two seeds) and T2 (first + adaptive retry).

Both arms use this exact selector: hard constraints + independent Q27 judge score.
The controller VLM (Q4) only decides whether T2 should spend its second call and
proposes a revised instruction/context; final selection remains the independent
Q27 judge, never the controller's self-assessment.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .judge import auto_metrics, judge_output, make_judge_panel, overall_success
from .vlm import chat_json

CONTROLLER_PROMPT = """你是碑刻修复工具控制器。图中 A=原始整页，B=原始目标整列，C=原始局部ROI，D=修复后局部ROI，E=修复后目标整列，F=修复后目标邻域，G=原始目标邻域；红框只标目标位置。
{task_line}
只能依据红框内实际可见像素判断，禁止用上下文语义猜测目标字。若红框内仍是白斑/石面纹理/残笔、看不到目标字完整结构，或出现矩形暗块、平滑灰块、明显接缝、现代印刷字体、洗白、邻字改动，或背景任务出现新字/暗块，不得 accept，应选择 retry（如已无重试必要才 reject）。
请决定：接受当前结果(accept)，或用一次重试机会(retry)，或直接拒绝(reject)。
若选择 retry，请给出具体失败类型、最多80字的修订指令（只能改变修复指令/参考组合/seed，不得改变已确认目标字和位置），以及建议 context_mode（global_plus_roi / global_plus_ref_plus_roi / roi_only / full_page）和 seed（42或123）。
严格只输出JSON：
{{"decision":"accept|retry|reject","failure_type":"none|wrong_char|stroke_loss|washed_out|no_edit|artifact|layout|new_char|incomplete_clean|uncertain","revised_instruction":"...","context_mode":"global_plus_roi","seed":123,"reason":"简短依据"}}"""


def candidate_summary(case: dict, arm: str, seed, out_dir: Path, judge_rec: dict, auto: dict) -> dict:
    ok, ftype = overall_success(judge_rec, auto, case)
    j = judge_rec.get("judge") or {}
    is_bg = judge_rec.get("is_background", case.get("category") == "background")
    residual = 1.0 if j.get("residual_preserved") is True else (0.5 if j.get("residual_preserved") == "uncertain" else 0.0)
    return {
        "arm": arm, "seed": seed, "out_dir": str(out_dir),
        "success": bool(ok), "failure_type": ftype,
        "style_score": float(j.get("style_score") or 0.0),
        "confidence": float(j.get("confidence") or 0.0),
        "residual_score": residual if not is_bg else 1.0,
        "changed_pixels_inside_mask": int(auto.get("changed_pixels_inside_mask") or 0),
        "changed_fraction_mask": float(auto.get("changed_fraction_mask") or 0.0),
        "hard_ok": bool(auto.get("hard_ok")),
        "char_correct": j.get("char_correct") if not is_bg else None,
        "background_clean": j.get("background_clean") if is_bg else None,
        "judge_status": judge_rec.get("status"),
        "judge_notes": j.get("notes", ""),
    }


def select_best(candidates: list[dict]) -> dict:
    """Choose best candidate among evaluated candidates; fallback original if none pass."""
    ranked = sorted(
        candidates,
        key=lambda c: (
            int(c["success"]), float(c["style_score"]), float(c["residual_score"]),
            int(c["changed_pixels_inside_mask"] > 0), float(c["confidence"]),
        ),
        reverse=True,
    )
    chosen = ranked[0] if ranked and ranked[0]["success"] else None
    return {
        "selected": chosen,
        "selected_arm": chosen["arm"] if chosen else None,
        "selected_seed": chosen["seed"] if chosen else None,
        "fallback_original": chosen is None,
        "candidates": candidates,
        "ranking": [{"arm": c["arm"], "seed": c["seed"], "success": c["success"],
                     "failure_type": c["failure_type"], "style_score": c["style_score"],
                     "changed_pixels_inside_mask": c["changed_pixels_inside_mask"]} for c in ranked],
    }


def controller_review(run_root: Path, case: dict, candidate_dir: Path, backend: str = "q4",
                      judge_hint: str | None = None) -> dict:
    comp = candidate_dir / "composite.png"
    panel = make_judge_panel(run_root, case, comp)
    is_bg = case.get("category") == "background" or not case.get("target_char")
    if is_bg:
        task_line = "目标区域是无字背景，禁止生成任何汉字或笔画，只允许清理白色污染/裂纹/噪点并延续石面纹理。"
    else:
        task_line = f"已确认目标字是繁体汉字「{case['target_char']}」，不得改变目标字与位置。"
    prompt = CONTROLLER_PROMPT.format(task_line=task_line)
    if judge_hint:
        prompt += f"\n独立初筛发现首轮未通过（{judge_hint}），请给出 retry 及针对该失败类型的修订指令/参考组合/seed。"
    obj, raw, dt = chat_json(backend, [panel], prompt, max_tokens=500)
    decision = str(obj.get("decision") or "reject").lower()
    if decision not in ("accept", "retry", "reject"):
        decision = "reject"
    raw_decision = decision
    if judge_hint and decision == "accept":
        decision = "retry"
    ctx = str(obj.get("context_mode") or "global_plus_roi")
    if ctx not in ("global_plus_roi", "global_plus_ref_plus_roi", "roi_only", "full_page"):
        ctx = "global_plus_roi"
    try:
        seed = int(obj.get("seed") or 123)
    except Exception:
        seed = 123
    if seed not in (42, 123):
        seed = 123
    import re as _re
    revised = str(obj.get("revised_instruction") or "").strip()
    revised = _re.sub(r"(红|紅)框(内|內|位置|区域|區域|处|處|中|范围|範圍)?", "目标位置", revised)[:200]
    return {
        "decision": decision,
        "raw_controller_decision": raw_decision,
        "forced_retry_by_judge": bool(judge_hint and raw_decision == "accept"),
        "judge_hint": judge_hint,
        "failure_type": str(obj.get("failure_type") or ("artifact" if judge_hint else "uncertain")),
        "revised_instruction": revised,
        "context_mode": ctx,
        "seed": seed,
        "reason": str(obj.get("reason") or ""),
        "raw_response": raw,
        "elapsed_s": dt,
        "backend": backend,
    }


def evaluate_candidate(run_root: Path, case: dict, arm: str, seed, out_dir: Path) -> dict:
    jr = judge_output(run_root, case, arm, seed)
    auto = auto_metrics(run_root, case, arm, seed)
    return candidate_summary(case, arm, seed, out_dir, jr, auto)
