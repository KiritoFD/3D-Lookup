"""Agent v7 closed-loop runner supporting arms A2-A7 & info-gain scheduling (C2/C3).

Key properties:
  - Decoupled 5-variable state (occupancy / identity / integrity / contamination / repairability).
  - Strict 4-channel segregation: independent_obs vs dgl_conditioned_obs vs
    conditioned_verifications vs glyph_diagnosis.
  - Approximate information-gain scheduler Q(i,t) = (dU_dmg + dU_char + dU_align) / Cost(t)
    with 25% exploration budget reserved for DGL-unmarked regions.
  - `inspect_alignment` actually triggers expanded retrieval & multi-path re-alignment.
  - `compare_glyph` / `g4_panel_verify` write to conditioned_verifications and are consulted
    independently by `decide_v7_ledger`.
  - On-demand DGL trigger for A7 (Agent-first, invoke DGL only when independent survey sees
    high unknown / missing / background anomaly ratio).
  - Detailed per-stage timing breakdown (col_read, region_scan, align, glyph_bank, investigate).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from dataclasses import dataclass
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image

from benchmarks.stele_joint_eval.agent_v7_align import retrieve_and_align_v7
from benchmarks.stele_joint_eval.agent_v7_state import (
    decide_v7_ledger,
    ensure_v7_state,
    migrate_legacy_columns_to_v7,
    record_conditioned_verification,
    record_dgl_conditioned_obs,
    record_independent_obs,
    update_v7_cell_states,
)
from benchmarks.stele_joint_eval.chinese_variants import canonical_char
from benchmarks.stele_joint_eval.glyph_bank import (
    render_inspect_cell,
    render_inspect_damage,
)
from benchmarks.stele_joint_eval.glyph_bank_v7 import (
    GlyphBankV7,
    compute_local_quality,
    render_g4_comparison_panel,
    render_inspect_cells_batch,
    scan_region_cv,
)
from benchmarks.stele_joint_eval.run_real_vlm_agent5 import chat_json


# ---------------------------------------------------------------------------
# Approximate information-gain scheduler Q(i,t) with 25% exploration reserve
# ---------------------------------------------------------------------------

_TOOL_COST = {
    "inspect_cells_batch": 0.25,  # amortized over 6 cells!
    "inspect_cell": 1.0,
    "inspect_damage": 1.0,
    "g4_panel_verify": 1.0,
    "inspect_alignment": 0.35,    # CPU retrieval + banded DP (no VLM cost)
}


@dataclass(frozen=True)
class IGAction:
    cell_ids: tuple[str, ...]
    tool: str
    q_score: float
    is_dgl_unmarked: bool
    channel: str
    vlm_cost: int


def compute_uncertainty_deltas(cell: dict[str, Any]) -> tuple[float, float, float]:
    """Return proxy (dU_damage, dU_char, dU_align) in [0, 1]."""
    st = cell.get("v7_state") or {}
    integ = st.get("integrity", "unknown")
    dgl_dmg = bool((cell.get("dgl_draft") or {}).get("damaged"))
    lq = cell.get("local_quality") or {}
    reg_anom = float(cell.get("region_anomaly", 0.0))
    gd = cell.get("glyph_diagnosis") or {}

    # Damage uncertainty: disagreement between DGL / visual integrity / local quality / glyph diag
    dU_dmg = 0.0
    if dgl_dmg and integ == "intact":
        dU_dmg = 0.85
    elif (not dgl_dmg) and (integ in ("partial_stroke", "severe_missing") or reg_anom >= 0.50 or float(lq.get("relative_contrast_drop", 0.0)) >= 0.35):
        dU_dmg = 0.78
    elif integ == "unknown":
        dU_dmg = 0.70
    elif dgl_dmg and integ == "partial_stroke":
        dU_dmg = 0.45

    # Char uncertainty: entropy, Top-2 closeness, visual vs alignment conflict
    align = cell.get("alignment") or {}
    hyp = align.get("character")
    vis_cands = cell.get("visual_candidates") or []
    vis_canons = {x.get("canon") for x in vis_cands}
    dU_char = float(cell.get("visual_entropy", 0.0)) * 0.6
    if hyp and vis_canons and canonical_char(hyp) not in vis_canons:
        dU_char = max(dU_char, 0.90)
    elif cell.get("visual_ambiguous"):
        dU_char = max(dU_char, 0.65)
    elif gd.get("status") == "diagnosed" and 0.30 <= float(gd.get("compatibility_score", 0.0)) <= 0.55:
        dU_char = max(dU_char, 0.55)

    # Alignment uncertainty: multi-path disagreement or missing alignment on occupied slot
    dU_align = 0.0
    if cell.get("alignment_ambiguous"):
        dU_align = 0.85
    elif hyp is None and st.get("occupancy") == "occupied":
        dU_align = 0.60
    return dU_dmg, dU_char, dU_align


def plan_infogain_actions(
    cells: list[dict[str, Any]],
    *,
    vlm_budget: int,
    already_run: set[tuple[str, str]],
    dgl_available: bool = True,
    use_glyph_g4: bool = True,
    use_batch_panel: bool = True,
    explore_ratio: float = 0.25,
) -> list[IGAction]:
    """Select highest-Q(i,t) actions while reserving explore_ratio of VLM budget for DGL-unmarked cells."""
    scored: list[IGAction] = []
    # Group unmarked suspect cells into 6-cell L2 batch panels when enabled.
    unmarked_batch_cands = []
    for c in cells:
        cid = c["cell_id"]
        dgl_dmg = bool((c.get("dgl_draft") or {}).get("damaged")) if dgl_available else False
        dU_dmg, dU_char, dU_align = compute_uncertainty_deltas(c)
        if dU_dmg + dU_char + dU_align < 0.25:
            continue
        # Batch panel candidate for DGL-unmarked exploration
        if use_batch_panel and not dgl_dmg and dU_dmg >= 0.45 and (cid, "inspect_cells_batch") not in already_run:
            unmarked_batch_cands.append((dU_dmg + 0.3 * dU_char, c))

        # Single-cell tool candidates
        if dU_char >= 0.50 and use_glyph_g4 and (c.get("glyph_diagnosis") or {}).get("status") == "diagnosed":
            if (cid, "g4_panel_verify") not in already_run:
                q = (0.75 * dU_char + 0.45 * dU_dmg) / _TOOL_COST["g4_panel_verify"]
                scored.append(IGAction((cid,), "g4_panel_verify", round(q, 4), not dgl_dmg, "conditioned", 1))
        if dgl_available and dgl_dmg and dU_dmg >= 0.45 and (cid, "inspect_damage") not in already_run:
            q = (0.85 * dU_dmg + 0.15 * dU_char) / _TOOL_COST["inspect_damage"]
            scored.append(IGAction((cid,), "inspect_damage", round(q, 4), False, "dgl_conditioned", 1))
        if (dU_char >= 0.45 or dU_dmg >= 0.50) and (cid, "inspect_cell") not in already_run:
            q = (0.65 * dU_char + 0.55 * dU_dmg) / _TOOL_COST["inspect_cell"]
            scored.append(IGAction((cid,), "inspect_cell", round(q, 4), not dgl_dmg, "independent", 1))

    # Create L2 batch panels (up to 6 cells per 1 VLM call!) for high-efficiency independent survey
    if unmarked_batch_cands:
        unmarked_batch_cands.sort(key=lambda x: -x[0])
        for s in range(0, min(len(unmarked_batch_cands), 24), 6):
            grp = unmarked_batch_cands[s:s + 6]
            avg_u = sum(x[0] for x in grp) / len(grp)
            cids = tuple(x[1]["cell_id"] for x in grp)
            scored.append(IGAction(cids, "inspect_cells_batch", round(avg_u / _TOOL_COST["inspect_cells_batch"], 4), True, "independent", 1))

    # Deduplicate same primary cell within this round preferring highest Q
    scored.sort(key=lambda a: -a.q_score)
    explore_quota = int(round(vlm_budget * explore_ratio)) if dgl_available else vlm_budget
    exploit_quota = vlm_budget - explore_quota

    chosen: list[IGAction] = []
    used_explore = used_exploit = 0
    touched_cells: set[str] = set()

    for act in scored:
        if any(cid in touched_cells for cid in act.cell_ids):
            continue
        if act.vlm_cost == 0:
            chosen.append(act)
            continue
        if act.is_dgl_unmarked:
            if used_explore < explore_quota:
                chosen.append(act)
                used_explore += act.vlm_cost
                touched_cells.update(act.cell_ids)
        else:
            if used_exploit < exploit_quota:
                chosen.append(act)
                used_exploit += act.vlm_cost
                touched_cells.update(act.cell_ids)
        if used_explore + used_exploit >= vlm_budget:
            break

    # Backfill unused budget if one pool ran dry.
    if used_explore + used_exploit < vlm_budget:
        for act in scored:
            if used_explore + used_exploit >= vlm_budget:
                break
            if any(cid in touched_cells for cid in act.cell_ids):
                continue
            chosen.append(act)
            if act.is_dgl_unmarked:
                used_explore += act.vlm_cost
            else:
                used_exploit += act.vlm_cost
            touched_cells.update(act.cell_ids)
    return chosen


# ---------------------------------------------------------------------------
# VLM prompt wrappers (decoupled identity + integrity + contamination)
# ---------------------------------------------------------------------------

def _v7_inspect_cell(endpoint: str, model: str, crop: Image.Image) -> dict[str, Any]:
    prompt = (
        "这是未经增强的原始碑帖字格（目标字位于中央）。请**彼此独立**地输出：\n"
        "1. 字符识读 candidates（Top-3 可见字形，尽量保留繁体/异体，残损字也要给出最可能候选，不要强制填 null）；\n"
        "2. 原始笔画完整性 integrity：intact=笔画完整；partial_stroke=缺笔/磨损；severe_missing=大部或完全缺失；\n"
        "3. 污染/遮挡 contamination：clean=干净；noisy_smeared=漫漶/白斑噪点；occluded=墨团或划痕遮挡；\n"
        "4. 字位占用 occupancy：occupied=原本有字位；blank_margin=空白版面边距。\n"
        "严格只输出单个JSON对象：\n"
        '{"candidates":[{"char":"字","score":0到1}],"integrity":"intact|partial_stroke|severe_missing","contamination":"clean|noisy_smeared|occluded","occupancy":"occupied|blank_margin","conf":0到1}'
    )
    return chat_json(endpoint, model, prompt, crop, max_tokens=450)


def _v7_inspect_cells_batch(endpoint: str, model: str, panel: Image.Image, batch_cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = ", ".join(f"{i+1}:{c['cell_id']}" for i, c in enumerate(batch_cells))
    prompt = (
        f"下图横向并排展示 {len(batch_cells)} 个相邻碑帖字格（编号：{ids}），请横向比较各字格的笔画粗细、清晰度与石纹背景。\n"
        "对**每个编号**独立判断：\n"
        "- integrity: intact（清晰完整）/ partial_stroke（缺笔磨损）/ severe_missing（严重缺失）\n"
        "- contamination: clean / noisy_smeared / occluded\n"
        "- candidates: Top-2 最像字形（尽量保留繁体/异体）\n"
        "严格只输出单个JSON对象：\n"
        '{"items":[{"idx":1,"candidates":[{"char":"字","score":0.8}],"integrity":"intact|partial_stroke|severe_missing","contamination":"clean|noisy_smeared|occluded","conf":0.8}]}'
    )
    obj = chat_json(endpoint, model, prompt, panel, max_tokens=900)
    return obj.get("items") or []


def _v7_inspect_damage(endpoint: str, model: str, panel: Image.Image) -> dict[str, Any]:
    prompt = (
        "左图是原始字格及邻域，右图叠加了辅助损伤模型热图（橙色=模型疑似损伤）。\n"
        "请**独立**复核橙色标记是否真是物理残损（而不是正常石纹或完好笔画）。\n"
        "严格只输出单个JSON对象：\n"
        '{"dgl_confirmed_damage":true或false,"integrity":"intact|partial_stroke|severe_missing","contamination":"clean|noisy_smeared|occluded","conf":0到1}'
    )
    return chat_json(endpoint, model, prompt, panel, max_tokens=300)


def _v7_g4_panel_verify(endpoint: str, model: str, panel: Image.Image, candidate_char: str) -> dict[str, Any]:
    prompt = (
        f"这是一张同碑字形配准对比面板，候选字为「{candidate_char}」。\n"
        "从左到右依次为：Target（目标字格）、Consensus（同碑多实例完好字共识模板）、Missing（红色=共识有而目标缺）、Extra（青色=目标多出墨迹）。\n"
        "请严格依据配准差异判断：\n"
        "1. 目标残笔是否与候选字「%s」兼容（compatibility: high/medium/low）；\n"
        "2. 目标字本身是否存在真实缺笔或遮挡（integrity: intact/partial_stroke/severe_missing）。\n"
        "严格只输出单个JSON对象：\n"
        '{"char":"兼容字或null","matches_candidate":true或false,"compatibility":"high|medium|low","integrity":"intact|partial_stroke|severe_missing","conf":0到1}'
        % candidate_char
    )
    return chat_json(endpoint, model, prompt, panel, max_tokens=350)


# ---------------------------------------------------------------------------
# Closed-loop runner (A2-A7)
# ---------------------------------------------------------------------------

def run_agent_v7(
    image: Image.Image,
    base_cells: list[dict[str, Any]],
    retriever,
    *,
    arm: str = "A5",
    dgl_mask: Image.Image | None = None,
    endpoint: str = "http://127.0.0.1:8004/v1",
    model: str = "/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf",
    vlm_budget: int = 30,
    workers: int = 4,
    use_live_vlm: bool = True,
    max_rounds: int = 3,
    explore_ratio: float = 0.25,
) -> dict[str, Any]:
    """Execute closed-loop Agent v7 under arm A2..A7."""
    timings: dict[str, float] = {}
    t_total = time.perf_counter()
    cells = copy.deepcopy(base_cells)
    by_id = {c["cell_id"]: c for c in cells}
    migrate_legacy_columns_to_v7(cells)
    update_v7_cell_states(cells)

    # Arm configuration mapping
    arm_cfg = {
        "A2": {"use_glyph": False, "use_scan": False, "dgl_role": "gate_and", "dgl_mode": "always"},
        "A3": {"use_glyph": True,  "use_scan": False, "dgl_role": "gate_and", "dgl_mode": "always"},
        "A4": {"use_glyph": True,  "use_scan": False, "dgl_role": "inspect_only", "dgl_mode": "always"},
        "A5": {"use_glyph": True,  "use_scan": True,  "dgl_role": "inspect_only", "dgl_mode": "always"},
        "A6": {"use_glyph": True,  "use_scan": True,  "dgl_role": "none", "dgl_mode": "none"},
        "A7": {"use_glyph": True,  "use_scan": True,  "dgl_role": "inspect_only", "dgl_mode": "assist"},
    }[arm]

    if arm_cfg["dgl_mode"] == "none":
        for c in cells:
            c.pop("dgl_draft", None)
        dgl_available = False
    else:
        dgl_available = any((c.get("dgl_draft") is not None) for c in cells)

    # 1. DGL-independent L0 region scan + relative local quality (A5/A6/A7)
    t0 = time.perf_counter()
    agent_bg_mask = None
    if arm_cfg["use_scan"]:
        scan_res = scan_region_cv(image, cells)
        agent_bg_mask = scan_res["agent_bg_mask"]
        compute_local_quality(image, cells)
    else:
        compute_local_quality(image, cells)
    timings["region_scan_s"] = round(time.perf_counter() - t0, 3)

    # A7: Agent-first on-demand DGL check
    dgl_triggered = False
    if arm_cfg["dgl_mode"] == "assist":
        unknown_or_anom = sum(
            1 for c in cells
            if c.get("region_anomaly", 0.0) >= 0.45 or (c.get("v7_state") or {}).get("integrity") in ("unknown", "severe_missing")
        )
        dgl_triggered = unknown_or_anom >= max(4, int(0.05 * len(cells)))
        if not dgl_triggered:
            for c in cells:
                c.pop("dgl_draft", None)
            dgl_available = False

    # 2. Initial retrieval & anchored multi-path alignment
    t0 = time.perf_counter()
    align_res = retrieve_and_align_v7(cells, retriever, top_k=12)
    timings["initial_align_s"] = round(time.perf_counter() - t0, 3)

    # 3. Same-stele glyph bank & B2 soft residual diagnostics + glyph score cache for DP
    t0 = time.perf_counter()
    bank = None
    glyph_score_cache: dict[tuple[str, str], float] = {}
    if arm_cfg["use_glyph"]:
        bank = GlyphBankV7.build_from_cells(image, cells, min_conf=0.55)
        for c in cells:
            al_ch = (c.get("alignment") or {}).get("source_character") or (c.get("alignment") or {}).get("character")
            if not al_ch:
                continue
            x0, y0, x1, y1 = c["bbox_px"]
            crop = image.crop((x0, y0, x1, y1)).convert("RGB")
            diag = bank.diagnose_damage(crop, al_ch, exclude_cell_id=c["cell_id"])
            # Strip heavy numpy maps before storing on ledger JSON; keep summary scalars.
            if diag.get("status") == "diagnosed":
                c["glyph_diagnosis"] = {k: v for k, v in diag.items() if k != "maps"}
                glyph_score_cache[(c["cell_id"], canonical_char(al_ch))] = float(diag["compatibility_score"])
            else:
                c["glyph_diagnosis"] = diag
        update_v7_cell_states(cells)
    timings["glyph_bank_s"] = round(time.perf_counter() - t0, 3)

    # 4. Active evidence-gathering loop under strict VLM budget
    t_inv = time.perf_counter()
    already_run: set[tuple[str, str]] = set()
    budget_left = vlm_budget
    vlm_calls_used = 0
    tool_counts: dict[str, int] = {}
    explore_calls = 0
    realign_count = 0

    if use_live_vlm and budget_left > 0:
        for rnd in range(max_rounds):
            if budget_left <= 0:
                break
            round_budget = max(1, min(budget_left, max(10, vlm_budget // max(1, max_rounds - rnd))))
            actions = plan_infogain_actions(
                cells,
                vlm_budget=round_budget,
                already_run=already_run,
                dgl_available=dgl_available,
                use_glyph_g4=arm_cfg["use_glyph"] and bank is not None,
                use_batch_panel=arm_cfg["use_scan"],
                explore_ratio=explore_ratio,
            )
            if not actions:
                break

            def _exec(act: IGAction):
                if act.tool == "inspect_cell":
                    cell = by_id[act.cell_ids[0]]
                    return act, _v7_inspect_cell(endpoint, model, render_inspect_cell(image, cell))
                if act.tool == "inspect_cells_batch":
                    bcells = [by_id[cid] for cid in act.cell_ids]
                    panel = render_inspect_cells_batch(image, cells, bcells)
                    return act, _v7_inspect_cells_batch(endpoint, model, panel, bcells)
                if act.tool == "inspect_damage":
                    cell = by_id[act.cell_ids[0]]
                    panel = render_inspect_damage(image, dgl_mask, cell)
                    return act, _v7_inspect_damage(endpoint, model, panel)
                if act.tool == "g4_panel_verify" and bank is not None:
                    cell = by_id[act.cell_ids[0]]
                    al_ch = (cell.get("alignment") or {}).get("source_character") or (cell.get("alignment") or {}).get("character") or (cell.get("visual_char") or "")
                    x0, y0, x1, y1 = cell["bbox_px"]
                    crop = image.crop((x0, y0, x1, y1)).convert("RGB")
                    diag = bank.diagnose_damage(crop, al_ch, exclude_cell_id=cell["cell_id"])
                    panel = render_g4_comparison_panel(crop, diag)
                    return act, _v7_g4_panel_verify(endpoint, model, panel, al_ch)
                return act, {}

            ind_changed = False
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_exec, a) for a in actions]
                for fut in as_completed(futs):
                    act, res = fut.result()
                    vlm_calls_used += act.vlm_cost
                    budget_left -= act.vlm_cost
                    tool_counts[act.tool] = tool_counts.get(act.tool, 0) + 1
                    if act.is_dgl_unmarked:
                        explore_calls += act.vlm_cost
                    for cid in act.cell_ids:
                        already_run.add((cid, act.tool))

                    if act.tool == "inspect_cell" and isinstance(res, dict):
                        record_independent_obs(by_id[act.cell_ids[0]], f"v7_r{rnd}_{act.cell_ids[0]}", "inspect_cell", res)
                        ind_changed = True
                    elif act.tool == "inspect_cells_batch" and isinstance(res, list):
                        for item in res:
                            idx = int(item.get("idx", 0)) - 1
                            if 0 <= idx < len(act.cell_ids):
                                cid = act.cell_ids[idx]
                                record_independent_obs(by_id[cid], f"v7_r{rnd}_batch_{cid}", "inspect_cells_batch", item)
                                ind_changed = True
                    elif act.tool == "inspect_damage" and isinstance(res, dict):
                        record_dgl_conditioned_obs(by_id[act.cell_ids[0]], f"v7_r{rnd}_dmg_{act.cell_ids[0]}", "inspect_damage", res)
                    elif act.tool == "g4_panel_verify" and isinstance(res, dict):
                        cell = by_id[act.cell_ids[0]]
                        al_ch = (cell.get("alignment") or {}).get("source_character") or (cell.get("alignment") or {}).get("character") or ""
                        record_conditioned_verification(cell, f"v7_r{rnd}_g4_{cell['cell_id']}", "g4_panel_verify", [al_ch] if al_ch else [], res)

            update_v7_cell_states(cells)
            # Re-run expanded retrieval & alignment when independent observations changed (or ambiguous paths remain).
            any_ambig = any(c.get("alignment_ambiguous") for c in cells)
            if ind_changed or any_ambig:
                align_res = retrieve_and_align_v7(
                    cells, retriever,
                    top_k=24 if any_ambig else 12,
                    glyph_score_cache=glyph_score_cache,
                )
                realign_count += 1
    timings["investigate_s"] = round(time.perf_counter() - t_inv, 3)

    # 5. Native v7 decision maker
    ledger = decide_v7_ledger(cells, dgl_role=arm_cfg["dgl_role"], image_size=image.size)
    timings["total_s"] = round(time.perf_counter() - t_total, 3)
    return {
        "arm": arm,
        "dgl_role": arm_cfg["dgl_role"],
        "dgl_mode": arm_cfg["dgl_mode"],
        "dgl_triggered": dgl_triggered,
        "vlm_budget": vlm_budget,
        "vlm_calls_used": vlm_calls_used,
        "explore_calls": explore_calls,
        "tool_counts": tool_counts,
        "realign_count": realign_count,
        "alignment_score": round(align_res["best"].score, 2) if align_res.get("best") else 0.0,
        "alignment_doc": align_res["best"].doc_id if align_res.get("best") else None,
        "rejected_ooc": bool(align_res.get("rejected_ooc")),
        "submit_count": ledger["submit_count"],
        "action_counts": ledger["action_counts"],
        "timings": timings,
        "ledger": ledger,
        "agent_bg_mask": agent_bg_mask,
    }
