"""Agent v6 uncertainty-driven tool scheduler (Direction 4).

Selects the highest-information-gain tool based on each cell's primary uncertainty
source rather than cycling blindly through adaptive -> edge -> unsharp. Respects a
fixed VLM call budget and keeps zero-cost local tools (find_same_glyph,
inspect_alignment) outside the VLM budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from benchmarks.stele_joint_eval.agent_v6_evidence import classify_uncertainty

# Map uncertainty source -> preferred tool + whether it is independent or candidate-conditioned.
UNCERTAINTY_TOOL_MAP: dict[str, tuple[str, str, bool]] = {
    # kind -> (tool_name, evidence_channel, consumes_vlm_call)
    "glyph_blurry": ("inspect_cell", "independent", True),
    "damage_uncertain": ("inspect_damage", "independent", True),
    "script_variant": ("compare_glyph", "conditioned", True),
    "retrieval_multi_candidate": ("inspect_alignment", "local_context", False),
    "alignment_shift": ("inspect_context", "independent", True),
    "no_evidence": ("hold", "none", False),
    "resolved": ("skip", "none", False),
}


@dataclass(frozen=True)
class ScheduledAction:
    cell_id: str
    uncertainty: str
    priority: float
    tool: str
    channel: str
    consumes_vlm: bool


def schedule_actions(
    cells: list[dict[str, Any]],
    *,
    vlm_budget_left: int,
    already_run: set[tuple[str, str]] | None = None,
    mode: str = "uncertainty",
) -> list[ScheduledAction]:
    """Return ordered actions within the remaining VLM call budget.

    mode:
      - 'uncertainty': prioritize by uncertainty taxonomy and pick matching tool.
      - 'round_robin': baseline fixed-order local_crop cycling for controlled comparison.
    """
    seen = already_run or set()
    actions: list[ScheduledAction] = []
    if mode == "round_robin":
        cands = []
        for c in cells:
            vis = c.get("visual_char")
            st = c.get("visual_status", "unknown")
            dgl = bool((c.get("dgl_draft") or {}).get("damaged"))
            if dgl or vis is None or st in ("partial", "erased", "obscured", "conflict"):
                pri = 0 if (dgl or vis is None) else 1
                cands.append((pri, float(c.get("visual_conf", 0.0)), c))
        cands.sort(key=lambda x: (x[0], x[1]))
        used = 0
        for _, _, c in cands:
            key = (c["cell_id"], "local_crop")
            if key in seen:
                continue
            if used >= vlm_budget_left:
                break
            actions.append(ScheduledAction(c["cell_id"], "baseline_disputed", 0.5, "local_crop", "independent", True))
            used += 1
        return actions

    if mode != "uncertainty":
        raise ValueError(f"Unknown scheduler mode: {mode!r}")

    scored: list[tuple[float, str, str, str, str, bool]] = []
    for c in cells:
        ukind, pri = classify_uncertainty(c)
        if pri <= 0.0 or ukind in ("resolved", "no_evidence"):
            continue
        tool, channel, consumes_vlm = UNCERTAINTY_TOOL_MAP[ukind]
        if (c["cell_id"], tool) in seen:
            # Fallback to raw inspect_context if inspect_cell was already run on a still-ambiguous cell.
            if tool == "inspect_cell" and (c["cell_id"], "inspect_context") not in seen:
                tool, channel, consumes_vlm = "inspect_context", "independent", True
                pri *= 0.85
            else:
                continue
        scored.append((pri, c["cell_id"], ukind, tool, channel, consumes_vlm))

    scored.sort(key=lambda x: (-x[0], x[1]))
    used_vlm = 0
    for pri, cid, ukind, tool, channel, consumes_vlm in scored:
        if consumes_vlm:
            if used_vlm >= vlm_budget_left:
                continue
            used_vlm += 1
        actions.append(ScheduledAction(cid, ukind, round(pri, 4), tool, channel, consumes_vlm))
    return actions
