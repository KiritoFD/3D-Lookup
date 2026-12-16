"""Compact, replayable active-agent trajectory export."""
from __future__ import annotations

import json
from pathlib import Path

from ..report import atomic_text, dump


def export_trajectory(out, mesh, state, trace):
    out = Path(out)
    steps = []
    for event in trace:
        action = event.get("action") or {}
        result = event.get("result") or {}
        steps.append({
            "step": event["step"], "actor": event.get("actor", "model"),
            "tool": action.get("tool") if isinstance(action, dict) else None,
            "args": action.get("args") if isinstance(action, dict) else None,
            "purpose": action.get("purpose") if isinstance(action, dict) else None,
            "result": result, "observations": event.get("observations", []),
            "latency_seconds": event.get("latency_seconds"),
            "usage": event.get("usage", {}), "reasoning_effort": event.get("reasoning_effort"),
            "reasoning": event.get("reasoning"),
            "focus": event.get("focus"),
            "loop_state": event.get("loop_state"),
            "recommended_actions": event.get("recommended_actions", []),
        })
    doc = {
        "schema": "active-mesh-trajectory-v1",
        "asset": {"mesh_sha256": mesh.hash, "unit": mesh.unit, "vertices": len(mesh.vertices), "faces": len(mesh.faces)},
        "agent_version": state.get("agent_version"),
        "model": state["contract"]["model"],
        "reasoning_effort": state["contract"].get("reasoning_effort"),
        "goal": state["contract"].get("active_goal"),
        "scripted": state["contract"]["model"].startswith("operator-scripted"),
        "status": state["status"], "summary": state.get("summary", ""),
        "stats": {
            "steps": state["steps"], "images_sent": state["images_sent"],
            "pixels_sent": state["pixels_sent"], "usage": state["usage"],
            "elapsed_seconds": state["elapsed"],
            "invalid_or_repeated": sum("error" in event.get("result", {}) for event in trace),
            "host_escalations": sum(event.get("actor") == "host" for event in trace),
            "loop_detected": sum(str(event.get("result", {}).get("error", "")).startswith("LOOP_DETECTED")
                                 for event in trace),
            "cached_queries": sum(bool(event.get("result", {}).get("cached")) for event in trace),
            "geometry_queries": sum(event.get("action", {}).get("tool") in
                                    {"query_region", "query_surface", "query_topology", "measure_relief",
                                     "query_visibility", "compare_regions", "execute_plan", "trace_stroke"}
                                    for event in trace if isinstance(event.get("action"), dict)),
        },
        "scene_memory": state.get("scene_memory", {}),
        "hypotheses": list(state.get("hypotheses", {}).values()),
        "verifications": list(state.get("verifications", {}).values()),
        "retrievals": state.get("retrievals", []),
        "documents": [
            {"id": row["id"], "title": row.get("title", ""), "edition": row["edition"],
             "url": row["url"], "snippet": row.get("snippet", ""), "retrieved_at": row.get("retrieved_at")}
            for row in state.get("docs", {}).values()
        ],
        "steps": steps,
    }
    dump(out / "active_trajectory.json", doc)
    return doc
