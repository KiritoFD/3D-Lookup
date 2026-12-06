#!/usr/bin/env python3
"""Record a labelled demonstration trajectory for the active agent.

The action sequence below is written by the operator, not chosen by the model.
Every geometry result, image and verification score is computed for real by the
same runtime the model uses. Use it to show the tool surface and abstention
behaviour; never present it as autonomous model planning.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stele3d.active import ActiveMeshAgent, export_trajectory
from stele3d.agent import Survey
from stele3d.cli import font_default
from stele3d.geometry import Mesh
from stele3d.report import export


class Scripted:
    model = "operator-scripted-active-demo"

    def __init__(self, steps):
        self.steps = steps

    def next(self, context, images, previous=None):
        index = context["steps"]
        if index >= len(self.steps):
            return {"tool": "finish", "args": {"status": "ambiguous", "summary": "scripted demo complete"}}, \
                   {"usage": {}, "native": None}
        return self.steps[index], {"usage": {}, "native": None}


STEPS = [
    {"tool": "inspect", "args": {"region_id": "front_1_1", "modes": ["relief_local", "rubbing"], "resolution": 768},
     "purpose": "取得正面局部浮雕与拓片"},
    {"tool": "register_findings", "args": {"region_id": "front_1_1", "view_id": "v0001", "status": "text",
                                           "direction": "vertical_right_to_left",
                                           "glyphs": [{"bbox_1000": [60, 60, 240, 240], "observed_text": None,
                                                       "confidence_class": "unknown",
                                                       "uncertainty_reason": "磨蚀严重，需原生几何复核"}]},
     "purpose": "先保留未读字位"},
    {"tool": "measure_relief", "args": {"region_id": "front_1_1", "view_id": "v0001"},
     "purpose": "量测局部凹槽深度与连续性"},
    {"tool": "query_surface", "args": {"region_id": "front_1_1"}, "purpose": "取原生表面法线与粗糙度"},
    {"tool": "query_topology", "args": {"region_id": "front_1_1"}, "purpose": "取原生拓扑与边界"},
    {"tool": "propose_hypothesis", "args": {"region_id": "front_1_1", "candidate_texts": ["天", "夫"],
                                           "question": "上横是否贯通，右侧是否有一撇"},
     "purpose": "提出两个候选字假说"},
    {"tool": "verify_hypothesis", "args": {"glyph_id": "g_00001", "view_id": "v0001", "candidate_text": "天"},
     "purpose": "用原生浮雕反证候选一"},
    {"tool": "verify_hypothesis", "args": {"glyph_id": "g_00001", "view_id": "v0001", "candidate_text": "夫"},
     "purpose": "用原生浮雕反证候选二"},
    {"tool": "finish", "args": {"status": "ambiguous",
                               "summary": "原生几何量测完成；两个候选的残留刻痕差异不足以定论，保留为歧义。"},
     "purpose": "诚实结束"},
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--unit", default="mm")
    parser.add_argument("--font", default=font_default())
    args = parser.parse_args()
    settings = {
        "arm": "B6", "model": Scripted.model, "model_revision": "operator-script",
        "max_calls": 32, "max_seconds": 1200, "max_pixels": 80_000_000, "max_tokens": 0,
        "tiles": 1, "overview_resolution": 128, "min_resolution": 100, "fixed_resolution": 320,
        "atlas_resolution": 640, "max_images_turn": 4, "agent": "active",
        "reasoning_effort": "off", "active_goal": "scripted geometry demonstration",
        "mock": False, "actions_sha256": None, "native_tools": False, "server_fingerprint": None,
        "retrieval": "R0", "corpus_sha256": None, "corpus_asset_id": None, "oracle_sha256": None,
        "delivery": "focused", "parser": "json", "timeout": 120, "output_tokens": 1400,
        "tool_source_sha256": "scripted",
    }
    mesh = Mesh(args.mesh, args.unit)
    survey = Survey(mesh, args.out, Scripted(STEPS), settings)
    agent = ActiveMeshAgent(survey, font_path=args.font)
    state = agent.run()
    trace = survey.ledger.trace()
    export_trajectory(args.out, mesh, state, trace)
    report = export(args.out, mesh, state, trace)
    print(json.dumps({"report": str(args.out / "report.html"), "status": report["completion_status"],
                      "steps": state["steps"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
