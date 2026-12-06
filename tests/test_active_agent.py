import json
import tempfile
import unittest
from pathlib import Path

import trimesh

from stele3d.active import ActiveMeshAgent, export_trajectory
from stele3d.agent import Survey
from stele3d.adapter import Mock
from stele3d.geometry import Mesh
from stele3d.policy import validate


def cfg(**kwargs):
    return dict(arm="B6", model="mock-active", max_calls=40, max_seconds=240,
                max_pixels=60_000_000, max_tokens=0, tiles=1, overview_resolution=128,
                min_resolution=100, fixed_resolution=320, atlas_resolution=640,
                max_images_turn=6, agent="active", reasoning_effort="off", **kwargs)


class ScriptedActive:
    """Deterministic driver: one geometry query, one hypothesis, then finish."""
    model = "mock-active-script"

    def __init__(self):
        self.actions = [
            {"tool": "query_region", "args": {"region_id": "front_1_1"}, "purpose": "read native faces"},
            {"tool": "query_surface", "args": {"region_id": "front_1_1"}, "purpose": "surface summary"},
            {"tool": "query_topology", "args": {"region_id": "front_1_1"}, "purpose": "topology summary"},
            {"tool": "measure_relief", "args": {"region_id": "front_1_1"}, "purpose": "measure relief"},
            {"tool": "propose_hypothesis", "args": {"region_id": "front_1_1", "candidate_texts": ["天", "夫"],
                                                    "question": "上横是否完整"}, "purpose": "open hypothesis"},
            {"tool": "execute_plan", "args": {"items": [
                {"tool": "query_visibility", "args": {"region_id": "front_1_1", "top_k": 2}},
                {"tool": "query_region", "args": {"region_id": "front_1_1"}},
            ]}, "purpose": "bounded plan"},
        ]

    def next(self, ctx, images, previous=None):
        index = ctx["steps"]
        if index < len(self.actions):
            return self.actions[index], {"usage": {"prompt_tokens": 10}, "native": None}
        return {"tool": "finish", "args": {"status": "ambiguous", "summary": "mock"}}, {"usage": {}, "native": None}


class TestActiveAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p = Path(self.tmp.name)
        asset = self.p / "box.ply"
        trimesh.creation.box(extents=(4, 5, .2)).export(asset)
        self.mesh = Mesh(asset, "mm")

    def test_policy_accepts_active_tools(self):
        for action in (
            {"tool": "query_region", "args": {"region_id": "front_1_1"}},
            {"tool": "query_surface", "args": {"region_id": "front_1_1"}},
            {"tool": "query_topology", "args": {"region_id": "front_1_1"}},
            {"tool": "measure_relief", "args": {"region_id": "front_1_1"}},
            {"tool": "query_visibility", "args": {"region_id": "front_1_1", "top_k": 3}},
            {"tool": "compare_regions", "args": {"region_id_a": "front_1_1", "region_id_b": "front_1_2"}},
            {"tool": "propose_hypothesis", "args": {"region_id": "front_1_1", "candidate_texts": ["天", "夫"],
                                                    "question": "上横是否完整"}},
            {"tool": "execute_plan", "args": {"items": [{"tool": "query_region", "args": {"region_id": "front_1_1"}}]}},
            {"tool": "finish", "args": {"status": "ambiguous"}},
        ):
            validate(action)
        with self.assertRaises(ValueError):
            validate({"tool": "finish", "args": {"status": "made_up"}})
        with self.assertRaises(ValueError):
            validate({"tool": "execute_plan", "args": {"items": [{"tool": "inspect", "args": {}}]}})

    def test_geometry_queries_and_trajectory(self):
        out = self.p / "run"
        survey = Survey(self.mesh, out, ScriptedActive(), cfg())
        agent = ActiveMeshAgent(survey)
        state = agent.run()
        self.assertEqual(state["status"], "ambiguous")
        results = [event["result"] for event in survey.ledger.trace()]
        self.assertGreater(results[0]["source_face_count"], 0)
        self.assertEqual(len(results[0]["source_face_ids_sha256"]), 64)
        self.assertGreater(results[1]["surface_area"], 0)
        self.assertGreaterEqual(results[2]["vertex_count"], 3)
        self.assertEqual(results[3]["unit"], "mm")
        self.assertIn("hypothesis_id", results[4])
        self.assertEqual(len(results[5]["plan_results"]), 2)
        self.assertEqual(len(state["scene_memory"]["regions"]), len(state["regions"]))
        doc = export_trajectory(out, self.mesh, state, survey.ledger.trace())
        self.assertEqual(doc["schema"], "active-mesh-trajectory-v1")
        self.assertEqual(len(doc["steps"]), state["steps"])
        self.assertTrue((out / "active_trajectory.json").is_file())
        survey.ledger.db.close()
        survey.ledger.lock.close()

    def test_finish_rejects_unobserved_required_regions(self):
        survey = Survey(self.mesh, self.p / "strict", Mock(), cfg())
        agent = ActiveMeshAgent(survey)
        agent.boot()
        with self.assertRaises(ValueError):
            agent._finish({"status": "resolved"})
        result = agent._finish({"status": "ambiguous", "summary": "pending"})
        self.assertEqual(result["status"], "ambiguous")
        self.assertFalse(result["repair_authorized"])
        survey.ledger.db.close()
        survey.ledger.lock.close()


if __name__ == "__main__":
    unittest.main()
