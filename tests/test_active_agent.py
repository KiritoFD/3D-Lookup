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


class ScriptedRetrieval:
    """Deterministic driver for the hypothesis -> corpus -> verification loop."""
    model = "mock-active-retrieval"

    def __init__(self):
        self.actions = [
            {"tool": "inspect", "args": {"region_id": "front_1_1", "modes": ["relief_local"], "resolution": 256},
             "purpose": "evidence"},
            {"tool": "register_findings", "args": {"region_id": "front_1_1", "view_id": "v0001",
                                                   "status": "text",
                                                   "glyphs": [{"bbox_1000": [100, 100, 300, 300],
                                                               "observed_text": None,
                                                               "confidence_class": "unknown",
                                                               "uncertainty_reason": "unread"}]},
             "purpose": "keep slot"},
            {"tool": "propose_hypothesis", "args": {"region_id": "front_1_1",
                                                    "candidate_texts": ["天", "夫"],
                                                    "question": "which stroke survives"},
             "purpose": "candidates"},
            {"tool": "search_text", "args": {"query": "天", "top_k": 2}, "purpose": "lookup"},
            {"tool": "verify_hypothesis", "args": {"glyph_id": "g_00001", "view_id": "v0001",
                                                   "candidate_text": "天",
                                                   "source_ids": ["qzw_zhiyong_001"]},
             "purpose": "cite source"},
            {"tool": "finish", "args": {"status": "ambiguous", "summary": "mock"}},
        ]

    def next(self, ctx, images, previous=None):
        index = ctx["steps"]
        if index < len(self.actions):
            return self.actions[index], {"usage": {}, "native": None}
        return {"tool": "finish", "args": {"status": "ambiguous"}}, {"usage": {}, "native": None}


class FakeSurvey:
    def __init__(self, state, corpus=True):
        self.state = state
        self.corpus = object() if corpus else None

    def pending(self):
        return []


class TestPlanner(unittest.TestCase):
    def _state(self, retrievals):
        return {
            "regions": {}, "views": {}, "glyphs": {}, "damage": {}, "docs": {},
            "hypotheses": {"hyp_0001": {"id": "hyp_0001", "region_id": "front_1_1",
                                        "candidate_texts": ["天", "夫"], "question": "q",
                                        "status": "open"}},
            "retrievals": retrievals,
        }

    def test_empty_hit_switches_candidate(self):
        from stele3d.active.planner import suggest
        state = self._state([{"query": "天夫", "doc_ids": []}])
        actions = suggest(FakeSurvey(state))
        searches = [a for a in actions if a["tool"] == "search_text"]
        self.assertEqual(len(searches), 1)
        self.assertNotEqual(searches[0]["args"]["query"], "天夫")

    def test_all_candidates_empty_skips_search(self):
        from stele3d.active.planner import suggest
        state = self._state([{"query": "天夫", "doc_ids": []}, {"query": "天", "doc_ids": []},
                             {"query": "夫", "doc_ids": []}])
        actions = suggest(FakeSurvey(state))
        self.assertEqual([a for a in actions if a["tool"] == "search_text"], [])

    def test_no_retrieval_keeps_candidate_query(self):
        from stele3d.active.planner import suggest
        actions = suggest(FakeSurvey(self._state([])))
        searches = [a for a in actions if a["tool"] == "search_text"]
        self.assertEqual(searches[0]["args"]["query"], "天夫")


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

    def test_corpus_retrieval_records_provenance(self):
        corpus_path = self.p / "corpus.jsonl"
        corpus_path.write_text(json.dumps({
            "id": "qzw_zhiyong_001", "title": "千字文", "text": "天地玄黃宇宙洪荒",
            "url": "corpus://stele3d/qzw_zhiyong_001", "edition": "test edition",
            "asset_id": "qzw_zhiyong_001"}) + "\n", encoding="utf-8")
        from stele3d.retrieval import Corpus
        out = self.p / "retrieval"
        from stele3d.cli import font_default
        if not Path(font_default()).is_file():
            self.skipTest("CJK font unavailable for host-rendered hypothesis masks")
        survey = Survey(self.mesh, out, ScriptedRetrieval(), cfg(), Corpus(corpus_path, "R1", "x"))
        state = ActiveMeshAgent(survey, font_path=font_default()).run()
        self.assertEqual(state["status"], "ambiguous")
        self.assertEqual(len(state["retrievals"]), 1)
        record = state["retrievals"][0]
        self.assertEqual(record["query"], "天")
        self.assertEqual(record["doc_ids"], ["qzw_zhiyong_001"])
        self.assertTrue(record["retrieved_at"])
        self.assertEqual(state["docs"]["qzw_zhiyong_001"]["url"], "corpus://stele3d/qzw_zhiyong_001")
        verification = next(iter(state["verifications"].values()))
        self.assertEqual(verification["source_ids"], ["qzw_zhiyong_001"])
        self.assertEqual(verification["source_titles"], ["千字文"])
        doc = export_trajectory(out, self.mesh, state, survey.ledger.trace())
        self.assertEqual(len(doc["retrievals"]), 1)
        self.assertEqual(doc["documents"][0]["id"], "qzw_zhiyong_001")
        survey.ledger.db.close()
        survey.ledger.lock.close()

    def test_http_retrieval_records_endpoint_and_timestamp(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                payload = {"documents": [{
                    "id": "remote_doc_1", "title": "远程释文", "url": "https://example.org/doc1",
                    "edition": "test edition", "text": "天地玄黃", "snippet": "天地"}]}
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                self.server.last_query = body

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        from stele3d.retrieval import HttpCorpus
        corpus = HttpCorpus(f"http://127.0.0.1:{server.server_port}/retrieve")
        survey = Survey(self.mesh, self.p / "http", ScriptedRetrieval(), cfg(), corpus)
        state = ActiveMeshAgent(survey).run()
        record = state["retrievals"][0]
        self.assertEqual(record["provider"], "http_retrieval")
        self.assertTrue(record["endpoint"].startswith("http://127.0.0.1:"))
        self.assertEqual(record["doc_ids"], ["remote_doc_1"])
        self.assertTrue(record["retrieved_at"])
        self.assertEqual(server.last_query["query"], "天")
        survey.ledger.db.close()
        survey.ledger.lock.close()

    def test_verify_accepts_hypothesis_id(self):
        from stele3d.cli import font_default
        if not Path(font_default()).is_file():
            self.skipTest("CJK font unavailable for host-rendered hypothesis masks")
        survey = Survey(self.mesh, self.p / "hypid", ScriptedRetrieval(), cfg())
        agent = ActiveMeshAgent(survey, font_path=font_default())
        agent.boot()
        agent.dispatch("inspect", {"region_id": "front_1_1", "modes": ["relief_local"], "resolution": 256})
        agent.state["seen_views"].append("v0001")
        agent.state["seen_modes"]["v0001"] = ["relief_local"]
        agent.dispatch("register_findings", {"region_id": "front_1_1", "view_id": "v0001", "status": "text",
                                             "glyphs": [{"bbox_1000": [100, 100, 300, 300],
                                                         "observed_text": None,
                                                         "confidence_class": "unknown",
                                                         "uncertainty_reason": "unread"}]})
        hypothesis = agent.dispatch("propose_hypothesis", {"region_id": "front_1_1",
                                                           "candidate_texts": ["天", "夫"],
                                                           "question": "which stroke survives"})
        result = agent.dispatch("verify_hypothesis", {"hypothesis_id": hypothesis["hypothesis_id"],
                                                      "view_id": "v0001", "candidate_text": "天"})
        self.assertEqual(result["glyph_id"], "g_00001")
        self.assertEqual(result["candidate_text"], "天")
        with self.assertRaisesRegex(ValueError, "UNKNOWN_HYPOTHESIS"):
            agent.dispatch("verify_hypothesis", {"hypothesis_id": "hyp_9999", "view_id": "v0001",
                                                 "candidate_text": "天"})
        survey.ledger.db.close()
        survey.ledger.lock.close()

    def test_unreturned_source_is_rejected(self):
        survey = Survey(self.mesh, self.p / "nosource", ScriptedRetrieval(), cfg())
        agent = ActiveMeshAgent(survey)
        agent.boot()
        agent.dispatch("inspect", {"region_id": "front_1_1", "modes": ["relief_local"], "resolution": 256})
        agent.state["seen_views"].append("v0001")
        agent.state["seen_modes"]["v0001"] = ["relief_local"]
        agent.dispatch("register_findings", {"region_id": "front_1_1", "view_id": "v0001", "status": "text",
                                             "glyphs": [{"bbox_1000": [100, 100, 300, 300],
                                                         "observed_text": None,
                                                         "confidence_class": "unknown",
                                                         "uncertainty_reason": "unread"}]})
        with self.assertRaisesRegex(ValueError, "UNRETURNED_SOURCE"):
            agent.dispatch("verify_hypothesis", {"glyph_id": "g_00001", "view_id": "v0001",
                                                 "candidate_text": "天",
                                                 "source_ids": ["never_returned"]})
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
