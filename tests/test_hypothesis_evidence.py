import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from scripts.benchmark_relief_ambiguity import fixture
from scripts.benchmark_source_provenance import write_fixture
from stele3d.agent import Survey
from stele3d.geometry import Camera, Mesh
from stele3d.hypothesis_evidence import ReliefTemplates, camera_digest, crop_pixels, relief_evidence_id
from stele3d.report import public_report
from test_stele3d import cfg, close


def action(tool, **args):
    return {"tool": tool, "args": args}


class Replay:
    model = "hypothesis-regression-no-model"
    def __init__(self):
        self.actions = []

    def next(self, ctx, images, previous=None):
        return self.actions[ctx["steps"]], {"usage": {}}


class HypothesisEvidenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        models, faces, _, _ = fixture()
        p = self.p/"groove.ply"
        tri = trimesh.Trimesh(vertices=models["joined"], faces=faces, process=False)
        colors = np.tile([150,120,90,255], (len(tri.vertices),1)).astype(np.uint8)
        colors[tri.vertices[:,0] > 0,2] = 180
        tri.visual.vertex_colors = colors
        tri.export(p)
        self.mesh = Mesh(p, "mm")
        self.adapter = Replay()

    def create(self, *, mesh=None, root=None, templates=()):
        s = Survey(mesh or self.mesh, root or self.p/"run", self.adapter, cfg(),
                   hypothesis_templates=templates)
        s.boot()
        return s

    def slot(self, s, modes=("relief_local", "validity")):
        panel = s.state["regions"]["front_1_1"]
        ev = s.engine.render("target", "front", panel["rect"], 200, modes)
        s.state["views"][ev["id"]] = ev
        gid, = s.register(dict(region_id=panel["id"], view_id=ev["id"], status="text",
                            glyphs=[dict(bbox_1000=[400,400,600,600], observed_text="永")]))["glyphs"]
        return s.state["glyphs"][gid], ev

    def request(self, g, vid, **kwargs):
        return action("verify_hypothesis", glyph_id=g["id"], view_id=vid,
                      candidate_text=kwargs.pop("candidate_text","木"), **kwargs)

    def deliver(self, s, g, view, **kwargs):
        self.adapter.actions = [action("recall", view_id=view["id"]),
                                self.request(g,view["id"],**kwargs)]
        s.run(2)
        e = s.ledger.trace()[-1]
        self.assertEqual([r["view_id"] for r in e["observations"]], [view["id"]]*len(view["images"]))
        return e["result"]

    def test_disjoint_geometry_and_legacy_claim_are_unverified(self):
        s = self.create(); self.addCleanup(close,s)
        g, _ = self.slot(s)
        v = s.engine.render("unrelated", "front", [-4,-4,-2,-2], 128, ("relief_local",))
        s.state["views"][v["id"]] = v
        out = self.deliver(s,g,v,verdict="supported_partial_residue",residue_recall=1.)
        self.assertEqual(out["reason"],"view_does_not_cover_aligned_slot")
        self.assertEqual(g["hypothesis_proposals"][0]["model_claim"]["residue_recall"],1.)
        self.assertEqual(g["observed_text"],"永")
        self.assertNotIn("verified_hypotheses",g)
        g["verified_hypotheses"] = [{"verdict":"supported_partial_residue"}]
        report = public_report(s.mesh,s.state,s.ledger.trace())["glyphs"][0]
        self.assertNotIn("verified_hypotheses",report)
        self.assertEqual(report["legacy_unverified_hypotheses"][0]["status"],"unverified")

    def test_relief_must_be_delivered_not_just_rendered(self):
        s = self.create(); self.addCleanup(close,s)
        g, ev = self.slot(s, ("relief_local", "texture"))
        self.adapter.actions = [action("recall", view_id=ev["id"], mode="texture"),
                                self.request(g,ev["id"])]
        s.run(2)
        event = s.ledger.trace()[-1]
        self.assertEqual([r["mode"] for r in event["observations"]],["texture"])
        self.assertEqual(event["result"]["reason"],"relief_not_delivered")

    def test_publisher_fill_and_no_hit_stay_unverified(self):
        for filled,reason in [(True,"publisher_synthetic_in_slot"),(False,"incomplete_slot_observation")]:
            with self.subTest(filled=filled):
                p = self.p/f"marked-{filled}.ply"
                write_fixture(p, filled=filled)
                s = self.create(mesh=Mesh(p,"mm"),root=self.p/f"run-{filled}")
                try:
                    v = s.engine.render("marked","front",[-.5,-.5,.5,.5],128,("relief_local",))
                    g, _ = self.slot(s)
                    s.state["views"][v["id"]] = v
                    got = self.deliver(s,g,v,verdict="supported_partial_residue")
                    self.assertEqual(got["reason"],reason)
                finally:
                    close(s)

    def test_calibrated_geometry_without_template_and_unreturned_source(self):
        s = self.create(); self.addCleanup(close,s)
        g, ev = self.slot(s)
        got = self.deliver(s,g,ev)
        self.assertEqual(got["reason"],"no_host_bound_template")
        with self.assertRaisesRegex(ValueError,"Unreturned source"):
            s.dispatch("verify_hypothesis",self.request(g,ev["id"],source_ids=["not-retrieved"])["args"])

    def test_provenance_bound_cpu_score_is_invariant_to_model_verdict(self):
        pilot = self.create(root=self.p/"pilot")
        g, ev = self.slot(pilot)
        box = crop_pixels(self.mesh,ev,g["canonical_rect"])
        x0,y0,x1,y1 = box
        cam = Camera(**ev["camera"])
        y,x = np.mgrid[y0:y1,x0:x1]
        xyz = cam.unproject((x+.5)/cam.width,(y+.5)/cam.height,np.zeros_like(x))
        # Draw templates independently from the declared analytic geometry:
        # horizontal ground-truth groove and rotated foil; no scored depth read.
        common=dict(glyph_id=g["id"],view_id=ev["id"],mesh_sha256=self.mesh.hash,
             view_raw_sha256=ev["raw_sha256"],glyph_faces_sha256=g["face_mask_sha256"],
             crop_xyxy=box,camera_sha256=camera_digest(ev),threshold_mm=.045,reference="analytic fixture, fixed before score")
        templates=[dict(common,candidate_text="木",mask=np.abs(xyz[...,1])<.13),
                   dict(common,candidate_text="未",mask=np.abs(xyz[...,0])<.13),
                   dict(common,candidate_text="末",mask=np.abs(xyz[...,0])<.13,
                        view_raw_sha256="0"*64)]
        close(pilot)
        s = self.create(templates=templates); self.addCleanup(close,s)
        g, ev = self.slot(s)
        self.adapter.actions = [
            action("recall",view_id=ev["id"]),
            self.request(g,ev["id"],verdict="rejected_intact_conflict",residue_recall=0.),
            self.request(g,ev["id"],verdict="supported_partial_residue",residue_recall=1.),
            self.request(g,ev["id"],candidate_text="未",verdict="supported_partial_residue"),
            self.request(g,ev["id"],candidate_text="末",verdict="supported_partial_residue")]
        s.run(5)
        reports = [e["result"] for e in s.ledger.trace()][1:]
        self.assertEqual(reports[0],reports[1])
        self.assertEqual(reports[0]["status"],"host_scored_diagnostic")
        self.assertEqual(reports[0]["diagnostic_metrics"]["verdict"],"supported_partial_residue")
        self.assertEqual(reports[2]["diagnostic_metrics"]["verdict"],"rejected_intact_conflict")
        self.assertEqual(reports[3]["reason"],"template_evidence_binding_mismatch")
        self.assertTrue(all(not r["repair_authorized"] for r in reports))
        self.assertEqual(s.state["glyphs"][g["id"]]["observed_text"],"永")
        self.assertTrue(self.mesh.intact())
        raw = s.out/ev["raw"]
        raw.write_bytes(raw.read_bytes()+b"changed")
        with self.assertRaisesRegex(ValueError,"DIGEST_MISMATCH"):
            s.dispatch("verify_hypothesis",self.request(g,ev["id"])["args"])

    def test_equal_pixel_menu_binds_both_candidates_through_real_inspect(self):
        a = dict(view_id="target", bbox_1000=[200,200,700,700], resolution=100,
                 modes=["relief_local","raking_light"])
        b = dict(a,bbox_1000=[300,300,800,800])
        high = dict(a,resolution=160)
        pilot = self.create(root=self.p/"menu-plan")
        self.addCleanup(close,pilot)
        glyph,_ = self.slot(pilot)
        rows, planned = [], []
        for j, spec in enumerate((a,b,high)):
            view = pilot.engine.render(
                f"preflight_{j}", "front", pilot.engine.locate(pilot.view("target"),spec["bbox_1000"])[0],
                spec["resolution"], tuple(spec["modes"]))
            selector = relief_evidence_id(view)
            planned.append((selector,view))
            box = crop_pixels(self.mesh,view,glyph["canonical_rect"])
            x0,y0,x1,y1 = box
            cam = Camera(**view["camera"])
            y,x = np.mgrid[y0:y1,x0:x1]
            xyz = cam.unproject((x+.5)/cam.width,(y+.5)/cam.height,np.zeros_like(x))
            common = dict(glyph_id=glyph["id"],view_evidence_id=selector,mesh_sha256=self.mesh.hash,
                          view_raw_sha256=view["raw_sha256"],glyph_faces_sha256=glyph["face_mask_sha256"],
                          crop_xyxy=box,camera_sha256=camera_digest(view),threshold_mm=.045,
                          reference="analytic groove and rotated foil")
            rows.extend([dict(common,candidate_text="木",mask=np.abs(xyz[...,1])<.13),
                         dict(common,candidate_text="未",mask=np.abs(xyz[...,0])<.13)])
        self.assertNotEqual(planned[0][0],planned[1][0])
        # Solid numerical comparison cannot change threshold per candidate or zoom.
        for row_no in (1,2):
            altered = [dict(r) for r in rows]
            altered[row_no]["threshold_mm"] += .01
            with self.assertRaisesRegex(ValueError,"INCONSISTENT_GLYPH_THRESHOLD"):
                ReliefTemplates(altered)

        def replay(tag, spec, extra=False):
            s = self.create(root=self.p/tag,templates=rows)
            self.addCleanup(close,s)
            glyph,_ = self.slot(s)
            vid = "v0002" if extra else "v0001"
            self.adapter.actions = ([action("recall",view_id="target")] if extra else []) + [
                action("inspect",**spec),self.request(glyph,vid),
                self.request(glyph,vid,candidate_text="未")]
            s.run(len(self.adapter.actions))
            events = s.ledger.trace()
            self.assertEqual(events[-3]["result"]["view_id"],vid)
            self.assertTrue(any(o["view_id"]==vid and o["mode"]=="relief_local"
                                for o in events[-2]["observations"]))
            return s.view(vid),events[-2:]

        v_a, ev_a = replay("a",a)
        v_a2, ev_a2 = replay("a-extra-turn",a,extra=True)
        v_b, ev_b = replay("b",b)
        light, ev_light = replay("a-relit",dict(a,azimuth_deg=180))
        for (view,events),(selector,_) in zip(
                [(v_a,ev_a),(v_a2,ev_a2),(v_b,ev_b),(light,ev_light)],
                [planned[0],planned[0],planned[1],planned[0]]):
            self.assertEqual(relief_evidence_id(view),selector)
            self.assertEqual(sum(o["pixels"] for o in events[0]["observations"]),20000)
            for event,verdict in zip(events,("supported_partial_residue","rejected_intact_conflict")):
                result=event["result"]
                self.assertEqual(result["status"],"host_scored_diagnostic")
                self.assertEqual(result["diagnostic_metrics"]["verdict"],verdict)
                self.assertFalse(result["repair_authorized"])
                self.assertEqual(result["evidence"]["threshold_mm"],.045)
        self.assertNotEqual(v_a["id"],v_a2["id"])
        self.assertEqual([e["result"] for e in ev_a],[e["result"] for e in ev_a2])
        self.assertEqual([e["result"] for e in ev_a],[e["result"] for e in ev_light])
        self.assertNotEqual(v_a["image_sha256"]["raking_light"],light["image_sha256"]["raking_light"])

        for tag,spec,reason in (
            ("oblique",dict(a,yaw_deg=25),"view_does_not_cover_aligned_slot"),
            ("sub-slot",dict(a,bbox_1000=[420,420,580,580]),"view_does_not_cover_aligned_slot"),
            ("unsealed",dict(a,bbox_1000=[250,250,750,750]),"no_host_bound_template"),
        ):
            _,events = replay(tag,spec)
            for event in events:
                self.assertEqual(event["result"]["reason"],reason)
                self.assertFalse(event["result"]["repair_authorized"])

        # Different budget, same physical window: the three-pixel relief fit
        # spans less physical distance and can wash out the groove.
        view_high,events_high = replay("a-dense",high)
        self.assertEqual(relief_evidence_id(view_high),planned[2][0])
        self.assertEqual(sum(o["pixels"] for o in events_high[0]["observations"]),51200)
        self.assertEqual(events_high[0]["result"]["status"],"host_scored_diagnostic")
        self.assertEqual(events_high[0]["result"]["diagnostic_metrics"]["verdict"],
                         "inconclusive_over_abraded")
        coarse = ev_a[0]["result"]["evidence"]
        dense = events_high[0]["result"]["evidence"]
        self.assertGreater(dense["source_mesh_hit_samples"],coarse["source_mesh_hit_samples"])
        self.assertLessEqual(dense["unique_source_faces_in_slot"],dense["source_mesh_hit_samples"])
        for ev in (coarse,dense):
            contract = ev["legacy_sampling"]
            self.assertEqual(contract["closing_window_px"],3)
            self.assertAlmostEqual(contract["minimum_sampled_carved_mm2"],
                                   28*np.prod(contract["pitch_mm"]))
        self.assertAlmostEqual(coarse["legacy_sampling"]["minimum_sampled_carved_mm2"] /
                               dense["legacy_sampling"]["minimum_sampled_carved_mm2"],2.56)
        corrupt = copy.deepcopy(v_a)
        corrupt["image_sha256"]["relief_local"] = "0"*64
        self.assertNotEqual(relief_evidence_id(corrupt),planned[0][0])


if __name__ == "__main__":
    unittest.main()
