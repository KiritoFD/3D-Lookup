import tempfile, unittest
from pathlib import Path
import numpy as np
import trimesh
from stele3d.agent import Survey
from stele3d.adapter import Mock
from stele3d.evaluate import edit_counts
from stele3d.geometry import Mesh
from stele3d.metrics import audit_run, instance_scores, text_quality
from stele3d.report import export
from test_stele3d import cfg, close


class EvaluationContracts(unittest.TestCase):
    def test_visible_abstain_and_hallucination_are_distinct(self):
        refs=[{"text":"甲","order":0},{"text":"乙","order":1,"observability":"fully_erased"},
              {"text":"丙","order":2,"observability":"fully_erased"},{"text":"丁","order":3}]
        hyp=[{"observed_text":"甲"},{"observed_text":None},{"observed_text":"丙"},{"observed_text":"戊"}]
        m=text_quality(refs,hyp,{0:0,1:1,2:2},edit_counts)
        self.assertEqual((m["grounded_correct_non_erased"],m["erased_assertions"],m["explicit_erased_abstentions"],
                          m["missing_non_erased_slots"],m["unmatched_assertions"]),(1,1,1,1,1))
        self.assertEqual(m["erased_abstention_recall"],.5)
        null=text_quality(refs,[],{},edit_counts)
        self.assertIsNone(null["selective_read_accuracy"])
        self.assertEqual(null["erased_slots_omitted"],2)

    def test_damage_does_not_double_count_duplicate_or_ignore_wrong_type(self):
        m=np.ones((10,10),bool)
        a=instance_scores([("crack",m),("void",m)],[("crack",m)])["0.5"]
        self.assertEqual((a["typed"]["tp"],a["typed"]["fp"]),(1,1))
        a=instance_scores([("void",m)],[("crack",m)])["0.5"]
        self.assertEqual(a["agnostic"]["f1"],1.)
        self.assertEqual(a["typed"]["f1"],0.)
        self.assertEqual(instance_scores([("void",m)],[])["0.5"]["typed"]["false_alarms_on_annotated_negative"],1)
        self.assertIsNone(instance_scores([],[])["0.5"]["typed"]["f1"])

    def test_review_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); mesh=p/"box.ply"
            trimesh.creation.box(extents=(4,4,.6)).export(mesh)
            s=Survey(Mesh(mesh),p/"run",Mock(),cfg());s.boot()
            seen=s.state["seen_modes"]
            s.state["seen_views"].append("overview_front")
            seen["overview_front"]=["neutral"]
            r=s.open_review({"view_id":"overview_front","bbox_1000":[200,200,500,500],"kind":"text","question":"一处未明"})
            for row in s.pending():row["status"]="text"
            with self.assertRaisesRegex(ValueError,"open reviews"):s.dispatch("finish",{})
            with self.assertRaises(ValueError):s.close_review({"view_id":"overview_front","review_id":r["review_id"],"decision":"inconclusive","note":"同一张"})
            v=s.observe({"region_id":r["review_id"],"resolution":256,"modes":["raking_light"]})["view_id"]
            a={"view_id":v,"review_id":r["review_id"],"decision":"inconclusive","note":"看不到笔画"}
            with self.assertRaises(ValueError):s.close_review(a)
            seen[v]=["raking_light"]
            s.state["last_seen_step"][v]=s.state["reviews"][r["review_id"]]["opened_step"]
            with self.assertRaises(ValueError):s.close_review(a)
            s.state["last_seen_step"][v]+=1
            self.assertEqual(s.close_review(a)["status"],"inconclusive")
            self.assertEqual(s.dispatch("finish",{})["status"],"surveyed")
            close(s)

    def test_audit_detects_mask_tamper_and_legacy_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); mesh=p/"box.ply"
            trimesh.creation.box(extents=(4,4,.5)).export(mesh)
            class Driver:
                def next(self,ctx,imgs,previous=None):
                    if ctx["steps"]==0: a={"tool":"inspect","args":{"region_id":"front_1_1","resolution":300,"modes":["relief_local"]}}
                    else: a={"tool":"register_findings","args":{"region_id":"front_1_1","view_id":"v0001","status":"text","glyphs":[{
                        "bbox_1000":[200,200,800,800],"observed_text":"甲","confidence_class":"observed_clear"}]}}
                    return a,{}
            settings=cfg(); settings.update(max_calls=2)
            s=Survey(Mesh(mesh),p/"run",Driver(),settings)
            rep=export(s.out,s.mesh,s.run(),s.ledger.trace())
            glyph=rep["glyphs"][0]
            args=(rep,[{"panel":"front","order":0}],[glyph["canonical_rect"]],{0:0},s.out)
            a=audit_run(*args)
            self.assertEqual(a["evidence"]["glyph"]["face_binding_pass_rate"],1.)
            self.assertEqual(a["active_coverage"]["measured_coverage"],1.)
            (s.out/glyph["face_mask"]).write_bytes(b"changed")
            self.assertEqual(audit_run(*args)["evidence"]["glyph"]["face_binding_failure_ids"],[glyph["id"]])
            (s.out/"trace.jsonl").write_text('{"step":1}\n')
            self.assertEqual(audit_run(*args)["status"],"unavailable_legacy_or_empty_trace")
            close(s)


if __name__=="__main__": unittest.main()
