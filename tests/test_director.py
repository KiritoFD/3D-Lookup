import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from stele3d.agent import Survey,ordered_glyphs
from stele3d.director import normalize_survey_action
from stele3d.policy import validate
from stele3d.geometry import Mesh,Camera
from stele3d.cli import font_default
from stele3d.synthetic import make
from stele3d.evaluate import evaluate
from stele3d.report import export
from test_stele3d import cfg,close


def act(tool,**kw): return {"tool":tool,"args":kw}, {"usage":{}}

class Adversary:
    model="test-adversary"
    def next(self,ctx,images,previous=None):
        # Some hosted VLMs reject narrower PNGs even when their long edge is sufficient.
        for _,path in images:
            with Image.open(path) as img:
                if min(img.size)<32: raise AssertionError("thin image was sent without view padding")
        return act("inspect",region_id="front_1_1",modes=["neutral"])

class Fixture:
    model="test-fixed-not-ocr"
    def __init__(self,erased=False,omit=False):
        self.erased=erased; self.omit=omit; self.did_forge=False
    def next(self,ctx,images,previous=None):
        p=ctx["phase"]
        if p in {"damage","fracture"}: return act("skip_damage",reason="test fixture does not score damage")
        if p=="gap":
            return act("assess_gap",candidate_id=ctx["candidate_id"],view_id=ctx["view_id"],
                       decision="unresolved",observed_text=None,reason="test sees possible cover")
        if p=="slot":
            if not self.did_forge:
                self.did_forge=True
                return act("read_slot",glyph_id=ctx["glyph_id"],view_id="overview_front",observed_text="惡",reason="negative test")
            result=None if self.erased else ({"g_00006":"讓","g_00016":"收"} if self.omit else {"g_00006":"收","g_00007":"讓"})[ctx["glyph_id"]]
            return act("read_slot",glyph_id=ctx["glyph_id"],view_id=ctx["view_ids"][0],observed_text=result,reason="fixture, not OCR")
        if ctx["panel"]!="front":
            return act("register_findings",view_id=ctx["view_id"],region_id=ctx["region_id"],status="non_text")
        text=list("冬重張露龍  律張官盈出鳥邇殷翔")
        glyphs=[]
        for pos,char in enumerate(text):
            if self.omit and pos==5: continue
            x=[735,515,295,75][pos//4]; y=[120,330,540,750][pos%4]
            glyphs.append({"bbox_1000":[x,y,x+130,y+120],"observed_text":char.strip() or None,
                "confidence_class":"observed_clear" if char.strip() else "unknown","order_hint":(pos%4)*4+(pos//4)})
        return act("register_findings",view_id=ctx["view_id"],region_id=ctx["region_id"],
            status="text",direction="vertical_right_to_left",glyphs=glyphs)

class TestDirector(unittest.TestCase):
    def test_normalizer_preserves_claims_but_drops_untrusted_advisory_fields(self):
        raw=act("register_findings",region_id="r",view_id="v",status="text",glyphs=[
            {"bbox_1000":[100,100,200,200],"observed_text":"木","confidence_class":"high","order_hint":42,"uncertainty_reason":None}])[0]
        valid=normalize_survey_action(raw)
        self.assertEqual(validate(valid)[1]["glyphs"][0],{"bbox_1000":[100,100,200,200],"observed_text":"木","confidence_class":"observed_partial"})
        self.assertEqual(raw["args"]["glyphs"][0]["order_hint"],42)
        self.assertIsNone(raw["args"]["glyphs"][0]["uncertainty_reason"])
        raw["args"]["glyphs"][0]["uncertainty_reason"]=False
        with self.assertRaisesRegex(ValueError,"Invalid text field"): validate(normalize_survey_action(raw))
        self.assertNotIn("direction",validate(normalize_survey_action(act("register_findings",region_id="r",view_id="v",status="non_text",direction=None,glyphs=[])[0]))[1])
        raw["args"]["glyphs"][0]["confidence_class"]="inferred_from_context"
        with self.assertRaisesRegex(ValueError,"SURVEY_OBSERVED_ONLY"): normalize_survey_action(raw)

    def test_adversary_cannot_rephoto_or_fabricate_progress(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); f=p/"box.ply"
            trimesh.creation.box(extents=(4,5,.2)).export(f)
            s=Survey(Mesh(f,"mm"),p/"run",Adversary(),cfg(director="bounded",slot_limit=4))
            s.run()
            self.assertEqual(s.state["status"],"surveyed_with_unresolved")
            self.assertEqual(len(s.state["glyphs"]),0)
            self.assertEqual(len(s.state["director"]["skipped"]),6)
            self.assertEqual({r["status"] for r in s.state["regions"].values()}, {"unresolved"})
            self.assertEqual(sum("PHASE_ACTION_REQUIRED" in e["result"].get("error","") for e in s.ledger.trace()),12)
            scheduled=[v for v in s.state["views"].values() if v["id"].startswith("v")]
            self.assertEqual(len({v["region_id"] for v in scheduled}),len(scheduled))
            padded=[v for v in scheduled if v["provenance"]=="padded_camera_window"]
            self.assertTrue(padded)
            self.assertGreaterEqual(min(min(v["camera"]["height"],v["camera"]["width"]) for v in padded),32)
            close(s)

    def test_positive_and_erasure_evidence_with_resume_and_exact_samples(self):
        font=font_default()
        if not font: self.skipTest("CJK font unavailable")
        with tempfile.TemporaryDirectory() as d:
            for erased in (False, True):
                root=Path(d)/str(erased); inp=root/"input"; gt=root/"private"
                make(inp,gt,font,seed=141919,rows=4,cols=4,grid=480,challenge=True,
                     cover_fragment=True,erase_behind_cover=erased)
                m=Mesh(inp/"input.ply","mm")
                cfg2=cfg(director="bounded",slot_limit=4)
                reader=Fixture(erased,omit=not erased); path=root/"run"; s=Survey(m,path,reader,cfg2)
                s.run(stop_after=4 if erased else 5)
                self.assertTrue(s.state["director"]["slot_jobs"]["g_00006"]["views"])
                close(s)
                s=Survey(m,path,reader,cfg2);s.run()
                self.assertEqual(s.state["status"],"surveyed_with_unresolved")
                self.assertEqual(len(s.pending()),0)
                if not erased:
                    self.assertEqual([g["status"] for g in s.state["director"]["grid"]["front_1_1"]],["confirmed_oblique"])
                self.assertTrue(any("SLOT_EVIDENCE_MISMATCH" in e["result"].get("error","") for e in s.ledger.trace()))
                self.assertEqual("".join(g["observed_text"] or " " for g in ordered_glyphs(s.state)),
                    "冬重張露龍"+("  " if erased else "收讓")+"律張官盈出鳥邇殷翔")
                for g in s.state["glyphs"].values():
                    if "layout_rect" not in g: continue
                    view=s.view(g["evidence_ids"][0]); cam=Camera(**view["camera"])
                    z,f,b,_=s.engine.raw(view)
                    yy,xx=np.nonzero(f>=0); t=b[yy,xx]
                    tri=m.vertices[m.faces[f[yy,xx]]]
                    xyz=(tri*np.c_[1-t.sum(1),t][:,:,None]).sum(1)
                    np.testing.assert_allclose(xyz,cam.unproject((xx+.5)/cam.width,(yy+.5)/cam.height,z[yy,xx]),atol=3e-6)
                rep=export(path,m,s.state,s.ledger.trace())
                ev=evaluate(rep,json.loads((gt/"gt.json").read_text()),run_dir=path)
                self.assertEqual(ev["text"]["matched_order_accuracy"],1)
                self.assertEqual(ev["grounding"]["local_exact_character_acc"],.875 if erased else 1)
                close(s)

if __name__=="__main__": unittest.main()
