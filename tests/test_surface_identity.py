import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from stele3d.agent import Survey
from stele3d.geometry import Mesh, Camera, sha_file
from stele3d.report import public_report
from stele3d.surface_identity import opposite_camera, evidence
from test_stele3d import cfg, close


class FixtureReader:
    """Protocol test. Distinct symbols stand for a reader's claims, not OCR accuracy."""
    model="surface-fixture-not-ocr"
    def __init__(self):
        self.bound=[]
        self.back_attempts=0

    def next(self,ctx,images,previous):
        phase=ctx["phase"]
        self.bound.append((phase,ctx.get("panel"),tuple(label for label,_ in images)))
        if phase in {"damage","fracture"}:
            return {"tool":"skip_damage","args":{"reason":"Fixture has no damage labels"}},{}
        if phase!="survey":
            raise AssertionError("Unexpected phase "+phase)
        panel=ctx["panel"]
        args={"region_id":ctx["region_id"],"view_id":ctx["view_id"],"status":"non_text"}
        if panel in {"front","back"}:
            args.update(status="text",direction="vertical_right_to_left",
                        glyphs=[{"bbox_1000":[430,430,570,570],"observed_text":{"front":"甲","back":"乙"}[panel]}])
            if panel=="back" and ctx.get("opposite_surface_support"):
                self.back_attempts+=1
                if self.back_attempts==2:
                    args["glyphs"][0]["bbox_1000"]=[767,445,803,555]
        return {"tool":"register_findings","args":args},{}


class TestOppositeSurface(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)

    def coarse_sheet(self,variant):
        v=np.array([[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]],float)
        f=np.array([[0,1,2],[0,2,3]])
        if variant=="double":
            v=np.r_[v,v-[0,0,.8]]
            f=np.r_[f,f[:,::-1]+4]
        if variant=="small_back":
            v=np.r_[v,[[-1.4,-.25,-.10],[-1,-.25,-.10],[-1,.25,-.10],[-1.4,.25,-.10]]]
            f=np.r_[f,f[:,::-1]+4]
        if variant=="reversed":
            f=f[:,::-1]
        path=self.root/(variant+".ply")
        trimesh.Trimesh(vertices=v,faces=f,process=False).export(path)
        return Mesh(path,"mm")

    def survey(self,variant,enabled=True,stop_after=None):
        mesh=self.coarse_sheet(variant)
        reader=FixtureReader()
        path=self.root/(variant+"_run_"+str(enabled))
        s=Survey(mesh,path,reader,cfg(director="bounded",slot_limit=0,surface_dedup=enabled))
        s.run(stop_after)
        return s,reader,path

    def test_one_sheet_alias_never_sent_and_resume_verifies_receipt(self):
        old,r,_=self.survey("single",False)
        self.assertEqual({g["panel"] for g in old.state["glyphs"].values()},{"front","back"})
        close(old)
        new,r,p=self.survey("single")
        self.assertEqual(new.state["regions"]["back_1_1"]["status"],"surface_alias")
        self.assertEqual({g["panel"] for g in new.state["glyphs"].values()},{"front"})
        self.assertFalse(any(p=="back" for _,p,_ in r.bound))
        report=public_report(new.mesh,new.state,new.ledger.trace())
        self.assertEqual(report["coverage"]["non_independent_regions"],["back_1_1"])
        rec=next(iter(new.state["surface_checks"].values()))
        self.assertEqual(sha_file(p/rec["opposite_raw"]),rec["opposite_raw_sha256"])
        m=new.mesh; settings=new.settings; close(new)
        with (p/rec["opposite_raw"]).open("ab") as out: out.write(b"tamper")
        again=Survey(m,p,FixtureReader(),settings)
        with self.assertRaisesRegex(ValueError,"opposite-surface proof"):
            again.boot()
        close(again)

    def test_genuine_two_faces_and_mixed_patch_are_kept(self):
        s,r,_=self.survey("double")
        self.assertEqual(s.state["surface_identity"]["status"],"insufficient_shared_surfaces_keep_both")
        self.assertEqual({g["observed_text"] for g in s.state["glyphs"].values()},{"甲","乙"})
        close(s)
        s,r,_=self.survey("small_back")
        self.assertEqual(s.state["surface_identity"]["shadow_panel"],"back")
        self.assertEqual(r.back_attempts,2)
        self.assertTrue(any("OPPOSITE_SURFACE_ALIAS" in e["result"].get("error","") for e in s.ledger.trace()))
        g=[g for g in s.state["glyphs"].values() if g["panel"]=="back"]
        self.assertEqual(len(g),1)
        self.assertEqual(g[0]["bbox_1000"],[767,445,803,555])
        from PIL import Image
        v=s.view(g[0]["evidence_ids"][0])
        self.assertGreater(v["opposite_excluded_pixels"],90_000)
        mode="relief_local"
        shown=np.asarray(Image.open(s.out/v["images"][mode]))
        full=np.asarray(Image.open(s.out/v["unmasked_display"][mode]["path"])).copy()
        masks=s.surface_masks(v)
        alias=masks["source"]|masks["coincident_ambiguous"]
        self.assertTrue(np.all(shown[alias]==[111,118,132]))
        np.testing.assert_array_equal(shown[masks["distinct"]],full[masks["distinct"]])
        self.assertTrue(np.all(s.engine.raw(v)[1][alias]>=0))
        close(s)

    def test_reversed_winding_switches_owner_no_front_hardcoding(self):
        s,r,_=self.survey("reversed")
        self.assertEqual(s.state["surface_identity"]["owner_panel"],"back")
        self.assertEqual(s.state["regions"]["front_1_1"]["status"],"surface_alias")
        self.assertFalse(any(p=="front" for _,p,_ in r.bound))
        close(s)

    def test_exact_opposite_camera_even_on_offcenter_rotated_crop(self):
        cam=Camera("front",[2,4,6],[0,1,0],[-1,0,0],[0,0,1],[-7,2,3,9],41,23)
        flipped=opposite_camera(cam)
        w=cam.unproject(np.array([.073,.77]),np.array([.2,.3]),[1.,-3.])
        p,q=cam.project(w),flipped.project(w)
        np.testing.assert_allclose(p[:,0],1-q[:,0])
        np.testing.assert_allclose(p[:,1],q[:,1])
        np.testing.assert_allclose(p[:,2],-q[:,2])
        masks=evidence(np.array([[-1.,-1.,-1.]]),np.array([[3,3,3]]),
                       np.array([[1.,1.,1.000001]]),np.array([[3,4,4]]),1.)
        self.assertEqual([int(m.sum()) for m in masks.values()],[1,1,1])


if __name__=="__main__":
    unittest.main()
