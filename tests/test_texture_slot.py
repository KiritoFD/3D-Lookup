import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from stele3d.agent import Survey
from stele3d.geometry import Mesh
from stele3d.metrics import audit_run
from stele3d.report import export
from test_stele3d import cfg, close


class Reader:
    model="texture-slot-fixture"

    def __init__(self,result):
        self.result=result
        self.count=0

    def next(self,ctx,images,previous):
        phase=ctx["phase"]
        a=lambda tool,**args:({"tool":tool,"args":args},{})
        if phase=="slot":
            self.count+=1
            assert len(images)==2 and "mode=texture" in images[0][0]
            return a("read_slot",glyph_id=ctx["glyph_id"],view_id=ctx["view_ids"][0],
                     observed_text=self.result,reason="fixture output")
        if phase=="survey":
            args={"region_id":ctx["region_id"],"view_id":ctx["view_id"],"status":"non_text"}
            if ctx["panel"]=="front":
                args.update(status="text",direction="vertical_right_to_left",
                    glyphs=[{"bbox_1000":[250,250,520,540],"observed_text":None}])
            return a("register_findings",**args)
        return a("skip_damage",reason="fixture has no damage labels")


class TestTextureSlot(unittest.TestCase):
    def test_one_crop_resolves_or_preserves_unknown_and_can_be_off(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            v=np.array([[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]])
            f=np.array([[0,1,2],[0,2,3]])
            m=trimesh.Trimesh(vertices=v,faces=f,process=False,vertex_colors=[[80,90,90,255]]*4)
            path=root/"input.ply"; m.export(path)
            mesh=Mesh(path)
            for i,(variant,val) in enumerate((("off",None),("raw",None),("contrast","一"))):
                a=Reader(val)
                out=root/str(i)
                s=Survey(mesh,out,a,cfg(director="bounded",slot_limit=1,with_texture=True,texture_slot_zoom=variant))
                try:
                    s.run()
                    self.assertEqual(a.count,int(variant!="off"))
                    st=s.state
                    report=export(out,mesh,st,s.ledger.trace())
                    rec=report["glyphs"][0]
                    self.assertEqual(rec["observed_text"],val)
                    if val is not None:
                        view=s.view(rec["evidence_ids"][0])
                        self.assertEqual(view["geometric_independence"],"same_source_native_resampling")
                        self.assertIn("original_color_display",view)
                        self.assertEqual(rec["layout_bbox_1000"],[250,250,520,540])
                        d=audit_run(report,[],[],{},out)
                        self.assertEqual(d["evidence"]["glyph"]["exact_face_bindings_scored"],1)
                        self.assertFalse(d["evidence"]["glyph"]["face_binding_failure_ids"])
                finally:
                    close(s)


if __name__=="__main__":
    unittest.main()
