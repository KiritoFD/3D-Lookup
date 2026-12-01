import tempfile,unittest
from pathlib import Path
import trimesh
from stele3d.active_view import nominate
from stele3d.agent import Survey
from stele3d.adapter import Mock
from stele3d.geometry import Mesh,depth_layer
from stele3d.engine import Engine
from test_stele3d import cfg,close


class TestActiveView(unittest.TestCase):
    def test_occluder_and_negative_flat_surface(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            rear=trimesh.creation.box(extents=(8,10,.3))
            cover=trimesh.creation.box(extents=(1.4,4,.2));cover.apply_translation((0,0,2.7))
            for flavor,mesh in (("cover",trimesh.util.concatenate([rear,cover])),("flat",rear)):
                f=p/(flavor+".ply");mesh.export(f)
                m=Mesh(f,"mm");e=Engine(m,p/flavor)
                fr=e.render("base","front",res=300)
                r=nominate(e,"front",[-3.,-3.8,3.,3.8],[fr],7)
                best=r["candidates"][0]
                self.assertEqual(r["all_previews"],7)
                if flavor=="flat":
                    self.assertEqual((best["yaw_deg"],best["pitch_deg"]),(0,0))
                    self.assertEqual(best["occluded_in_delivered_fraction"],0.)
                else:
                    self.assertNotEqual(best["yaw_deg"],0)
                    self.assertGreater(best["occluded_in_delivered_fraction"],.05)

    def test_depth_layers_do_not_make_occluded_rays_visible(self):
        import numpy as np
        z=np.zeros((40,40))
        z[17:25,17:25]=np.nan
        z[:,20:]=np.where(np.isfinite(z[:,20:]),70,np.nan)
        img,info=depth_layer(z,(1.,1.))
        rgb=np.asarray(img)
        self.assertGreater(info["nearer_pixel_count"],0)
        self.assertTupleEqual(tuple(rgb[1,30]),(232,155,51))
        self.assertTupleEqual(tuple(rgb[20,19]),(25,28,32))
        self.assertEqual(info["far_range"],[0.,0.])

    def test_oblique_anchor_does_not_replace_aligned_coverage_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=p/"mesh.ply"
            trimesh.creation.box(extents=(4,5,.3)).export(f)
            s=Survey(Mesh(f,"mm"),p/"run",Mock(),cfg());s.boot()
            v=s.observe({"region_id":"front_1_1","yaw_deg":24,"resolution":256})["view_id"]
            a={"region_id":"front_1_1","view_id":"overview_front","status":"text","glyphs":[{
                "glyph_view_id":v,"bbox_1000":[370,360,630,640],"observed_text":"甲","confidence_class":"observed_clear"}]}
            with self.assertRaisesRegex(ValueError,"delivered geometric"):s.register(a)
            s.state["seen_modes"][v]=["neutral"]
            g=s.register(a)["glyphs"][0]
            self.assertEqual(s.state["glyphs"][g]["evidence_ids"][0],v)
            self.assertEqual(s.state["glyphs"][g]["coverage_view_id"],"overview_front")
            with self.assertRaisesRegex(ValueError,"frontal view"):s.register({**a,"view_id":v})
            close(s)

if __name__=="__main__":unittest.main()
