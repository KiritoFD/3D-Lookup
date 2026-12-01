from pathlib import Path
import tempfile,unittest
import numpy as np
from PIL import Image
import trimesh
from stele3d.agent import Survey
from stele3d.adapter import Mock
from stele3d.engine import Engine
from stele3d.geometry import Mesh,local_relief,validity_colors
from stele3d.groove import trace_groove
from stele3d.director import hole_candidates
from stele3d.policy import validate
from test_stele3d import cfg,close


class TestDamage(unittest.TestCase):
    def test_validity_colors_and_local_relief_preserve_voids(self):
        mask=np.zeros((51,51),bool);mask[4:47,4:47]=True;mask[20:24,20:24]=False
        zz=np.tile(np.sin(np.arange(51.)/25),(51,1)); zz[:,33:35]-=.4
        zz[~mask]=np.nan
        r=local_relief(zz,np.zeros_like(zz))
        self.assertTrue(np.isnan(r[22,22]))
        self.assertTrue(np.isfinite(r[15,33]))
        self.assertGreater(r[15,33]-r[15,30],.18)
        rgb=validity_colors(mask)
        self.assertTupleEqual(tuple(rgb[22,22]),(230,44,150))
        self.assertTupleEqual(tuple(rgb[2,2]),(25,28,32))

    def test_crack_measures_continuous_narrow_channel_not_background(self):
        y,x=np.indices((250,220)); center=100+(y-100)*.06
        v=np.exp(-.5*((x-center)/1.25)**2)*.72+np.sin(x/20)*.02
        p=trace_groove(v,[[440,70],[490,920]],12)
        self.assertGreater(p["strong_section_fraction"],.9)
        self.assertTrue(1.5<p["median_width_px"]<5.)
        with self.assertRaises(ValueError):trace_groove(np.zeros_like(v),[[440,70],[490,920]],12)
        with self.assertRaises(ValueError):trace_groove(np.full_like(v,np.nan),[[440,70],[490,920]],12)

    def test_missing_surface_requires_displayed_validity_and_enclosure(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            verts=[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],[-.2,-.2,0],[.2,-.2,0],[.2,.2,0],[-.2,.2,0]]
            faces=[[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
            mesh=root/"ring.ply";trimesh.Trimesh(vertices=verts,faces=faces,process=False).export(mesh)
            s=Survey(Mesh(mesh),root/"run",Mock(),cfg())
            s.boot()
            v=s.observe({"region_id":"front_1_1","resolution":240,"modes":["relief_local","validity"]})["view_id"]
            s.state["seen_views"].append(v)
            s.state["seen_modes"][v]=["relief_local"]
            poly=[[423,423],[577,423],[577,577],[423,577]]
            a={"view_id":v,"items":[{"polygon_1000":poly,"damage_status":"missing_surface"}]}
            with self.assertRaisesRegex(ValueError,"validity"):s.register_damage(a)
            s.state["seen_modes"][v].append("validity")
            proposals=hole_candidates(s.engine,s.view(v))
            self.assertEqual(len(proposals),1)
            g,_,_=s.engine.damage_geometry(s.view(v),proposals[0]["polygon_1000"])
            self.assertGreater(g["enclosed_miss_count"]/g["pixel_count"],.8)
            self.assertEqual(len(s.register_damage(a)["damage_ids"]),1)
            wrong={"view_id":v,"items":[{"polygon_1000":[[0,0],[20,0],[20,20],[0,20]],"damage_status":"missing_surface"}]}
            with self.assertRaisesRegex(ValueError,"enclosed"):s.register_damage(wrong)
            close(s)


if __name__=="__main__":unittest.main()
