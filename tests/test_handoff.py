import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from stele3d.adapter import Mock
from stele3d.agent import Survey
from stele3d.geometry import Mesh,sha_file
from stele3d.handoff import build,preview,check_native
from stele3d.report import dump,export
from test_stele3d import cfg,close


class HoleReader(Mock):
    model="fixture-geometry-not-ocr"
    def next(self,ctx,images,previous=None):
        actions=[
            {"tool":"inspect","args":{"region_id":"front_1_1","resolution":384,"modes":["relief_local","validity"]}},
            {"tool":"register_damage","args":{"view_id":"v0001","items":[
                {"damage_status":"missing_surface","polygon_1000":[[395,395],[605,395],[605,605],[395,605]]}]}},
            {"tool":"register_findings","args":{"region_id":"front_1_1","view_id":"v0001","status":"non_text"}}]
        if ctx["steps"]<len(actions): return actions[ctx["steps"]],{"usage":{}}
        return super().next(ctx,images,previous)


class TestHandoff(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        path=self.root/"input.ply"
        v=np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]])
        faces=[[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
        trimesh.Trimesh(vertices=np.c_[v,.10*v[:,0]-.05*v[:,1]],faces=faces,process=False).export(path)
        self.mesh=Mesh(path,"mm")
        self.run=self.root/"run"
        s=Survey(self.mesh,self.run,HoleReader(),cfg())
        s.run()
        self.survey=export(self.run,self.mesh,s.state,s.ledger.trace())
        close(s)

    def test_native_binding_and_harmonic_plane_no_overwrite(self):
        t=self.root/"packet"
        r=build(self.mesh,self.run,t); j=r["jobs"][0]
        self.assertEqual(j["native_patch"]["status"],"seat_candidate_only")
        self.assertEqual(j["native_patch"]["seam_vertices"],4)
        self.assertIs(r["policy"]["mesh_write_authorized"],False)
        dst=self.root/"preview.npz"
        x=preview(t,j["job_id"],dst)
        self.assertGreater(x["generated_samples"],500)
        self.assertEqual(x["measured_samples_overwritten"],0)
        with np.load(dst,allow_pickle=False) as p:
            xyz=p["xyz_source"]
            np.testing.assert_allclose(xyz[:,2],.10*xyz[:,0]-.05*xyz[:,1],atol=1e-6)
            row,col=p["row"],p["col"]
        with np.load(t/j["data"],allow_pickle=False) as g:
            self.assertTrue(np.all(g["state"][row,col]==3))
            self.assertFalse(g["preserve"][row,col].any())
            seam=g["seam_vertex_ids"]
            coords=g["seam_vertices_canonical"]
            original=g["context_vertex_ids"][g["context_faces"]]
        direction=1
        a,b=int(seam[0]),int(seam[1])
        if any((a,b)==tuple(pair) for face in original for pair in zip(face,np.roll(face,-1))): direction=-1
        faces=np.array([[i,(i+direction)%len(seam),len(seam)] for i in range(len(seam))])
        candidate=self.root/"candidate.npz"
        args={"source_mesh_sha256":self.mesh.hash,"packet_sha256":sha_file(t/"handoff.json"),
              "job_data_sha256":j["data_sha256"],"job_id":j["job_id"],"seam_vertex_ids":seam,
              "new_vertices_canonical":coords.mean(0,keepdims=True),"faces":faces}
        np.savez(candidate,**args)
        self.assertEqual(check_native(t,j["job_id"],candidate)["source_geometry_replaced"],0)
        np.savez(candidate,**{**args,"new_vertices_canonical":coords.mean(0,keepdims=True)+[0,0,8]})
        with self.assertRaisesRegex(ValueError,"depth corridor"): check_native(t,j["job_id"],candidate)
        np.savez(candidate,**{**args,"replacement_vertices":self.mesh.vertices})
        with self.assertRaisesRegex(ValueError,"additive patch"): check_native(t,j["job_id"],candidate)
        np.savez(candidate,**{**args,"seam_vertex_ids":seam[::-1]})
        with self.assertRaisesRegex(ValueError,"ordered seam"): check_native(t,j["job_id"],candidate)
        with (t/j["data"]).open("ab") as f: f.write(b"broken")
        with self.assertRaisesRegex(ValueError,"hash mismatch"): preview(t,j["job_id"],self.root/"another.npz")
        self.assertTrue(self.mesh.intact())

    def test_modified_claim_and_source_are_not_trusted(self):
        self.survey["damage_candidates"][0]["damage_status"]="suspected_crack"
        dump(self.run/"survey.json",self.survey)
        with self.assertRaisesRegex(ValueError,"last accepted"): build(self.mesh,self.run,self.root/"bad")
        self.survey["mesh_sha256"]="0"*64
        dump(self.run/"survey.json",self.survey)
        with self.assertRaisesRegex(ValueError,"mesh binding mismatch"): build(self.mesh,self.run,self.root/"bad")
        self.assertFalse((self.root/"bad").exists())

    def test_unfinished_and_tampered_packets_do_not_authorize_preview(self):
        self.survey["completion_status"]="paused_transport"
        dump(self.run/"survey.json",self.survey)
        t=self.root/"packet"
        r=build(self.mesh,self.run,t); j=r["jobs"][0]
        self.assertEqual(j["action"],"diagnostic_only")
        with self.assertRaisesRegex(ValueError,"does not authorize"): preview(t,j["job_id"],self.root/"preview.npz")
        self.assertEqual(r["reacquisition_requests"][0]["query"],"confirm_sheet_or_occluder")

if __name__=="__main__":unittest.main()
