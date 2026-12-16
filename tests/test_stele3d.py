import base64, hashlib, io, json, os, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from stele3d.adapter import Mock,Qwen
from stele3d.agent import Survey,rect_iou
from stele3d.cli import font_default
from stele3d.engine import Engine
from stele3d.evaluate import edit_counts,evaluate
from stele3d.geometry import Mesh,Camera,sha_file
from stele3d.policy import validate
from stele3d.report import export
from stele3d.retrieval import Corpus
from stele3d.synthetic import make


def cfg(**kwargs):
    return dict(arm="B6",model="mock-test",max_calls=60,max_seconds=240,max_pixels=30_000_000,
        max_tokens=0,tiles=1,overview_resolution=128,min_resolution=100,fixed_resolution=320,
        atlas_resolution=640,max_images_turn=6,**kwargs)

def close(s):
    s.ledger.db.close();s.ledger.lock.close()


class TestStele(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)
        self.asset=self.p/"box.ply"
        trimesh.creation.box(extents=(4,5,.2)).export(self.asset)
        self.mesh=Mesh(self.asset,"mm")

    def test_positive_axis_and_frontmost_bary(self):
        e=Engine(self.mesh,self.p/"run")
        cam=self.mesh.camera("front",res=180)
        z,f,b=self.mesh.raster(cam)
        y,x=70,60
        self.assertAlmostEqual(float(z[y,x]),.1,7)
        xyz=cam.unproject((x+.5)/cam.width,(y+.5)/cam.height,z[y,x])
        vi=self.mesh.faces[f[y,x]]
        u,v=b[y,x]
        expected=np.array([1-u-v,u,v])@self.mesh.vertices[vi]
        np.testing.assert_allclose(xyz,expected,atol=1e-6)
        self.assertTrue(np.isnan(z[0,0]))
        ev=e.render("base","front",res=200)
        rect,ff,bary,bounds=e.locate(ev,[220,310,710,670])
        for i in range(3):
            ev=e.render(f"zoom{i}","front",rect=rect,res=160*(i+1))
            rt,*_=e.locate(ev,[0,0,1000,1000])
            np.testing.assert_allclose(rt,rect,atol=1e-10)
        profile=e.profile(ev,[[200,500],[800,500]],24)
        self.assertTrue(all(abs(d-.1)<1e-6 for d in profile["depth_axis_toward_camera"]))
        self.assertAlmostEqual(profile["hit_fraction"],1)
        ob=e.render("oblique","front",rect=rect,res=288,yaw=20,pitch=13)
        sub,faces,_,bb=e.locate(ob,[250,250,750,750])
        self.assertGreater(len(faces),0)
        self.assertGreater(rect_iou(rect,sub),.1)
        self.assertAlmostEqual(bb[0][2],.1,6)

    def test_invalid_vertex_normals_use_original_triangles_for_shading(self):
        m=self.mesh
        cam=m.camera("front",res=166)
        z,f,b=m.raster(cam)
        m.normals=None
        expected,_=m.color_and_normals(f,b,cam,False)
        m.normals=np.full_like(m.vertices,np.nan)
        got,_=m.color_and_normals(f,b,cam,False)
        self.assertTrue(np.isfinite(got).all())
        np.testing.assert_array_equal(got,expected)
        m.normals[:]=0
        np.testing.assert_array_equal(m.color_and_normals(f,b,cam,False)[0],expected)
        new=m.raster(cam)
        for a,c in zip((z,f,b),new):
            np.testing.assert_array_equal(a,c)
        self.assertTrue(m.intact())

    def test_actual_open_hole_and_v_groove(self):
        m=trimesh.Trimesh(vertices=[[-2,-1,0],[-2,1,0],[0,-1,-1],[0,1,-1],[2,-1,0],[2,1,0]],
            faces=[[0,2,1],[1,2,3],[2,4,3],[3,4,5]],process=False)
        f=self.p/"groove.ply";m.export(f)
        m=Mesh(f,"model_unit")
        e=Engine(m,self.p/"groove")
        ev=e.render("base","front",res=160)
        pr=e.profile(ev,[[40,500],[960,500]],101)
        self.assertEqual(pr["unit"],"model_unit")
        self.assertGreater(pr["hit_fraction"],.98)
        self.assertAlmostEqual(min(pr["depth_axis_toward_camera"]),-.5,6)
        m=trimesh.Trimesh(vertices=[[0,0,0],[2,0,0],[2,2,0],[0,2,0]],faces=[[0,1,2]],process=False)
        f=self.p/"hole.ply";m.export(f);m=Mesh(f)
        z,f,_=m.raster(m.camera("front",res=140))
        self.assertEqual(f[20,20],-1)
        self.assertTrue(np.isnan(z[20,20]))
        self.assertGreater(f[120,120],-1)

    def test_multinode_and_scaled_units(self):
        s=trimesh.Scene()
        s.add_geometry(trimesh.creation.box(),node_name="a",geom_name="g0")
        tran=np.eye(4); tran[0,3]=5.;tran[0,0]=-1
        s.add_geometry(trimesh.creation.box(),node_name="b",geom_name="g1",transform=tran)
        p=self.p/"scene.glb";p.write_bytes(s.export(file_type="glb"))
        m=Mesh(p,"mm",10.)
        self.assertEqual(len(m.manifest()["parts"]),2)
        self.assertAlmostEqual(float(np.ptp(m.vertices[:,0])),60.)
        z,f,b=m.raster(m.camera("front",res=128))
        self.assertGreater(len(np.unique(f[f>=0])),2)
        with self.assertRaises(ValueError):Mesh(p,"model_unit",2.)

    def test_static_is_a_literal_crop(self):
        e=Engine(self.mesh,self.p/"atlas")
        full=e.render("atlas","front",res=480,modes=["neutral","rubbing"])
        rect,*_=e.locate(full,[250,250,750,750])
        ev=e.render("crop","front",rect=rect,res=900,modes=["neutral","rubbing"],static_atlas=full)
        self.assertEqual(ev["provenance"],"static_atlas_crop")
        W,H=full["camera"]["width"],full["camera"]["height"]
        expected=(int(W*.25),int(H*.25),int(np.ceil(W*.75)),int(np.ceil(H*.75)))
        a=Image.open(e.out/full["images"]["rubbing"]).crop(expected)
        b=Image.open(e.out/ev["images"]["rubbing"])
        # Cropping floors/ceilings with floating windows can add a boundary pixel;
        # recover exact corresponding integer offsets from the camera receipt.
        fc=Camera(**full["camera"]); cc=Camera(**ev["camera"])
        left,_,_,top=fc.window; cl,_,_,ct=cc.window
        x=round((cl-left)/fc.pitch[0]); y=round((top-ct)/fc.pitch[1])
        a=Image.open(e.out/full["images"]["rubbing"]).crop((x,y,x+b.width,y+b.height))
        np.testing.assert_array_equal(a,b)

    def test_resume_and_strict_glyph_contract(self):
        out=self.p/"mock"; s=Survey(self.mesh,out,Mock(),cfg())
        state=s.run(7)
        self.assertEqual(state["status"],"running")
        close(s)
        s=Survey(self.mesh,out,Mock(),cfg())
        state=s.run()
        self.assertEqual(state["status"],"surveyed")
        self.assertEqual(len(s.pending()),0)
        trace=s.ledger.trace(); kinds=[x["result"] for x in trace]
        self.assertIn("PREMATURE_FINISH",kinds[0]["error"])
        self.assertIn("UNKNOWN_VIEW",kinds[1]["error"])
        self.assertIn("DUPLICATE_REQUEST",kinds[3]["error"])
        self.assertEqual(len(state["profiles"]),1)
        reg=next(iter(state["regions"]))
        vol=state["regions"][reg]["view_id"]
        self.assertIsNotNone(vol)
        s.register({"region_id":reg,"view_id":vol,"status":"text","glyphs":[{
            "bbox_1000":[420,425,590,590],"observed_text":"乘","confidence_class":"observed_clear"}]})
        with self.assertRaisesRegex(ValueError,"Overlapping glyph"):
            s.register({"region_id":reg,"view_id":vol,"status":"text","glyphs":[{
                "bbox_1000":[420,425,590,590],"observed_text":"乘","confidence_class":"observed_clear"}]})
        rep=export(out,self.mesh,state,trace)
        self.assertEqual(len(rep["glyphs"]),1)
        mask=out/rep["glyphs"][0]["face_mask"]
        with np.load(mask) as f: self.assertGreater(len(f["face_id"]),0)
        self.assertEqual(sha_file(self.asset),self.mesh.hash)
        close(s)
        with self.assertRaisesRegex(ValueError,"contract changed"):
            Survey(self.mesh,out,Mock(),{**cfg(),"model":"different"})

    def test_budget_and_registration_rejects_angled_and_wrong_source(self):
        settings=cfg();settings["max_calls"]=1
        s=Survey(self.mesh,self.p/"budget",Mock(),settings)
        self.assertEqual(s.run()["status"],"partial_budget_exhausted")
        e=s.observe({"region_id":"front_1_1","yaw_deg":20,"resolution":240})
        with self.assertRaisesRegex(ValueError,"frontal"):
            s.register({"region_id":"front_1_1","view_id":e["view_id"],"status":"non_text"})
        e=s.observe({"region_id":"front_1_1","resolution":240})
        with self.assertRaisesRegex(ValueError,"Unreturned source"):
            s.register({"region_id":"front_1_1","view_id":e["view_id"],"status":"text","glyphs":[{
                "bbox_1000":[200,200,400,400],"candidates":[{"text":"唐","source_ids":["forged"]}]}]})
        close(s)

    def test_lanting_corpus_search_finds_yonghe_and_title(self):
        corpus_path = Path(__file__).resolve().parents[1] / "configs" / "corpus" / "stele_corpus.jsonl"
        c = Corpus(corpus_path, "R1", "demo")
        for query in ("永和九年", "蘭亭集序", "永和 山陰"):
            hits = c.search(query, 3)
            self.assertTrue(hits)
            self.assertTrue(any("兰亭" in d["title"] or "蘭亭" in d["title"] for d in hits), query)

    def test_invalid_action_and_retrieval(self):
        for action in ({"tool":"shell","args":{"x":"ls"}},
             {"tool":"inspect","args":{"region_id":"front","resolution":True}},
             {"tool":"inspect","args":{"view_id":"front","bbox_1000":[1,8,0,9]}},
             {"tool":"inspect","args":{"region_id":"front","modes":["texture"],"path":"/tmp/file"}},
             {"tool":"inspect","args":{"region_id":"front","yaw_deg":float("nan")}}):
            with self.assertRaises(ValueError):validate(action)
        p=self.p/"approved.jsonl"
        p.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in [
            {"text":"天地玄黃","id":"same","asset_id":"A","url":"https://example.com/a","edition":"1"},
            {"text":"天地有餘","id":"other","asset_id":"B","url":"https://example.com/b","edition":"2"}]),encoding="utf-8")
        c=Corpus(p,"R2","A")
        self.assertEqual([x["id"] for x in c.search("天地",5)],["other"])

    def test_synthetic_separated_and_evaluate(self):
        if not Path(font_default()).is_file():self.skipTest("CJK font unavailable")
        p=make(self.p/"input",self.p/"gt",font_default(),seed=9,rows=2,cols=2,grid=72)
        gt=json.loads((self.p/"gt"/"gt.json").read_text())
        self.assertEqual(len(gt["glyphs"]),4)
        self.assertEqual(set(x.name for x in p.parent.iterdir()),{"input.ply"})
        self.assertEqual(gt["mesh_sha256"],sha_file(p))
        m=Mesh(p,"mm")
        s=Survey(m,self.p/"s",Mock(),cfg())
        rep=export(s.out,m,s.run(),s.ledger.trace())
        met=evaluate(rep,gt)
        self.assertEqual(met["cer"],1.)
        self.assertEqual(met["gt_center_region_coverage"],1.)
        self.assertTrue(met["mock_not_ocr"])
        self.assertEqual(edit_counts("天地","天乙"),(1,1,0,0))
        close(s)

    def test_http_native_returns_exact_new_png_and_linked_tool_id(self):
        received=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append(body)
                text=body["messages"][-1]["content"][0]["text"]
                ctx=json.loads(text.split(": ",1)[1])
                if len(received)==1:
                    call={"name":"inspect","arguments":json.dumps({"region_id":ctx["pending"][0]["id"],
                        "resolution":256,"modes":["rubbing","normal_rgb"]})}
                else: call={"name":"finish","arguments":"{}"}
                reply={"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[
                    {"type":"function","id":"call_"+str(len(received)),"function":call}]}}],
                    "usage":{"prompt_tokens":82}}
                self.send_response(200);self.end_headers();self.wfile.write(json.dumps(reply).encode())
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        th=threading.Thread(target=server.serve_forever,daemon=True);th.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        backend=Qwen(f"http://127.0.0.1:{server.server_port}/v1","mock-http",native=True)
        c=cfg();c["max_calls"]=2
        s=Survey(self.mesh,self.p/"native",backend,c)
        s.run()
        second=received[1]["messages"]
        self.assertEqual(second[3]["role"],"tool")
        self.assertEqual(second[3]["tool_call_id"],"call_1")
        self.assertIn("v0001",second[3]["content"])
        expected=(s.out/"evidence/v0001_rubbing.png").read_bytes()
        embedded=[base64.b64decode(it["image_url"]["url"].split(",",1)[1]) for it in second[-1]["content"] if it["type"]=="image_url"]
        self.assertIn(expected,embedded)
        self.assertEqual(s.state["usage"]["prompt_tokens"],164)
        self.assertIn("PREMATURE_FINISH",s.ledger.trace()[1]["result"]["error"])
        close(s)


if __name__=="__main__":unittest.main()
