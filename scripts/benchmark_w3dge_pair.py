"""Public structured-light before/after clay fixture. No model or semantic claim."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, grey_closing
import trimesh

from stele3d.agent import Survey
from stele3d.geometry import Camera, Mesh, surface_base
from stele3d.hypothesis_evidence import camera_digest, crop_pixels
from stele3d.hypothesis_verify import verify_candidate_glyph

SHA = ("e2a2469791fb8e0b8326c13797164cc64f8332a96bb5b67820988f30479af6e6",
       "33e465f1f55e365f376337a935d33234ab175c8efa4badfc069374f5587d1711")
MARK = "𒑚"  # Candidate ID for annotated wedge 1, not a complete sign.
REGION = np.array([-9., -2.5, 5., 6.5])
# Three anchors of the W3Dge Series 001 SVG Wedge 1 outline, not a mask
# derived from post-scan depths. Use a coarse triangle rather than trace the
# annotation's individual curves. Convert from its outline group to canvas.
TEMPLATE = (np.array([[74.8195,77.1415],[71.2076,96.2334],[113.777,91.3314]]) -
            [2.1849311,28.33241])/[203.5201,132.20714]


class Replay:
    model = "scripted-physical-fixture"
    def next(self,ctx,images,previous=None):
        actions = (
            {"tool":"recall","args":{"view_id":"target","mode":"relief_local"}},
            {"tool":"verify_hypothesis","args":{"glyph_id":"g_00001","view_id":"target",
                                                "candidate_text":MARK}})
        return actions[ctx["steps"]], {"usage":{}}


def bounds(mesh):
    xyz = mesh.vertices+mesh.center
    return xyz.min(0),xyz.max(0)


def sample(mesh):
    cam = Camera("front",(-mesh.center).tolist(),[1,0,0],[0,1,0],[0,0,1],[-22,-14.5,22,14.5],880,580)
    z,f,_ = mesh.raster(cam)
    y,x = np.indices(z.shape)
    return z, (f>=0)&(~mesh.synthetic_hit_mask(f)), (x+.5)/20-22,14.5-(y+.5)/20


def config():
    return dict(arm="B6",model=Replay.model,max_calls=4,max_seconds=180,max_pixels=2000000,
                max_tokens=0,tiles=1,overview_resolution=64,min_resolution=64,
                fixed_resolution=280,atlas_resolution=320,max_images_turn=3)


def setup(s):
    rect=(REGION-np.tile(s.mesh.center[:2],2)).tolist()
    ev=s.engine.render("target","front",rect,280,("relief_local","raking_light","validity"))
    s.state["views"]["target"]=ev
    s.state["overview"]=["target"]
    s.state["regions"]["roi"]={"id":"roi","panel":"front","rect":rect,"status":"unseen","required":True}
    s.register({"region_id":"roi","view_id":"target","status":"text",
                "glyphs":[{"bbox_1000":[0,0,1000,1000],"observed_text":None}]})
    return s.state["glyphs"]["g_00001"],ev


def close(s):
    s.ledger.db.close()
    s.ledger.lock.close()


def run_case(mesh, out, triangle):
    # Prepare exact renderer coordinates and ledger identities before executing
    # a scripted action. Re-render in the scoring run under an immutable contract.
    s=Survey(mesh,out/"bind",Replay(),config())
    try:
        g,v=setup(s)
        box=crop_pixels(mesh,v,g["canonical_rect"])
        cam=Camera(**v["camera"])
        w=np.c_[triangle,np.zeros(3)]-mesh.center
        px=cam.project(w)[:,:2]*[cam.width,cam.height]
        bitmap=Image.new("1",(box[2]-box[0],box[3]-box[1]))
        ImageDraw.Draw(bitmap).polygon([tuple(row) for row in px-box[:2]],fill=1)
        entry=dict(glyph_id=g["id"],view_id=v["id"],candidate_text=MARK,mesh_sha256=mesh.hash,
                   view_raw_sha256=v["raw_sha256"],glyph_faces_sha256=g["face_mask_sha256"],
                   crop_xyxy=box,camera_sha256=camera_digest(v),threshold_mm=.15,
                   reference="W3Dge numbered SVG wedge 1: three anchors projected by pre-scan bounds",
                   mask=np.array(bitmap,dtype=bool))
    finally:
        close(s)
    s=Survey(mesh,out/"receipt",Replay(),config(),hypothesis_templates=[entry])
    try:
        setup(s)
        s.run(2)
        return s.ledger.trace()[-1]["result"]
    finally:
        close(s)


def sensitivity(case,out,xy):
    # Exploratory representation sensitivity, never a choice of production
    # window. Use the exact same registered template and fixed .15 mm cut.
    file=out/case/"receipt"/"evidence"/"target.npz"
    with np.load(file,allow_pickle=False) as f:
        z=f["z"]
    pitch=.05
    px=np.c_[(xy[:,0]-REGION[0])/pitch,(REGION[3]-xy[:,1])/pitch]
    bitmap=Image.new("1",(z.shape[1],z.shape[0]))
    ImageDraw.Draw(bitmap).polygon([tuple(row) for row in px],fill=1)
    mask=np.array(bitmap,dtype=bool)
    residual=z-surface_base(z)
    rows=[]
    for width in (.25,1.,2.,4.,6.,8.,10.):
        n=round(width/pitch)|1
        upper=gaussian_filter(grey_closing(residual,size=(n,n),mode="nearest"),sigma=max(1,n/4),mode="nearest")
        verdict=verify_candidate_glyph(np.maximum(0.,upper-residual),np.isfinite(z),mask,
                   abraded_mask=np.zeros_like(mask),stroke_threshold=.15,
                   positive_depth=True,registration_radius=1,scales=(1.,),tolerance_px=1)
        keys=("observable_carved_pixels","verdict","residue_recall","intact_stone_conflict")
        rows.append(dict(nominal_width_mm=width,window_px=n,**{k:verdict[k] for k in keys}))
    return rows


def run(pre,post,out):
    out.mkdir(parents=True,exist_ok=False)
    # Scale inferred from the published ~42.77 x 27.66 x 2.97 mm tablet dimensions
    # and corresponding vertex extent. These are aligned processed scans, not raw sensor units.
    meshes=[Mesh(p,"mm") for p in (pre,post)]
    if tuple(m.hash for m in meshes)!=SHA:
        raise ValueError("Unexpected mesh hashes")
    lo,hi=bounds(meshes[0])
    xy=np.c_[lo[0]+TEMPLATE[:,0]*(hi[0]-lo[0]),hi[1]-TEMPLATE[:,1]*(hi[1]-lo[1])]
    z0,v0,x,y=sample(meshes[0]);z1,v1,_,_=sample(meshes[1])
    dv=z1-z0
    comparisons={}
    for name,selection in [
            ("left_flank",(x>-14)&(x<-9)&(abs(y)<7)),
            ("right_flank",(x>7)&(x<12)&(abs(y)<7)),
            ("wedge_neighborhood",(x>-6.5)&(x<2.7)&(y>-.8)&(y<4.5))]:
        vals=dv[selection&v0&v1]
        comparisons[name]={"common_valid":int(len(vals)),"median_delta_mm":float(np.median(vals)),
                           "p05_delta_mm":float(np.quantile(vals,.05)),"p95_abs_mm":float(np.quantile(abs(vals),.95))}
    post_mesh=meshes[1]
    xyz=post_mesh.vertices+post_mesh.center
    tc=xyz[post_mesh.faces].mean(1)
    cut=(np.abs(tc[:,0]+4)<1)&(np.abs(tc[:,1]-1.8)<1)
    kept_faces=post_mesh.faces[~cut]
    cut_file=out/"masked_post.ply"
    trimesh.Trimesh(vertices=xyz,faces=kept_faces,process=False).export(cut_file)
    cases={name:run_case(m,out/name,xy) for name,m in
           zip(("before","after","masked_after"),[*meshes,Mesh(cut_file,"mm")])}
    return {"scope":"one physically impressed clay wedge; no semantic, independent sensor or stone GT",
            "dataset":"https://doi.org/10.5281/zenodo.20608307","mesh_sha256":list(SHA),
            "normal_usable_input_vertices":[int(np.isfinite(m.normals).all(1).sum()) for m in meshes],
            "mesh_sizes":[[len(m.vertices),len(m.faces)] for m in meshes],
            "source_provenance":[m.face_provenance for m in meshes],
            "comparison_grid_pitch_mm":.05,"world_template_xy_mm":xy.tolist(),
            "camera_region_world_xy_mm":REGION.tolist(),"masked_faces":int(cut.sum()),
            "depth_comparisons":comparisons,"cases":cases,
            "exploratory_window_sweep":{case:sensitivity(case,out,xy) for case in ("before","after")}}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    for name in ("pre","post","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    a=cli.parse_args()
    result=run(a.pre,a.post,a.out)
    text=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)
    (a.out/"result.json").write_text(text+"\n",encoding="utf-8")
    print(text)
