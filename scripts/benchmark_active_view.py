"""Matched-camera engineering benchmark; no recognizer or private labels in the policy."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from stele3d.active_view import CANDIDATES, nominate
from stele3d.cli import font_default
from stele3d.synthetic import make
from stele3d.geometry import Mesh,Camera
from stele3d.engine import Engine

SEEDS=(141919,141922,141923,141924,141926,141928,141937,141955)


def mechanically_localize(engine,ev):
    z,_,_,_=engine.raw(ev)
    # Bounded fixture heuristic: an isolated foreground plate lies >10 mm in front
    # of the dominant plane. No target, transcript or damage label is read here.
    yy,xx=np.nonzero(z>np.nanmedian(z)+10.)
    if not len(xx): raise ValueError("No raised foreground in the geometric engineering fixture")
    cam=Camera(**ev["camera"])
    pts=cam.unproject((xx+.5)/cam.width,(yy+.5)/cam.height,z[yy,xx])
    xy=pts@engine.mesh.frames["front"][:2].T
    a=xy.min(0); b=xy.max(0)
    pad=(b-a)*.25+17.
    bounds=ev["canonical_rect"]
    return [*np.maximum(a-pad,bounds[:2]),*np.minimum(b+pad,bounds[2:])]


def evaluate_seed(root,seed,font):
    x=root/str(seed)
    mesh=Mesh(make(x/"asset",x/"private_gt",font,seed,4,4,256,.62,False,0,True),"mm")
    engine=Engine(mesh,x)
    fr=engine.render("front","front",res=352,modes=["relief_local"])
    roi=mechanically_localize(engine,fr)
    start=time.monotonic()
    ranked=nominate(engine,"front",roi,[fr],top_k=7)
    spent_s=time.monotonic()-start
    angles=[(r["yaw_deg"],r["pitch_deg"]) for r in ranked["candidates"]]
    chosen=angles[0]
    # From this point on the evaluator can inspect the private stroke-face sets.
    gt=json.loads((x/"private_gt/gt.json").read_text())
    groups=[np.array(g["surface_face_ids"],int) for g in gt["glyphs"] if "surface_face_ids" in g]
    if len(groups)!=2 or any(not len(g) for g in groups): raise ValueError("Expected two independent labelled stroke regions")
    per_pose={}; pixels=set()
    for y,p in CANDIDATES:
        cam=mesh.camera("front",roi,640,y,p)
        _,ids,_=mesh.raster(cam)
        found=np.unique(ids[ids>=0])
        per_pose[(y,p)]=[len(np.intersect1d(found,g))/len(g) for g in groups]
        pixels.add(ids.size)
    assert len(pixels)==1
    mean=lambda p:float(np.mean(per_pose[p]))
    return {"seed":seed,"policy":[*chosen],"front":mean((0,0)),"fixed_yaw_plus40":mean((40,0)),
            "fixed_pitch_plus40":mean((0,40)),"uniform_nonfrontal_expected":float(np.mean([mean(p) for p in CANDIDATES[1:]])),
            "planned":mean(chosen),"oracle":max(map(mean,CANDIDATES)),
            "planned_per_glyph":per_pose[chosen],"planned_both_at_90pct":all(v>=.9 for v in per_pose[chosen]),
            "per_pose":{f"{y},{p}":s for (y,p),s in per_pose.items()},"pixels_per_render":pixels.pop(),
            "preview_camera_pixels":ranked["preview_pixels_processed"],"preview_rasters":ranked["total_internal_rasters"],
            "planner_seconds":round(spent_s,4)}


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--out",type=Path,required=True); a.add_argument("--font",default=font_default())
    p=a.parse_args()
    p.out.mkdir(parents=True,exist_ok=True)
    rows=[evaluate_seed(p.out,i,p.font) for i in SEEDS]
    keys=["front","fixed_yaw_plus40","fixed_pitch_plus40","uniform_nonfrontal_expected","planned","oracle"]
    summary={"protocol":"mesh_pose_only_one_same_size_render_after_frontal_observation",
             "n":len(rows),"scope":"Synthetic stroke-face visibility in physical geometry; not OCR, no actual VLM.",
             "means":{k:float(np.mean([r[k] for r in rows])) for k in keys},
             "n_planner_both_at_90pct":sum(r["planned_both_at_90pct"] for r in rows),
             "median_preview_seconds":float(np.median([r["planner_seconds"] for r in rows])),
             "rows":rows}
    (p.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="rows"},indent=2))

if __name__=="__main__": main()
