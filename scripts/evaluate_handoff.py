"""Private synthetic-only fixture scoring for a sheet preview. Never call with model input."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stele3d.geometry import Camera,sha_file


def evaluate(packet, patch, gt, damage_gt):
    manifest=packet/"handoff.json"
    p=json.loads(manifest.read_text())
    truth=json.loads(gt.read_text())
    if p["source"]["mesh_sha256"]!=truth["mesh_sha256"]: raise ValueError("Oracle source mismatch")
    g=truth["damage_grid"]
    if sha_file(damage_gt)!=g["sha256"]: raise ValueError("Oracle does not match grid")
    with np.load(patch,allow_pickle=False) as a:
        if a["packet_sha256"].item()!=sha_file(manifest) or not a["preview_only"].item():raise ValueError("Incompatible preview")
        j=next(j for j in p["jobs"] if j["job_id"]==a["job_id"].item())
        world=a["xyz_source"]
        yy,xx=a["row"],a["col"]
    f=packet/j["data"]
    if sha_file(f)!=j["data_sha256"]:raise ValueError("Observation changed")
    c=Camera(**j["camera"])
    with np.load(f,allow_pickle=False) as a:
        mask=a["proposal"]
        if not (np.array_equal(yy,np.nonzero(mask)[0]) and np.array_equal(xx,np.nonzero(mask)[1])):
            raise ValueError("Candidate support differs from declared preview mask")
        anchor=a["anchor"]; ay,ax=np.nonzero(anchor)
        af=c.unproject((ax+.5)/c.width,(ay+.5)/c.height,a["depth"][anchor])
        naive_box=np.zeros_like(mask)
        naive_box[yy.min():yy.max()+1,xx.min():xx.max()+1]=True
        protected_if_box=int((a["preserve"]&naive_box).sum())
        protected_actual=int((a["preserve"]&mask).sum())
    T=np.linalg.inv(np.asarray(p["source"]["world_to_canonical"]))
    fa=(np.c_[af,np.ones(len(af))]@T.T)[:,:3]
    a,b,x1,y1=g["world_rect"]
    H,W=g["shape"]
    axes=(np.linspace(b,y1,H),np.linspace(a,x1,W))
    with np.load(damage_gt,allow_pickle=False) as a:
        zs=RegularGridInterpolator(axes,a["clean_z"][::-1],bounds_error=True)
        labels=RegularGridInterpolator(axes,a["damage"][::-1],method="nearest",bounds_error=True)
        ref=zs(world[:,[1,0]])
        truth_hole=labels(world[:,[1,0]])==4
    nearest=fa[cKDTree(fa[:,:2]).query(world[:,:2])[1],2]
    const=np.median(fa[:,2])
    coeff=np.linalg.lstsq(np.c_[np.ones(len(fa)),fa[:,:2]],fa[:,2],rcond=None)[0]
    plane=np.c_[np.ones(len(world)),world[:,:2]]@coeff
    pred={"harmonic":world[:,2],"nearest_measured_rim":nearest,"rim_median":np.full(len(world),const),"rim_plane":plane}
    def score(q):
        e=np.abs(q-ref)
        return {"mae":float(e.mean()),"p95_abs":float(np.percentile(e,95)),
                "hole_label_only_mae":float(e[truth_hole].mean()) if truth_hole.any() else None}
    return {"scope":"front-facing height-channel synthetic reference; not historical stroke recovery",
            "job":j["job_id"],"unit":g.get("unit",truth["unit"]),"n_samples":len(world),
            "source_grid_hole_label_fraction":float(truth_hole.mean()),"protected_hits_written":protected_actual,
            "protected_hits_writable_under_naive_bbox":protected_if_box,
            "scores":{key:score(q) for key,q in pred.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("packet","patch","gt","damage-gt"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(evaluate(a.packet,a.patch,a.gt,a.damage_gt),ensure_ascii=False,indent=2))
