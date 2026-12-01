"""Two incompatible stroke interiors, one observed mesh and one handoff."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from stele3d.adapter import Mock
from stele3d.agent import Survey
from stele3d.geometry import Mesh, sha_file
from stele3d.handoff import build, check_native, preview
from stele3d.report import export


def surface(x, y, joined):
    groove = -.30*np.maximum(0., 1.-np.abs(y)/.30)
    if joined:
        return groove
    u = np.clip((np.abs(x)-.50)/1., 0., 1.)
    return groove*u*u*(3.-2.*u)


def fixture():
    # The outer collar provides a complete measured boundary in the damage crop.
    # The +/-4 mm core is the identifiability counterexample; extra padding adds
    # no information about which missing interior was present.
    x,y = np.meshgrid(np.arange(-60,61),np.arange(-60,61))
    nx = x.shape[1]
    a = np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
    faces = np.concatenate((np.c_[a,a+1,a+nx+1],np.c_[a,a+nx+1,a+nx]))
    in_gap = (np.abs(x.ravel())<25)&(np.abs(y.ravel())<15)
    cell = (np.abs(x[:-1,:-1].ravel()+.5)<25)&(np.abs(y[:-1,:-1].ravel()+.5)<15)
    hole_faces = np.r_[cell,cell]
    ids = np.unique(faces[~hole_faces])
    assert np.array_equal(ids,np.flatnonzero(~in_gap))
    x,y = x.ravel()/10, y.ravel()/10
    shapes = {k:np.c_[x,y,surface(x,y,k=="joined")] for k in ("joined","interrupted")}
    return shapes, faces, hole_faces, ids


class Replay(Mock):
    model = "fixed-geometry-fixture"
    def next(self,ctx,images,previous=None):
        actions=(
            ("inspect",dict(region_id="front_1_1",resolution=112,modes=["relief_local","validity"])),
            ("register_damage",dict(view_id="v0001",items=[dict(
                damage_status="missing_surface",polygon_1000=[[295,375],[705,375],[705,625],[295,625]])])),
            ("recall",dict(view_id="v0001")),
            ("register_findings",dict(region_id="front_1_1",view_id="v0001",status="text",
                                     direction="horizontal_left_to_right",
                                     glyphs=[dict(bbox_1000=[255,340,745,660],observed_text="永",confidence_class="observed_partial")])),
        )
        if ctx["steps"] < len(actions):
            tool,args = actions[ctx["steps"]]
            return {"tool":tool,"args":args},{"usage":{}}
        return super().next(ctx,images,previous)


def score(z, target):
    return float(np.mean(np.abs(z-target)))


def run(out):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    models, faces, patch, kept = fixture()
    high, low = models["joined"], models["interrupted"]
    if not np.array_equal(high[kept],low[kept]):
        raise ValueError("Oracle leaked into measured geometry")
    p = out/"observed.ply"
    for k, coords in models.items():
        packed = trimesh.Trimesh(vertices=coords[kept],faces=np.searchsorted(kept,faces[~patch]),
                                 process=False).export(file_type="ply")
        if k=="joined":
            p.write_bytes(packed)
        elif packed!=p.read_bytes():
            raise ValueError("Observed mesh bytes depend on the hidden oracle")
    mesh = Mesh(p, "mm")
    session=out/"survey"
    config=dict(arm="B6",model=Replay.model,max_calls=60,max_seconds=180,max_pixels=10_000_000,
                max_tokens=0,tiles=1,overview_resolution=64,min_resolution=100,
                fixed_resolution=112,atlas_resolution=160,max_images_turn=6)
    s=Survey(mesh,session,Replay(),config)
    try:
        s.run()
        export(session,mesh,s.state,s.ledger.trace())
    finally:
        s.ledger.db.close(); s.ledger.lock.close()
    packet=out/"packet"
    record=build(mesh,session,packet)
    job,=record["jobs"]
    if len(job["semantic_context"]) != 1 or job["semantic_context"][0]["observed"] != "永":
        raise ValueError("Fixed text label not in the shared handoff")
    preview_file=out/"sheet.npz"
    preview_report=preview(packet,job["job_id"],preview_file)
    with np.load(packet/job["data"],allow_pickle=False) as arrays:
        seam=arrays["seam_vertex_ids"]
        rim=arrays["seam_vertices_canonical"]
    added=np.setdiff1d(np.unique(faces[patch]),kept)
    assert len(added)==1421
    index=np.full(len(high),-1)
    index[np.r_[kept[seam],added]]=np.arange(len(seam)+len(added))
    triangles=index[faces[patch]]
    assert np.all(triangles>=0)
    decision_depth_mm=.10
    rows={}
    selectors={ident:values[added,2] for ident,values in models.items()}
    for ident,coords in models.items():
        candidate=out/(ident+".npz")  # Evaluator-only, not in the downstream packet.
        canon=(coords-mesh.center)*mesh.scale
        np.testing.assert_allclose(canon[kept[seam]],rim,atol=1.3e-7,rtol=0)
        np.savez_compressed(candidate,job_id=job["job_id"],packet_sha256=sha_file(packet/"handoff.json"),
                            source_mesh_sha256=mesh.hash,job_data_sha256=job["data_sha256"],seam_vertex_ids=seam,
                            new_vertices_canonical=canon[added],faces=triangles)
        line=coords[(coords[:,1]==0)&(np.abs(coords[:,0])<=2.5),2]
        below=line<=-decision_depth_mm
        runs=int(np.count_nonzero(below & ~np.r_[False,below[:-1]]))
        rows[ident]={"native_gate":check_native(packet,job["job_id"],candidate),"centerline_runs":runs,
                     "hidden_vertex_mae_mm":{k:score(selectors[ident],z) for k,z in selectors.items()}}
    with np.load(preview_file,allow_pickle=False) as a:
        x,y,z=a["xyz_source"].T
        target={k:surface(x,y,k=="joined") for k in models}
        sheet={k:score(z,v) for k,v in target.items()}
        flat={k:score(np.zeros_like(z),v) for k,v in target.items()}
    centers={k:float(surface(np.array(0.),np.array(0.),k=="joined")) for k in models}
    if not mesh.intact():
        raise ValueError("Benchmark changed source geometry")
    return dict(scope="synthetic paired ambiguity; not physical or OCR validation",
                observed_mesh_sha256=mesh.hash,observed_mesh_bytes_equal=True,
                observed_vertices_core=int(np.count_nonzero(np.max(np.abs(high[kept,:2]), axis=1)<=4)),
                observed_vertices_padded=len(kept),hidden_vertices=len(added),
                fixed_semantic_label="永",same_observation_traces=1,
                historical_relief=job["historical_relief"],native=rows,
                harmonic=dict(preview_report,analytic_camera_sample_mae_mm=sheet),
                flat_analytic_camera_sample_mae_mm=flat,
                oracle_center_height_mm=centers,
                worst_case_fixed_center_depth_error_lower_bound_mm=abs(centers["joined"]-centers["interrupted"])/2.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=run(args.out)
    (args.out/"result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
