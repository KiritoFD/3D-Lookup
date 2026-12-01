"""CPU-only, paired aliasing stress test. No OCR, model, or heritage sample."""
import argparse
from dataclasses import replace
from pathlib import Path
import tempfile
import json
from time import perf_counter

import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes

from stele3d.geometry import Camera, Mesh
from stele3d.verify_gap import verify_gap


class Fixture:
    # Use production first-hit renderer, without IO/triangulation/recentering differences.
    raster=Mesh.raster
    _raster_chunk=staticmethod(Mesh._raster_chunk)

    def __init__(self, fragment, *, theta=0., offset=(0.,0.), slope=(0.,0.)):
        self.vertices=np.array([[2,2,0],[62,2,0],[62,62,0],[2,62,0],
                                [18,18,0],[46,18,0],[46,46,0],[18,46,0]],float)
        self.faces=np.array([[0,1,5],[0,5,4],[1,2,6],[1,6,5],
                             [2,3,7],[2,7,6],[3,0,4],[3,4,7]],int)
        a=np.deg2rad(theta)
        rot=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        self.vertices[4:,:2]=(self.vertices[4:,:2]-32)@rot+32+np.array(offset)
        self.vertices[:,2]=(self.vertices[:,:2]-32)@slope
        if fragment is not None:
            x,y,w,z,vertical=fragment
            box=np.array([[x,y,z],[x+w,y,z],[x+w,y+6,z],[x,y+6,z]])
            self.vertices=np.r_[self.vertices,box if vertical else box[:,[1,0,2]]]
            self.faces=np.r_[self.faces,[[8,9,10],[8,10,11]]]


def run(seed=1723):
    cam=Camera("front",[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,64,64],64,64)
    rng=np.random.default_rng(seed)
    # Phase varies uniformly over the space where the primary raster may or may not see it.
    fragments=[(30+float(rng.uniform(0,1)),23+float(rng.integers(0,14)),w,depth,vertical)
               for w in (.025,.05,.10,.20,.35,.45) for depth in (-.6,0,.4)
               for vertical in (False,True) for _ in range(8)]
    raw_clean=Fixture(None).raster(cam)[1]>=0
    controls=[Fixture(None,theta=i*10,offset=(i/29.,j/7.),slope=(.018*i,-.017*j))
              for i in range(4) for j in range(6)]
    stats={m:{"caught":0,"false_holds":0,"wall_ms":0.} for m in ("primary","aligned_2x","aligned_4x","aligned_8x","four_oblique_4x","source_probe")}
    by_width={}
    n=0; primary_visible=0; unresolved=0
    for fragment,mesh in [*((f,Fixture(f)) for f in fragments),*((None,c) for c in controls)]:
        f0=mesh.raster(cam)[1]
        if fragment is not None and not np.array_equal(f0>=0,raw_clean):
            primary_visible+=1
            continue
        nohit=binary_fill_holes(f0>=0)&(f0<0)
        if fragment is not None:
            n+=1
            bucket=by_width.setdefault(str(fragment[2]),{"primary_indistinguishable":0,"aligned_2x":0,
                                                                   "aligned_4x":0,"aligned_8x":0,"four_oblique_4x":0,"source_probe":0})
            bucket["primary_indistinguishable"]+=1
        cases={"primary":False}
        core=binary_erosion(nohit,structure=np.ones((3,3),bool))
        y0,x0=np.argwhere(nohit).min(0); y1,x1=np.argwhere(nohit).max(0)+1
        # Baseline gets the exact same ROI. It is a native re-render, not image interpolation.
        for scale in (2,4,8):
            key=f"aligned_{scale}x"
            t=perf_counter()
            c=replace(cam,window=[int(x0),int(cam.height-y1),int(x1),int(cam.height-y0)],
                      width=int((x1-x0)*scale),height=int((y1-y0)*scale))
            hit=mesh.raster(c)[1]>=0
            inside=np.repeat(np.repeat(core[y0:y1,x0:x1],scale,0),scale,1)
            cases[key]=bool((hit&inside).any())
            stats[key]["wall_ms"]+=(perf_counter()-t)*1e3
        t=perf_counter()
        candidate=False
        w,h=x1-x0,y1-y0
        for yaw,tilt in ((35,0),(-35,0),(0,35),(0,-35)):
            u,v,normal=np.eye(3)
            a,b=np.deg2rad([yaw,tilt])
            u,normal=np.cos(a)*u-np.sin(a)*normal,np.sin(a)*u+np.cos(a)*normal
            v,normal=np.cos(b)*v-np.sin(b)*normal,np.sin(b)*v+np.cos(b)*normal
            c=Camera("front",[(x0+x1)/2,cam.height-(y0+y1)/2,0],u,v,normal,
                     [-w/2,-h/2,w/2,h/2],int(4*w),int(4*h))
            z,ids,_=mesh.raster(c)
            y,x=np.nonzero(ids>=0)
            xyz=c.unproject((x+.5)/c.width,(y+.5)/c.height,z[y,x])
            cells=np.floor(cam.project(xyz)[:,:2]*[cam.width,cam.height]).astype(int)
            ok=(cells>=0).all(1)&(cells<[cam.width,cam.height]).all(1)
            x,y=cells[ok].T
            candidate |= bool(core[y,x].any())
        cases["four_oblique_4x"]=candidate
        stats["four_oblique_4x"]["wall_ms"]+=(perf_counter()-t)*1e3
        t=perf_counter()
        proof=verify_gap(mesh,cam,nohit)
        stats["source_probe"]["wall_ms"]+=(perf_counter()-t)*1e3
        cases["source_probe"]=proof["status"]=="source_geometry_in_raster_gap"
        unresolved+=int(proof["status"].startswith("unresolved_"))
        for arm,blocked in cases.items():
            if blocked:
                stats[arm]["caught" if fragment is not None else "false_holds"]+=1
                if fragment is not None and arm!="primary": bucket[arm]+=1
    return {"seed":seed,"stress_meshes":len(fragments),"already_distinct_on_primary":primary_visible,
            "indistinguishable_on_primary":n,"true_empty_controls":len(controls),"source_probe_unresolved":unresolved,"per_arm":stats,"by_width_in_primary_pixels":by_width,
            "note":"All arms query the same eroded footprint. Four 4x tilted crops use the same pixel count as one 8x. Source-probe timings exclude targeted presentation. Controlled aliasing, not a real-scan benchmark."}


def dense():
    """Runtime/check-focus smoke test on production-scale synthetic surfaces."""
    from scipy.ndimage import label
    from stele3d.cli import font_default
    from stele3d.synthetic import make

    rows=[]
    with tempfile.TemporaryDirectory() as work:
        for seed in (231667,181452,467013):
            root=Path(work)/str(seed)
            path=make(root/"input",root/"gt",font_default(),seed=seed,rows=4,cols=4,grid=480,challenge=True)
            m=Mesh(path,"mm")
            cam=m.camera("front",res=640)
            fid=m.raster(cam)[1]
            ids,n=label(binary_fill_holes(fid>=0)&(fid<0))
            if not n: raise RuntimeError("Dense fixture no longer has a ray hole")
            mask=ids==1+np.argmax(np.bincount(ids.ravel())[1:])
            t=perf_counter()
            result=verify_gap(m,cam,mask)
            rows.append({"seed":seed,"source_faces":len(m.faces),"ray_gap_pixels":int(mask.sum()),
                         "source_probe_ms":(perf_counter()-t)*1e3,**result})
    return rows


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=1723)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--dense",action="store_true",help="Also time the query on three 686k-face synthetic steles")
    a=ap.parse_args()
    result=run(a.seed)
    if a.dense: result["dense_smoke_test"]=dense()
    s=json.dumps(result,indent=2)
    if a.out: a.out.write_text(s+"\n")
    print(s)
