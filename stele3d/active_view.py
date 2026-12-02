"""Counterfactual camera previews. Depth novelty is not semantic evidence."""
import math
import numpy as np
from .geometry import Camera

GEOMETRIC_MODES={"neutral","raking_light","normal_rgb","height","height_layered","rubbing","relief_local","validity"}
CANDIDATES=((0,0),(-40,0),(40,0),(0,-40),(0,40),(-30,-20),(30,20))
PREVIEW=112
COARSE_PREVIEW=64


def _evaluate_pose(mesh, panel, rect, frame, refs, center, yaw, pitch, res):
    a,b,c,d=rect
    cam=mesh.camera(panel,rect,res,yaw,pitch,center_depth=center)
    depth,ids,_=mesh.raster(cam)
    yy,xx=np.nonzero(ids>=0)
    world=cam.unproject((xx+.5)/cam.width,(yy+.5)/cam.height,depth[yy,xx])
    uv=world@frame[:2].T
    inroi=(uv[:,0]>=a)&(uv[:,0]<=c)&(uv[:,1]>=b)&(uv[:,1]<=d)
    world=world[inroi]
    remembered=np.zeros(len(world),bool); blocked=remembered.copy(); checked=remembered.copy()
    for camera,z in refs:
        p=camera.project(world)
        xv=(p[:,0]*camera.width).astype(int); yv=(p[:,1]*camera.height).astype(int)
        valid=(p[:,0]>=0)&(p[:,0]<1)&(p[:,1]>=0)&(p[:,1]<1)
        k=np.flatnonzero(valid)
        if not len(k): continue
        z_obs=z[yv[k],xv[k]]
        ok=np.isfinite(z_obs)
        k=k[ok]; z_obs=z_obs[ok]
        if not len(k): continue
        # Tolerance scales with delivered ray pitch, not absolute model units.
        tol=max(camera.pitch)*1.65
        dz=z_obs-p[k,2]   # positive means a foreground witness blocked this point
        checked[k]=True
        remembered[k]|=np.abs(dz)<=tol
        blocked[k]|=dz>tol
    total=cam.width*cam.height
    recovered=blocked&~remembered
    unexplored=~checked
    # Oblique foreshortening factor keeps legible angles ahead of extreme grazing ties.
    foreshortening=math.cos(math.radians(yaw))*math.cos(math.radians(pitch))
    rec_frac=float(recovered.sum()/total)
    unexp_frac=float(unexplored.sum()/total)
    score=(rec_frac*(0.85+0.15*foreshortening)+.12*unexp_frac)-.00010*(abs(yaw)+abs(pitch))
    return {"yaw_deg":yaw,"pitch_deg":pitch,"occluded_in_delivered_fraction":round(rec_frac,5),
            "not_depth_tested_fraction":round(unexp_frac,5),
            "roi_hit_fraction":round(len(world)/total,5),"foreshortening_cos":round(foreshortening,4),
            "preview_pixels":total,"score":round(float(score),5)}


def nominate(engine, panel, rect, observations, top_k=3, adaptive=False):
    mesh=engine.mesh
    frame=mesh.frames[panel]
    refs=[]
    for meta in observations:
        camera=Camera(**meta["camera"])
        z,_,_,_=engine.raw(meta)
        refs.append((camera,z))
    if not refs: raise ValueError("A delivered, geometric observation on this panel is required")
    probe=mesh.camera(panel,rect,64)
    z_probe,_,_=mesh.raster(probe)
    center=float(np.nanmedian(z_probe)) if np.isfinite(z_probe).any() else 0.
    extra_pixels=0
    if adaptive and top_k < len(CANDIDATES):
        coarse=[_evaluate_pose(mesh,panel,rect,frame,refs,center,y,p,COARSE_PREVIEW) for y,p in CANDIDATES]
        extra_pixels=sum(r["preview_pixels"] for r in coarse)
        coarse.sort(key=lambda r:-r["score"])
        keep={(0,0)} | {(r["yaw_deg"],r["pitch_deg"]) for r in coarse[:max(top_k,2)]}
        refined={ (r["yaw_deg"],r["pitch_deg"]): _evaluate_pose(mesh,panel,rect,frame,refs,center,r["yaw_deg"],r["pitch_deg"],PREVIEW)
                  for r in coarse if (r["yaw_deg"],r["pitch_deg"]) in keep }
        rows=[refined.get((r["yaw_deg"],r["pitch_deg"]), r) for r in coarse]
        strategy="coarse_to_fine_2stage"
        internal_rasters=len(CANDIDATES)+len(refined)+1
    else:
        rows=[_evaluate_pose(mesh,panel,rect,frame,refs,center,yaw,pitch,PREVIEW) for yaw,pitch in CANDIDATES]
        strategy="uniform_112px"
        internal_rasters=len(rows)+1
    rows.sort(key=lambda r:-r["score"])
    return {"candidates":rows[:top_k],"all_previews":len(CANDIDATES),"preview_resolution":PREVIEW,
            "preview_strategy":strategy,
            "delivered_references":[x["id"] for x in observations],
            "preview_pixels_processed":sum(r["preview_pixels"] for r in rows)+extra_pixels+probe.width*probe.height,
            "anchor_probe_rasters":1,"total_internal_rasters":internal_rasters,
            "note":"Geometry-only preview. A positive score does not read a glyph or verify damage. Re-render the selected view before making a claim."}

