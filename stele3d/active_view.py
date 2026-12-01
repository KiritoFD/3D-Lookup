"""Counterfactual camera previews. Depth novelty is not semantic evidence."""
import numpy as np
from .geometry import Camera

GEOMETRIC_MODES={"neutral","raking_light","normal_rgb","height","height_layered","rubbing","relief_local","validity"}
CANDIDATES=((0,0),(-40,0),(40,0),(0,-40),(0,40),(-30,-20),(30,20))
PREVIEW=112


def nominate(engine, panel, rect, observations, top_k=3):
    mesh=engine.mesh
    frame=mesh.frames[panel]
    a,b,c,d=rect
    refs=[]
    for meta in observations:
        camera=Camera(**meta["camera"])
        z,_,_,_=engine.raw(meta)
        refs.append((camera,z))
    if not refs: raise ValueError("A delivered, geometric observation on this panel is required")
    probe=mesh.camera(panel,rect,64)
    z_probe,_,_=mesh.raster(probe)
    center=float(np.nanmedian(z_probe)) if np.isfinite(z_probe).any() else 0.
    rows=[]
    for yaw,pitch in CANDIDATES:
        cam=mesh.camera(panel,rect,PREVIEW,yaw,pitch,center_depth=center)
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
        score=(recovered.sum()+.12*unexplored.sum())/total-.00010*(abs(yaw)+abs(pitch))
        rows.append({"yaw_deg":yaw,"pitch_deg":pitch,"occluded_in_delivered_fraction":round(float(recovered.sum()/total),5),
                     "not_depth_tested_fraction":round(float(unexplored.sum()/total),5),
                     "roi_hit_fraction":round(len(world)/total,5),"preview_pixels":total,"score":round(float(score),5)})
    rows.sort(key=lambda r:-r["score"])
    return {"candidates":rows[:top_k],"all_previews":len(rows),"preview_resolution":PREVIEW,
            "delivered_references":[x["id"] for x in observations],
            "preview_pixels_processed":sum(r["preview_pixels"] for r in rows)+probe.width*probe.height,
            "anchor_probe_rasters":1,"total_internal_rasters":len(rows)+1,
            "note":"Geometry-only preview. A positive score does not read a glyph or verify damage. Re-render the selected view before making a claim."}
