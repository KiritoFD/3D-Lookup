"""Separate sampling of an exported mesh from its unknown physical accuracy."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from stele3d.engine import Engine
from stele3d.geometry import Camera, Mesh

PHASES = 40
WINDOW = 6.0


def coupon():
    """1-D equivalent of a triangulated straight V-groove on a planar coupon."""
    rows = []
    for depth, width in ((0., .60), (.10, .30), (.30, .60), (.60, 1.20)):
        for mesh_step in (.05, .15, .30, .60, 1.20):
            for raster_step in (.30, .10, .025):
                d_mesh, d_render = [], []
                x = np.arange(-2 * WINDOW, 2 * WINDOW + raster_step / 2, raster_step)
                # The two phases vary independently: native sample placement and
                # camera pixel-center placement are distinct discretizations.
                phases = (np.arange(PHASES) + .5) / PHASES
                for p in phases:
                    vx = (np.arange(-int(4 * WINDOW / mesh_step), int(4 * WINDOW / mesh_step) + 1) + p) * mesh_step
                    vz = depth * np.maximum(0., 1. - 2. * np.abs(vx) / width)
                    d_mesh.append(float(vz.max()))
                    rays = x[None, :] + phases[:, None] * raster_step
                    d_render.extend(np.interp(rays, vx, vz).max(axis=1).tolist())
                rows.append(dict(depth_mm=depth, mouth_width_mm=width,
                                 native_step_mm=mesh_step, raster_pitch_mm=raster_step,
                                 mesh_depth_p05_median_p95_mm=np.quantile(d_mesh,[.05,.5,.95]).tolist(),
                                 rendered_depth_p05_median_p95_mm=np.quantile(d_render,[.05,.5,.95]).tolist(),
                                 rendered_zero_fraction=float(np.mean(np.asarray(d_render)<=1e-12))))
    return {"schema":"stele3d-relief-sampling-coupon-v1",
            "scope":"ideal straight groove; exact vertex heights, no physical acquisition/noise; not a repair score",
            "native_phases":PHASES,"independent_raster_phases":PHASES,"rows":rows}


def real_scan(path, out, panel):
    """Only verify whether denser cameras extract real samples from the same export."""
    out.mkdir(parents=True,exist_ok=False)
    mesh = Mesh(path)  # metadata does not independently calibrate the export
    engine = Engine(mesh,out)
    bounds = np.array(mesh.bounds[panel])
    sep = bounds[2:] - bounds[:2]
    center = (bounds[:2]+bounds[2:])/2
    # Central, predeclared square; not picked for visible carvings.
    half = min(sep)*.025
    rect = np.r_[center-half,center+half].tolist()
    prev = None
    levels = []
    for res in (81,243,729):
        render = engine.render(f"center_{res}", panel, rect, res,
                               ("relief_local","raking_light","validity"))
        cam = Camera(**render["camera"])
        assert (cam.width,cam.height)==(res,res)
        z, f, b, _ = engine.raw(render)
        yy,xx = np.nonzero(f>=0)
        w = b[yy,xx]
        hit = mesh.vertices[mesh.faces[f[yy,xx]]]
        xyz = np.einsum("ni,nij->nj",np.c_[1.-w.sum(1),w],hit)
        ray = cam.unproject((xx+.5)/res,(yy+.5)/res,z[yy,xx])
        err = np.linalg.norm(xyz-ray,axis=1)
        level=dict(resolution=res, camera=asdict(cam), pitch=cam.pitch,
                   hits=int(len(xx)), unique_source_faces=int(len(np.unique(f[f>=0]))),
                   barycentric_max_residual_model_units=float(err.max()) if len(err) else None,
                   raw_sha256=render["raw_sha256"], images_sha256=render["image_sha256"])
        if prev is not None:
            # Triple odd-grid resolution leaves every coarse center exactly
            # coincident with a fine-grid center; no resampling or reprojection.
            zz, ff = z[1::3,1::3],f[1::3,1::3]
            old_z,old_f = prev
            both = (old_f>=0)&(ff>=0)
            level["nested"] = dict(
                hit_state_agreement=float(np.mean((old_f>=0)==(ff>=0))),
                common_hits=int(both.sum()),
                common_hit_same_face_fraction=float(np.mean(old_f[both]==ff[both])) if both.any() else None,
                common_hit_max_abs_depth_delta_model_units=float(np.max(np.abs(old_z[both]-zz[both]))) if both.any() else None)
        levels.append(level)
        prev=z,f
    if not mesh.intact():
        raise RuntimeError("Mesh changed during read-only test")
    if not all(level["hits"] for level in levels):
        raise ValueError("The fixed scan ROI does not have source returns")
    return {"schema":"stele3d-native-relief-smoke-v1",
            "scope":"texture-off export fidelity; no transect correspondence, physical calibration, carving or damage labels",
            "source_sha256":mesh.hash,"unit":mesh.unit,"source_vertices":len(mesh.vertices),
            "source_faces":len(mesh.faces),"source_parts":len(mesh.parts),"probe_rect_canonical":rect,
            "levels":levels}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--panel",default="top",choices=("front","back","top","bottom","left","right"))
    a=p.parse_args()
    if a.mesh:
        result=real_scan(a.mesh,a.out,a.panel)
    else:
        a.out.mkdir(parents=True,exist_ok=False)
        result=coupon()
    (a.out/"result.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
