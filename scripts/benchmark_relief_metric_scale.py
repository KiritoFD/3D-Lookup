"""CPU-only diagnostic: separate pixel gates, metric relief, and sampling phase.

The metric arm is not used by Survey; its constants are challenge parameters,
not physical calibration. Analytic surfaces are not scans.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing, label, find_objects

from stele3d.geometry import local_relief
from stele3d.hypothesis_verify import MIN_CARVED_PIXELS, _depit_mask_3x3

DEPTH_MM = .045
MIN_AREA_MM2 = .16
SMALL_COMPONENT_MM2 = .08
MIN_SPAN_MM = .60
WINDOW_MM = .80
SIGMA_MM = .06
PITCHES_MM = (.1, .0625)


def grid(pitch, extent):
    n = round(extent/pitch)
    return (np.arange(n)+.5)*pitch - extent/2


def offsets(pitch, count):
    for dx in (np.arange(count)+.5)*pitch/count:
        for dy in (np.arange(count)+.5)*pitch/count:
            yield dx, dy


def metric_components(raw, pitch):
    """Keep broad support or a long connected trace, not one-pixel width as such."""
    components,n = label(raw, structure=np.ones((3,3),dtype=bool))
    good = np.zeros(n+1,dtype=bool)
    area = np.bincount(components.ravel(), minlength=n+1)*pitch**2
    for i,box in enumerate(find_objects(components),1):
        span = max(s.stop-s.start for s in box)*pitch
        good[i] = area[i] >= SMALL_COMPONENT_MM2 or span >= MIN_SPAN_MM
    return good[components]


def metric_relief(z, base, pitch):
    """Same nominal physical aperture on each raster; requires fully sampled ROI."""
    if not np.isfinite(z).all() or not np.isfinite(base).all():
        raise ValueError("METRIC_PREFLIGHT_REQUIRES_FULLY_OBSERVED_WINDOW")
    residual = z-base
    size = 2*int(np.floor(WINDOW_MM/(2*pitch)+1e-10))+1
    upper = grey_closing(residual, size=(size,size), mode="nearest")
    return np.maximum(0., gaussian_filter(upper,SIGMA_MM/pitch,mode="nearest")-residual)


def summarize(rows):
    arr = np.asarray(rows)
    return dict(phases=len(rows), passing=int(arr[:,0].sum()), pixel_min=int(arr[:,1].min()),
                pixel_max=int(arr[:,1].max()), median_sampled_area_mm2=round(float(np.median(arr[:,2])),6),
                median_truth_recall=round(float(np.median(arr[:,3])),6),
                median_off_truth_area_mm2=round(float(np.median(arr[:,4])),6))


def append(rows, mask, ideal, pitch, gate):
    pixels = int(mask.sum())
    area = pixels*pitch**2
    rows.append((gate, pixels, area, int((mask & ideal).sum())/max(1,int(ideal.sum())),
                 int((mask & ~ideal).sum())*pitch**2))


def ideal_stage(pitch, width, height):
    """1024 sample-center phases, no detrending or mesh geometry involved."""
    c = grid(pitch,10)
    data = {k:[] for k in ("legacy","area_only","metric")}
    for dx,dy in offsets(pitch,32):
        shape = (np.abs(c[:,None]-dy)<height/2)&(np.abs(c[None,:]-dx)<width/2)
        legacy,_ = _depit_mask_3x3(shape)
        physical = metric_components(shape,pitch)
        for key,mask in (("legacy",legacy),("area_only",legacy),("metric",physical)):
            append(data[key],mask,shape,pitch,mask.sum() >= MIN_CARVED_PIXELS if key=="legacy"
                   else mask.sum()*pitch**2 >= MIN_AREA_MM2)
    return {key:summarize(rows) for key,rows in data.items()}


def depth_stage(pitch, width, surface):
    """256 phases; affine background known, bowl/ripple were not subtracted."""
    c = grid(pitch,5)
    y,x = np.meshgrid(c,c,indexing="ij")
    base = .02*x - .03*y
    data = {k:[] for k in ("legacy","window_only","metric")}
    for dx,dy in offsets(pitch,16):
        groove = (.18*np.maximum(1.-np.abs((x-dx)/(width/2)),0.)*(np.abs(y-dy)<1.5)
                  if width else np.zeros_like(x))
        warp = .035*(x*x+.6*y*y) if surface=="bowl" else (
               .04*np.cos(2*np.pi*(x-dx)/.65)*np.cos(2*np.pi*(y-dy)/.83) if surface=="ripple" else 0.)
        z = base+warp-groove
        legacy_relief = local_relief(z,base)
        physical_relief = metric_relief(z,base,pitch)
        legacy,_ = _depit_mask_3x3(legacy_relief>DEPTH_MM)
        window,_ = _depit_mask_3x3(physical_relief>DEPTH_MM)
        physical = metric_components(physical_relief>DEPTH_MM,pitch)
        for key,mask in (("legacy",legacy),("window_only",window),("metric",physical)):
            append(data[key],mask,groove>DEPTH_MM,pitch,mask.sum() >= MIN_CARVED_PIXELS if key!="metric"
                   else mask.sum()*pitch**2 >= MIN_AREA_MM2)
    return {key:summarize(rows) for key,rows in data.items()}


def report():
    return {"scope":"analytic raster preflight only; no Survey decisions, mesh measurements or model",
            "parameters":{"pitches_mm":PITCHES_MM,"depth_threshold_mm":DEPTH_MM,
                          "min_area_mm2":MIN_AREA_MM2,"component_area_mm2":SMALL_COMPONENT_MM2,
                          "component_span_mm":MIN_SPAN_MM,"nominal_closing_width_mm":WINDOW_MM,
                          "smooth_sigma_mm":SIGMA_MM},
            "ideal":{str(p):{name:ideal_stage(p,w,h) for name,w,h in
                     [("square",.45,.45),("thin",.12,4.),("pit",.10,.10),("broad_pit",.50,.50)]}
                     for p in PITCHES_MM},
            "depth":{str(p):{f"{surface}_{w:.2f}":depth_stage(p,w,surface) for surface,w in
                     [("plane",.08),("plane",.12),("plane",.24),("plane",.48),("plane",.96),
                      ("plane",0.),("bowl",0.),("bowl",.48),("ripple",0.),("ripple",.48)]}
                     for p in PITCHES_MM}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    path=parser.parse_args().out
    path.write_text(json.dumps(report(),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
