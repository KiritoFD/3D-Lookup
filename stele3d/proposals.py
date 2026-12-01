"""Conservative host-only proposals. Neither a predicted glyph nor a damage diagnosis."""
import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, label
from .geometry import Camera, pixel_slice
from .groove import trace_groove


def grid_gaps(glyphs):
    """Infer only interior holes of a well-supported locally rectangular layout."""
    if len(glyphs)<9: return []
    rects=np.asarray([g.get("layout_bbox_1000",g["bbox_1000"]) for g in glyphs],float)
    sizes=rects[:,2:]-rects[:,:2]
    w,h=np.median(sizes,axis=0)
    # A long blank mark often spans multiple columns/rows; it is not valid grid occupancy.
    keep=np.array([g.get("observed_text") is not None for g in glyphs]) | ((sizes[:,0]<=1.7*w)&(sizes[:,1]<=1.7*h))
    rects=rects[keep]; sizes=sizes[keep]
    if len(rects)<9: return []
    mids=(rects[:,:2]+rects[:,2:])/2
    if min(w,h)<20 or np.max(np.median(np.abs(sizes-[w,h]),axis=0)/[w,h])>.22: return []
    def bins(axis,span):
        out=[]
        for i in np.argsort(mids[:,axis],kind="stable"):
            if not out or mids[i,axis]-np.median(mids[out[-1],axis])>.55*span: out.append([])
            out[-1].append(i)
        centers=np.array([np.median(mids[b,axis]) for b in out])
        delta=np.diff(centers)
        if len(out)<3 or min(map(len,out))<2 or (min(delta)<.85*span or
                max(np.abs(delta-np.median(delta)))>.25*np.median(delta)): return None
        return centers,{i:k for k,g in enumerate(out) for i in g}
    x=bins(0,w); y=bins(1,h)
    if x is None or y is None: return []
    xs,ix=x;ys,iy=y
    occupied={(iy[i],ix[i]) for i in range(len(rects))}
    if len(occupied)<.72*len(xs)*len(ys) or len(occupied)!=len(rects): return []
    result=[]
    for i,cy in enumerate(ys[1:-1],1):
        for j,cx in enumerate(xs[1:-1],1):
            if ((i,j) in occupied or not any((a,j) in occupied for a in range(i))
                  or not any((a,j) in occupied for a in range(i+1,len(ys)))
                  or not any((i,b) in occupied for b in range(j))
                  or not any((i,b) in occupied for b in range(j+1,len(xs)))): continue
            bb=np.rint([cx-w/2,cy-h/2,cx+w/2,cy+h/2]).astype(int).tolist()
            if min(bb)>=0 and max(bb)<=1000: result.append(bb)
    return result[:3]


def narrow_grooves(engine, ref, glyphs, limit=2):
    """Rank slender measured channels between glyphs, then fit cross-sections and width."""
    if not ref["aligned"] or "relief_local" not in ref["images"]: return []
    with np.load(engine.out/ref["raw"],allow_pickle=False) as data:
        local=data["local_relief"]
    H,W=local.shape
    # Suppress glyph boxes and exterior/no-hit boundaries before candidate extraction.
    outside=np.zeros(local.shape,bool)
    cam=Camera(**ref["camera"])
    for g in glyphs:
        box=g.get("layout_bbox_1000",g["bbox_1000"])
        sl,_=pixel_slice(cam,box)
        outside[sl]=True
    finite=np.isfinite(local)
    use=finite & ~binary_dilation(outside,iterations=2) & ~binary_dilation(~finite,iterations=4)
    if use.sum()<100: return []
    values=local[use]
    mid=np.median(values)
    sigma=1.4826*np.median(np.abs(values-mid))
    length_floor=max(24.,.10*max(H,W))
    found=[]
    for q in (97,94,91):
        th=max(np.percentile(values,q),mid+max(4.5*sigma,1e-10))
        channel=(local>th)&use
        blob,n=label(binary_closing(channel,structure=np.ones((3,3)))&use,structure=np.ones((3,3)))
        counts=np.bincount(blob.ravel())
        for k in sorted(range(1,n+1),key=lambda i:-counts[i])[:14]:
            if counts[k]<length_floor: continue
            yy,xx=np.nonzero(blob==k)
            xy=np.c_[xx,yy].astype(float)
            ctr=xy.mean(0); p=xy-ctr
            eig,basis=np.linalg.eigh(p.T@p/len(p))
            if min(eig)<0 or np.sqrt(eig[1]/max(eig[0],1.))<4.5: continue
            pos=p@basis[:,1]
            lo,hi=np.percentile(pos,[2,98])
            if hi-lo<length_floor or counts[k]/(hi-lo)>.040*max(H,W):continue
            bins=np.linspace(lo,hi,11)
            line=[]
            for a,b in zip(bins[:-1],bins[1:]):
                keep=(pos>=a)&(pos<=b)
                if keep.sum()>=3: line.append(np.median(xy[keep],axis=0))
            if len(line)<8: continue
            coords=np.clip(np.rint((np.array(line)+.5)/[W,H]*1000),0,1000).astype(int).tolist()
            try:
                fit=trace_groove(local,coords,max(5,round(.015*max(H,W))))
            except ValueError:
                continue
            if fit["strong_section_fraction"]<.80 or fit["median_width_px"]>.02*max(H,W): continue
            if any(np.linalg.norm(ctr-o[1])<.06*max(H,W) for o in found): continue
            fit["polyline_1000"]=coords
            fit["proposal_only"]=True
            found.append(((hi-lo)*fit["strong_section_fraction"],ctr,fit))
    return [x[2] for x in sorted(found,key=lambda x:-x[0])[:limit]]
