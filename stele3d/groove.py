"""A prompted geometric measurement, not a crack classifier."""
import numpy as np
from scipy.ndimage import map_coordinates, median_filter


def trace_groove(depth, polyline, radius_px):
    H,W=depth.shape
    poly=np.asarray(polyline,float)/1000*np.array([W,H])-.5
    dist=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(poly,axis=0),axis=1))]
    if dist[-1]<max(14.,radius_px*2): raise ValueError("Groove trace is too short")
    unique=np.r_[True,np.diff(dist)>1e-8]
    ds=np.linspace(0,dist[-1],min(480,max(24,round(dist[-1]/1.6))))
    path=np.stack([np.interp(ds,dist[unique],poly[unique,k]) for k in range(2)],axis=1)
    smooth=np.stack([median_filter(c,size=5,mode="nearest") for c in path.T],axis=1)
    dv=np.gradient(smooth,axis=0)
    norm=np.linalg.norm(dv,axis=1)
    good=norm>1e-8
    if not good.any(): raise ValueError("Degenerate groove geometry")
    dv[~good]=dv[np.flatnonzero(good)[np.abs(np.flatnonzero(~good)[:,None]-np.flatnonzero(good)).argmin(1)]]
    perp=np.stack([-dv[:,1],dv[:,0]],axis=1)/np.linalg.norm(dv,axis=1)[:,None]
    r=int(radius_px)
    offsets=np.arange(-r,r+1,dtype=float)
    pos=path[:,None,:]+perp[:,None,:]*offsets[None,:,None]
    finite=np.isfinite(depth)
    hits=map_coordinates(finite.astype(float),[pos[:,:,1],pos[:,:,0]],order=1,mode="constant",cval=0)
    vals=map_coordinates(np.nan_to_num(depth,nan=0.),[pos[:,:,1],pos[:,:,0]],order=1,mode="constant",cval=0)
    vals[hits<.99]=np.nan
    usable=np.count_nonzero(np.isfinite(vals),axis=1)>=len(offsets)*.75
    if usable.mean()<.82: raise ValueError("Too many no-hit cross-sections; narrow the search or split the trace")
    score=np.full_like(vals,-2.)
    width=len(offsets)
    for i,x in enumerate(vals):
        if not usable[i]:
            score[i]=-.2*(offsets/r)**2
            continue
        med=np.nanmedian(x)
        q=np.nanpercentile(x,92)
        if q<=med+1e-12: continue
        score[i]=np.nan_to_num(np.clip((x-med)/(q-med),-.3,2.),nan=-2.)-.22*(offsets/r)**2
    # Continuity penalty biases the prior toward the indicated channel, avoiding jumps to adjacent lettering.
    penalty=.12*np.abs(offsets[:,None]-offsets[None,:])
    parents=np.empty_like(score,dtype=int)
    acc=score[0].copy()
    for i in range(1,len(path)):
        tr=acc[:,None]-penalty
        parents[i]=np.argmax(tr,axis=0)
        acc=score[i]+tr[parents[i],np.arange(width)]
    take=np.empty(len(path),dtype=int); take[-1]=np.argmax(acc)
    for i in range(len(take)-2,-1,-1): take[i]=parents[i+1,take[i+1]]
    left=np.zeros(len(path));right=left.copy();strong=np.zeros(len(path),bool)
    for i,(x,k) in enumerate(zip(vals,take)):
        left[i]=offsets[k]-.55;right[i]=offsets[k]+.55
        if not usable[i] or not np.isfinite(x[k]):
            continue
        med=np.nanmedian(x)
        noise=np.nanmedian(np.abs(x-med))*1.4826
        peak=x[k]-med
        if peak<=max(noise*2.4,1e-9):
            continue
        strong[i]=True
        thresh=med+peak*.52
        a,k2=k,k
        while a>0 and np.isfinite(x[a-1]) and x[a-1]>=thresh:a-=1
        while k2<width-1 and np.isfinite(x[k2+1]) and x[k2+1]>=thresh:k2+=1
        left[i]=offsets[a]-.45;right[i]=offsets[k2]+.45
    if strong.mean()<.75:
        raise ValueError("No continuous supported depression along the proposed path")
    # Interpolate only the visually suggested width across a few weak cross-sections;
    # diagnostics retain the raw support ratio and make no claim of material there.
    left=np.interp(ds,ds[strong],left[strong])
    right=np.interp(ds,ds[strong],right[strong])
    left=median_filter(left,size=5,mode="nearest"); right=median_filter(right,size=5,mode="nearest")
    p1=path+perp*left[:,None];p2=path+perp*right[:,None]
    idx=np.round(np.linspace(0,len(path)-1,16)).astype(int)
    q=np.r_[p1[idx],p2[idx[::-1]]]
    q=np.clip(np.rint((q+.5)/[W,H]*1000),0,1000).astype(int)
    # Collapse duplicates after normalized bounds quantization.
    q=[p for i,p in enumerate(q.tolist()) if i==0 or not np.array_equal(p,q[i-1])]
    return {"suggested_polygon_1000":q,"strong_section_fraction":float(strong.mean()),
            "median_width_px":float(np.median(right-left)),
            "note":"Width estimated from the aligned observation's local depth response; manually verify it is a crack, not carved text."}
