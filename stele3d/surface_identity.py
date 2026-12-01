"""Group two opposite appearances of one source surface without deleting real back faces."""
from dataclasses import asdict
import numpy as np
from .geometry import Camera

OPPOSITE={"front":"back","back":"front"}


def opposite_camera(cam):
    # Flip camera x; keep the world ray although looking from the other direction.
    a,b,c,d=cam.window
    return type(cam)(OPPOSITE[cam.panel],cam.origin,(-np.asarray(cam.right)).tolist(),cam.up,
                     (-np.asarray(cam.normal)).tolist(),[-c,b,-a,d],cam.width,cam.height)


def evidence(z,face,opposite_z,opposite_face,span):
    """All arrays indexed in the current view after the opposite x axis was flipped."""
    hit=face>=0
    both=hit&(opposite_face>=0)
    # This is a floating-point roundoff allowance, not a physical noise band.
    same_point=np.zeros_like(hit)
    same_point[both]=np.abs(z[both]+opposite_z[both])<=64*np.finfo(float).eps*span
    return {"source":same_point&(face==opposite_face),
            "coincident_ambiguous":same_point&(face!=opposite_face),
            "distinct":hit&~same_point}


def counts(masks,selection=np.s_[:,:]):
    return {k:int(mask[selection].sum()) for k,mask in masks.items()}


def alias_only(c):
    total=sum(c.values())
    return c["source"]>=64 and c["source"]>=.98*total and c["distinct"]==0


def permits_claim(c):
    # A mixed crop may still independently support a claim. Tiny border fragments
    # are not evidence that the whole mirrored glyph is a second inscription.
    return c["distinct"]>=max(8,.90*sum(c.values()))


def classify(mesh,engine,front,back):
    """Gate deduplication on already-visible overlap and original triangle winding."""
    fcam=Camera(**front["camera"])
    bcam=Camera(**back["camera"])
    expected=asdict(opposite_camera(fcam)); actual=asdict(bcam)
    identity={"status":"unpaired_grid","owner_panel":None,"shadow_panel":None}
    if any(expected[k]!=actual[k] for k in ("panel","width","height")) or any(
        not np.allclose(expected[k],actual[k],rtol=0,atol=64*np.finfo(float).eps*
                        (mesh.span if k in {"origin","window"} else 1.))
        for k in ("origin","right","up","normal","window")):
        return identity
    z,f,_,_=engine.raw(front)
    oz,of,_,_=engine.raw(back)
    oz,of=np.fliplr(oz),np.fliplr(of)
    masks=evidence(z,f,oz,of,mesh.span)
    c=counts(masks)
    bigger=max(int((f>=0).sum()),int((of>=0).sum()))
    common=c["source"]/max(1,bigger)
    frac=None
    if common>=.90 and c["source"]>=64:
        on=f[masks["source"]]
        # Uniform deterministic pixel subsample so area, not mesh tessellation, governs direction.
        on=on[::max(1,(len(on)+16383)//16384)]
        tri=mesh.vertices[mesh.faces[on]]
        n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        score=n@np.asarray(fcam.normal)/np.maximum(np.linalg.norm(n,axis=1),np.finfo(float).tiny)
        frac={"front":float(np.mean(score>.2)),"back":float(np.mean(score<-.2))}
        owner=max(frac,key=frac.get)
        if frac[owner]>=.90:
            identity={"status":"opposite_alias_screen_enabled","owner_panel":owner,"shadow_panel":OPPOSITE[owner]}
        else:
            identity["status"]="winding_ambiguous_keep_both"
    else:
        identity["status"]="insufficient_shared_surfaces_keep_both"
    return {**identity,"overview_pair":[front["id"],back["id"]],"same_source_fraction_over_larger_hit_count":common,
            "front_samples":c,"winding_fraction":frac}
