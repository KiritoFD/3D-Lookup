"""A bounded source-Mesh query for a repair-blocking hypothesis.

Look for positive-area original triangles inside the interior raster no-hit footprint.
This is deliberately independent of depth, text, display shading and the reader's score.
It is a conservative 2D projection check, not a 3D intersection or historic-loss test.
"""
import numpy as np
from scipy.ndimage import binary_erosion

PAIR_LIMIT=65_536
FACE_LIMIT=16_000_000
CHUNK=65_536


def _rectangles(mask):
    """Merge identical horizontal runs; rectangles cover each selected pixel cell once."""
    live={}
    rects=[]
    for y,row in enumerate(mask):
        ix=np.flatnonzero(np.diff(np.r_[False,row,False]))
        now={(int(a),int(b)) for a,b in zip(ix[::2],ix[1::2])}
        rects.extend((a,y0,b,y) for (a,b),y0 in live.items() if (a,b) not in now)
        live={p:live.get(p,y) for p in sorted(now)}
    rects.extend((a,y0,b,len(mask)) for (a,b),y0 in live.items())
    return np.asarray(rects,dtype=float).reshape(-1,4)


def _clip_weights(tri,rect):
    """Clip a triangle against an open-cell rectangle; carry original barycentrics."""
    ring=np.eye(3)
    for axis,bound,sign in ((0,rect[0],1),(0,rect[2],-1),(1,rect[1],1),(1,rect[3],-1)):
        values=sign*(ring@tri[:,axis]-bound)
        out=[]
        for ia,b in enumerate(ring):
            a=ring[ia-1]; da,db=values[ia-1],values[ia]
            if (da>=0)!=(db>=0):
                out.append(a+(da/(da-db))*(b-a))
            if db>=0: out.append(b)
        if len(out)<3: return None
        ring=np.asarray(out)
    poly=ring@tri
    p=poly-poly[0]
    area=.5*abs(float(np.sum(p[:-1,0]*p[1:,1]-p[:-1,1]*p[1:,0])))
    if area<=1e-12: return None
    return area,ring.mean(0),poly


def verify_gap(mesh,camera,nohit,*,pair_limit=PAIR_LIMIT):
    """Stop on the first reproducible counterexample, or hold if a bounded search cannot finish."""
    if nohit.shape!=(camera.height,camera.width):
        raise ValueError("Gap probe mask/camera mismatch")
    core=binary_erosion(nohit,structure=np.ones((3,3),bool))
    rects=_rectangles(core)
    count=int(core.sum())
    base={"method":"source_mesh_projected_interior_v1","core_cells":count,"excluded_border_cells":int(nohit.sum())-count,
          "triangle_rectangle_pairs_checked":0,"scanned_faces":0,"witness":None}
    def row(status,**kwargs):
        return {**base,"status":status,**kwargs}
    if not len(rects): return row("unresolved_no_interior")
    if len(mesh.faces)>FACE_LIMIT: return row("unresolved_face_budget")
    # Prioritize largest interior runs so genuine counterexamples hit earlier in the pair budget.
    rect_areas=(rects[:,2]-rects[:,0])*(rects[:,3]-rects[:,1])
    rects=rects[np.argsort(-rect_areas,kind="stable")]
    crop_min=rects[:,:2].min(0); crop_max=rects[:,2:].max(0)
    grid=np.array([camera.width,camera.height])
    for start in range(0,len(mesh.faces),CHUNK):
        batch=mesh.faces[start:start+CHUNK]
        # Keep arithmetic in pixel-cell coordinates (centers are at integer + 0.5).
        tris=camera.project(mesh.vertices[batch])[...,:2]*grid
        low,high=tris.min(1),tris.max(1)
        e1=tris[:,1]-tris[:,0]; e2=tris[:,2]-tris[:,0]
        non_degen=np.abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0])>2e-12
        base["scanned_faces"]+=len(batch)
        broad=np.flatnonzero(non_degen & ((high>crop_min)&(low<crop_max)).all(1))
        for i in broad:
            # Count broad-phase box/rectangle work as well, including pairs that miss.
            if base["triangle_rectangle_pairs_checked"]+len(rects)>pair_limit:
                return row("unresolved_pair_budget")
            base["triangle_rectangle_pairs_checked"]+=len(rects)
            candidates=np.flatnonzero(((high[i]>rects[:,:2])&(low[i]<rects[:,2:])).all(1))
            for ri in candidates:
                result=_clip_weights(tris[i],rects[ri])
                if result is None: continue
                area,weights,poly=result
                point=weights@mesh.vertices[batch[i]]
                return row("source_geometry_in_raster_gap",witness={
                    "face_id":int(start+i),"barycentric_12":weights[1:].tolist(),
                    "xyz_canonical":point.tolist(),"clipped_area_in_pixel_cells":area,
                    "camera_uv_bounds":np.r_[poly.min(0)/grid,poly.max(0)/grid].tolist()})
    return row("no_source_triangle_in_tested_interior")
