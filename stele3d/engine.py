"""On-disk observation receipts and space-addressed, read-only mesh queries."""
from dataclasses import asdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_fill_holes
from .geometry import Camera,bbox1000,pixel_slice,surface_base,draw,sha_file,local_relief,depth_layer


def inside(a,b,eps=1e-7):
    return a[0]>=b[0]-eps and a[1]>=b[1]-eps and a[2]<=b[2]+eps and a[3]<=b[3]+eps


def intersect(a,b):
    return [max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]


class Engine:
    def __init__(self,mesh,out):
        self.mesh=mesh; self.out=Path(out); (self.out/"evidence").mkdir(exist_ok=True,parents=True)
        self._last=(None,None)

    def samples(self,cam):
        key=repr(asdict(cam))
        if self._last[0]!=key:
            z,f,b=self.mesh.raster(cam)
            self._last=(key,(z,f,b,surface_base(z)))
        return self._last[1]

    def raw(self,meta):
        with np.load(self.out/meta["raw"],allow_pickle=False) as data:
            return tuple(data[k] for k in ("z","face_id","barycentric_12","base_z"))

    def render(self,name,panel,rect=None,res=512,modes=("neutral",),yaw=0.,pitch=0.,azimuth=40.,elevation=22.,
               parent=None,static_atlas=None,*,center_depth=None):
        aligned=not (yaw or pitch)
        if static_atlas is not None:
            if not aligned: raise ValueError("Atlas cannot orbit")
            ac=Camera(**static_atlas["camera"])
            assert ac.panel==panel
            a,b,c,d=ac.window
            R=self.mesh.frames[panel]
            off=np.asarray(ac.origin)@R[:2].T
            full=np.array([a,b,c,d])+np.tile(off,2)
            rect=full if rect is None else np.asarray(rect)
            width,height=full[2:]-full[:2]
            px=np.clip([int(np.floor((rect[0]-full[0])/width*ac.width)),
                int(np.floor((full[3]-rect[3])/height*ac.height)),
                int(np.ceil((rect[2]-full[0])/width*ac.width)),
                int(np.ceil((full[3]-rect[1])/height*ac.height))],0,[ac.width,ac.height,ac.width,ac.height])
            x0,y0,x1,y1=px
            if x1<=x0 or y1<=y0: raise ValueError("EMPTY_HIT")
            newwin=[a+x0*ac.pitch[0], d-y1*ac.pitch[1], a+x1*ac.pitch[0],d-y0*ac.pitch[1]]
            cam=Camera(panel,ac.origin,ac.right,ac.up,ac.normal,newwin,int(x1-x0),int(y1-y0))
            rect=np.asarray(newwin)+np.tile(off,2)
            z,f,b,base=(x[y0:y1,x0:x1] for x in self.raw(static_atlas))
        else:
            cam=self.mesh.camera(panel,rect,res,yaw,pitch,center_depth=center_depth)
            z,f,b,base=self.samples(cam)
        rect=np.asarray(self.mesh.bounds[panel] if rect is None else rect).tolist()
        if static_atlas is None:
            normal,tex=self.mesh.color_and_normals(f,b,cam,"texture" in modes)
        root=self.out/"evidence"
        raw=root/f"{name}.npz"
        local=local_relief(z,base) if "relief_local" in modes else None
        np.savez_compressed(raw,z=z,face_id=f,barycentric_12=b,base_z=base,
                            **({"local_relief":local} if local is not None else {}))
        images={}; layer_note=None
        for mode in modes:
            p=root/f"{name}_{mode}.png"
            if static_atlas is not None:
                with Image.open(self.out/static_atlas["images"][mode]) as img:
                    img.crop((x0,y0,x1,y1)).save(p)
            elif mode=="height_layered":
                layer_img,layer_note=depth_layer(z,cam.pitch)
                layer_img.save(p)
            else:
                draw(mode,z,base,normal,tex,azimuth,elevation,local=local).save(p)
            images[mode]=str(p.relative_to(self.out))
        valid=f>=0
        provenance={}
        if self.mesh.synthetic_faces is not None:
            n=int(self.mesh.synthetic_hit_mask(f).sum())
            provenance["publisher_synthetic_hit_samples"]=n
        return {**provenance,"id":name,"panel":panel,"mesh_sha256":self.mesh.hash,
            "camera":asdict(cam),"canonical_rect":rect,"aligned":aligned,"unit":self.mesh.unit,
            "pixel_pitch":cam.pitch,"hit_fraction":float(valid.mean()),"images":images,
            "quality_flags":(["no_surface_hit"] if not valid.any() else [])+
                    (["model_unit_not_calibrated"] if self.mesh.unit=="model_unit" else []),
            "raw":str(raw.relative_to(self.out)),"raw_sha256":sha_file(raw),
            "image_sha256":{k:sha_file(self.out/v) for k,v in images.items()},"parent_view_id":parent,
            "provenance":"static_atlas_crop" if static_atlas else "mesh",
            "display_legend":{m:{"validity":"magenta = enclosed no hit in this view, dark = exterior, pale = measured",
                                  "relief_local":"dark = local depression; scale display-adaptive, not damage GT",
                                  "height_layered":"orange is a measured foreground hit in a separated interval; it is not missing",
                                  "rubbing":"dark = relative depression to fitted reference, display-adaptive"}.get(m,"")
                              for m in modes},
            "height_layered":layer_note,
            "light":{"azimuth_deg":azimuth,"elevation_deg":elevation}}

    def locate(self,meta,box,padding=0.):
        cam=Camera(**meta["camera"])
        frame=self.mesh.frames[cam.panel]
        xy=bbox1000(box)
        z,f,b,_=self.raw(meta)
        sl,(x0,y0,x1,y1)=pixel_slice(cam,box)
        good=f[sl]>=0
        zh=z[sl]
        if meta["aligned"]:
            a,b0,c,d=xy
            corners=cam.unproject([a,c],[d,b0],[0,0]) @ frame[:2].T
            lo,hi=corners.min(0),corners.max(0)
        else:
            if not good.any(): raise ValueError("EMPTY_HIT: no measured depth in angled bbox")
            y,x=np.nonzero(good)
            points=cam.unproject((x+x0+.5)/cam.width,(y+y0+.5)/cam.height,zh[good]) @ frame[:2].T
            ext=max(cam.pitch)/2
            lo,hi=points.min(0)-ext,points.max(0)+ext
        delta=(hi-lo)*padding
        rect=intersect(np.r_[lo-delta,hi+delta],self.mesh.bounds[cam.panel])
        if rect[0]>=rect[2] or rect[1]>=rect[3]: raise ValueError("EMPTY_HIT")
        points3d=None
        if good.any():
            y,x=np.nonzero(good)
            pts=cam.unproject((x+x0+.5)/cam.width,(y+y0+.5)/cam.height,zh[good])
            points3d=[pts.min(0).tolist(),pts.max(0).tolist()]
        return rect, f[sl][good], b[sl][good],points3d

    def groove_overlay(self,meta,polygon,ident):
        """Color overlay; diagnostic only, linked to the unmodified relief image."""
        with Image.open(self.out/meta["images"]["relief_local"]) as source:
            base=source.convert("RGBA")
        w,h=base.size
        layer=Image.new("RGBA",(w,h))
        ImageDraw.Draw(layer).polygon([(x*w/1000,y*h/1000) for x,y in polygon],fill=(35,245,170,145))
        path=self.out/f"evidence/{ident}_proposal.png"
        Image.alpha_composite(base,layer).convert("RGB").save(path)
        return {"path":str(path.relative_to(self.out)),"sha256":sha_file(path),"width":w,"height":h}
    
    def damage_geometry(self,meta,vertices):
        """Polygon on the frontal view; keep observed and unobserved supports distinct."""
        if not meta["aligned"]:
            raise ValueError("Damage polygon requires frontal evidence; attach oblique supporting views separately")
        cam=Camera(**meta["camera"])
        x,y=np.asarray(vertices,dtype=float).T/1000
        pos=cam.unproject(x,y,np.zeros_like(x))
        xy=pos@self.mesh.frames[cam.panel][:2].T
        bitmap=Image.new("L",(cam.width,cam.height),0)
        ImageDraw.Draw(bitmap).polygon(list(zip(x*cam.width-.5,y*cam.height-.5)),fill=1)
        sel=np.asarray(bitmap,dtype=bool)
        if sel.sum()<4:
            raise ValueError("Damage polygon under-resolved")
        _,f,b,_=self.raw(meta)
        hit=f>=0
        enclosed=binary_fill_holes(hit)&~hit
        valid=sel&hit
        x0,y0=xy.min(0);x1,y1=xy.max(0)
        return {"canonical_rect":[x0,y0,x1,y1],"panel_polygon":xy.tolist(),
                "pixel_count":int(sel.sum()),"hit_count":int(valid.sum()),
                "enclosed_miss_count":int((sel&enclosed).sum())},f[valid],b[valid]

    def profile(self,meta,line,n=128):
        cam=Camera(**meta["camera"])
        vals=np.asarray(line,float)/1000
        a,b,c,d=cam.window
        pts=np.concatenate([np.linspace(start,end,int(max(2,np.ceil(n*np.linalg.norm(end-start)/
                         max(np.linalg.norm(np.diff(vals,axis=0),axis=1).sum(),1e-12)))),
                         endpoint=i==len(vals)-2) for i,(start,end) in enumerate(zip(vals[:-1],vals[1:]))])
        # Exact orthographic intersections at arbitrary subpixel line samples,
        # by testing projected candidate triangles inside the polyline bounds.
        p=cam.project(self.mesh.vertices)
        groups=[]
        lo,hi=pts.min(0),pts.max(0)
        for start in range(0,len(self.mesh.faces),200_000):
            tris=p[self.mesh.faces[start:start+200_000]]
            mn,mx=tris[:,:,:2].min(1),tris[:,:,:2].max(1)
            f0=np.flatnonzero(((mn<=hi)&(mx>=lo)).all(1))
            groups.append((f0+start,mn[f0],mx[f0],tris[f0]))
        f0,mn,mx,tris=(np.concatenate(v) for v in zip(*groups))
        z=np.full(len(pts),np.nan); fid=np.full(len(pts),-1,dtype=int)
        for i,pt in enumerate(pts):
            ids=np.flatnonzero(((mn<=pt)&(mx>=pt)).all(1))
            t=tris[ids]; e=t[:,1]-t[:,0]; g=t[:,2]-t[:,0]; delta=pt-t[:,0,:2]
            det=e[:,0]*g[:,1]-e[:,1]*g[:,0]
            nonzero=np.abs(det)>1e-13
            det=np.where(nonzero,det,1.)
            u=(delta[:,0]*g[:,1]-delta[:,1]*g[:,0])/det
            v=(e[:,0]*delta[:,1]-e[:,1]*delta[:,0])/det
            good=nonzero&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)
            idx=np.flatnonzero(good)
            if len(idx):
                zz=t[idx,0,2]+u[idx]*e[idx,2]+v[idx]*g[idx,2]
                best=idx[int(np.argmax(zz))]
                z[i]=t[best,0,2]+u[best]*e[best,2]+v[best]*g[best,2]
                fid[i]=f0[ids[best]]
        distances=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0)*[c-a,d-b],axis=1))]
        xx=np.clip((pts[:,0]*cam.width).astype(int),0,cam.width-1)
        yy=np.clip((pts[:,1]*cam.height).astype(int),0,cam.height-1)
        # Use the parent observation's robust reference plane only as a derived depth.
        base=self.raw(meta)[3][yy,xx]
        raw=lambda array:[float(x) if np.isfinite(x) else None for x in array]
        return {"view_id":meta["id"],"unit":self.mesh.unit,"distance":raw(distances),
                "depth_axis_toward_camera":raw(z),"derived_base_minus_surface":raw(base-z),
                "face_ids":fid.tolist(),"hit_fraction":float(np.isfinite(z).mean()),
                "note":"Distances are along the orthographic image plane; depth is camera-relative. Reference-plane differences are derived."}
