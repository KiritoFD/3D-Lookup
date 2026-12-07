"""CPU orthographic triangle rasterization; original surface, no upscaling."""
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import math
import numpy as np
from PIL import Image
from .source_provenance import gigamesh_header, synthetic_vertices
from scipy.ndimage import binary_fill_holes, gaussian_filter, grey_closing, distance_transform_edt


def sha_file(path):
    with open(path, "rb") as f:
        h = sha256()
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def normalized(x):
    x = np.asarray(x)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-20)


AXES = {
    "front": ((1,0,0),(0,1,0),(0,0,1)),
    "back": ((-1,0,0),(0,1,0),(0,0,-1)),
    "right": ((0,0,-1),(0,1,0),(1,0,0)),
    "left": ((0,0,1),(0,1,0),(-1,0,0)),
    "top": ((1,0,0),(0,0,-1),(0,1,0)),
    "bottom": ((1,0,0),(0,0,1),(0,-1,0)),
}
MODES = ("neutral", "raking_light", "height", "height_layered", "normal_rgb", "rubbing", "texture", "relief_local", "validity")


@dataclass
class Camera:
    panel: str
    origin: list
    right: list
    up: list
    normal: list
    window: list                  # left, bottom, right, top in this camera frame
    width: int
    height: int

    @property
    def basis(self):
        return np.array([self.right, self.up, self.normal])

    @property
    def pitch(self):
        a,b,c,d = self.window
        return [(c-a)/self.width, (d-b)/self.height]

    def project(self, xyz):
        p = (np.asarray(xyz) - self.origin) @ self.basis.T
        a,b,c,d = self.window
        return np.stack(((p[...,0]-a)/(c-a), (d-p[...,1])/(d-b), p[...,2]), axis=-1)

    def unproject(self, x, y, z):
        a,b,c,d = self.window
        return np.stack([a+np.asarray(x)*(c-a), d-np.asarray(y)*(d-b), z], axis=-1) @ self.basis + self.origin


def bbox1000(box):
    if not isinstance(box, list) or len(box)!=4 or any(type(x) is not int or not 0<=x<=1000 for x in box):
        raise ValueError(f"INVALID_ARGS: bbox_1000 must be four integers 0..1000, got {box!r}")
    a,b,c,d = box
    if a>=c or b>=d:
        raise ValueError("INVALID_BBOX")
    return np.asarray(box)/1000


def pixel_slice(camera, box):
    x0,y0,x1,y1 = bbox1000(box)
    a,b,c,d = np.ceil(np.array([x0,y0,x1,y1])*[camera.width,camera.height,camera.width,camera.height]-.5).astype(int)
    return np.s_[b:d,a:c], (a,b,c,d)


class Mesh:
    def __init__(self, path, unit="model_unit", scale=1.):
        import trimesh
        self.path=Path(path)
        if self.path.suffix.lower() not in {".ply",".obj",".glb",".stl",".gltf"}:
            raise ValueError("Expected OBJ, PLY, GLB, glTF or STL")
        if unit not in {"mm","m","model_unit"} or not np.isfinite(scale) or scale<=0 or (unit=="model_unit" and scale!=1):
            raise ValueError("Invalid unit/scale; calibrated scale requires mm or m")
        self.hash=sha_file(path)
        # Companion glTF/OBJ assets are read only from the mesh directory.
        self.dependencies={}
        parent=self.path.resolve().parent
        deps=self.dependencies
        class CheckedResolver(trimesh.resolvers.FilePathResolver):
            def get(self,name):
                candidate=self.absolute(str(name))
                if not candidate.is_relative_to(parent) or candidate.suffix.lower() not in {
                        ".bin",".mtl",".png",".jpeg",".jpg",".webp",".tiff",".tif",".bmp",".ktx2",".dds",".tga"}:
                    raise ValueError("Unsupported or out-of-root companion asset")
                data=candidate.read_bytes()
                deps[str(candidate.relative_to(parent))]=sha256(data).hexdigest()
                return data
            def write(self,*args,**kwargs):
                raise ValueError("Mesh loading is read-only")
        scene=trimesh.load_scene(path,resolver=CheckedResolver(parent),allow_remote=False,process=False)
        vertices, faces, normals, self.parts = [], [], [], []
        gigamesh = gigamesh_header(self.path)
        marked_parts = []
        tagged_vertices = 0
        declared_parts = 0
        offset=0
        head=0
        for node in sorted(scene.graph.nodes_geometry):
            transform, key = scene.graph[node]
            part=scene.geometry[key]
            if not isinstance(part,trimesh.Trimesh) or not len(part.faces):
                continue
            v=trimesh.transform_points(part.vertices,transform)
            f=np.array(part.faces, dtype=np.int64,copy=True)
            if gigamesh:
                tags = synthetic_vertices(part)
                if tags is not None:
                    declared_parts += 1
                    tagged_vertices += int(tags.sum())
                marked_parts.append(tags[f].any(1) if tags is not None else np.zeros(len(f),bool))
            if np.linalg.det(transform[:3,:3])<0:
                f=f[:,::-1]
            # Large scans use geometric face normals on demand; avoid constructing
            # a huge vertex-to-face sparse smoother just to color a small viewport.
            n=(normalized(np.asarray(part.vertex_normals) @ np.linalg.inv(transform[:3,:3]))
               if len(f)<=1_000_000 else None)
            visual=part.visual
            sampler=None
            if visual.kind=="texture" and visual.uv is not None:
                material=visual.material
                pic=getattr(material,"baseColorTexture",None) or getattr(material,"image",None)
                if pic is not None:
                    sampler=("uv",np.asarray(visual.uv),np.asarray(pic.convert("RGB")))
            elif visual.kind=="vertex":
                sampler=("vertex",np.asarray(visual.vertex_colors)[:,:3])
            elif visual.kind=="face":
                sampler=("face",np.asarray(visual.face_colors)[:,:3])
            self.parts.append((head,head+len(f),offset,str(node),str(key),sampler))
            vertices.append(v); faces.append(f+offset); normals.append(n)
            offset+=len(v); head+=len(f)
        if not vertices:
            raise ValueError("No triangular surface; point clouds are not mesh input")
        xyz=vertices[0] if len(vertices)==1 else np.concatenate(vertices)
        if not np.isfinite(xyz).all():
            raise ValueError("Non-finite mesh coordinates")
        self.center=(xyz.max(0)+xyz.min(0))/2
        self.vertices=(xyz-self.center)*scale
        self.faces=faces[0] if len(faces)==1 else np.concatenate(faces)
        self.synthetic_faces = np.concatenate(marked_parts) if declared_parts else None
        self.face_provenance = {
            "status": ("publisher_gigamesh_vertex_flags" if declared_parts else
                       "gigamesh_flags_not_exported" if gigamesh else "no_recognized_acquisition_provenance"),
            "tagged_synthetic_vertices": tagged_vertices if declared_parts else None,
            "faces_touching_tagged_vertices": int(self.synthetic_faces.sum()) if declared_parts else None,
            "unmarked_is_not_independently_verified": True,
        }
        self.normals=(np.concatenate(normals) if all(x is not None for x in normals) else None)
        self.unit=unit
        self.scale=scale
        self.span=max(float(np.ptp(self.vertices,axis=0).max()),1e-9)
        self.frames={name:np.array(frame,dtype=float) for name,frame in AXES.items()}
        self.bounds={}
        for name, frame in self.frames.items():
            xy=self.vertices @ frame[:2].T
            low,high=xy.min(0),xy.max(0)
            pad=np.maximum((high-low)*.025,self.span*.001)
            self.bounds[name]=np.r_[low-pad,high+pad]

    def intact(self):
        parent=self.path.resolve().parent
        return sha_file(self.path)==self.hash and all((parent/k).is_file() and sha_file(parent/k)==v
                                                     for k,v in self.dependencies.items())

    def synthetic_hit_mask(self, face_ids):
        face_ids = np.asarray(face_ids)
        ret = np.zeros(face_ids.shape,bool)
        if self.synthetic_faces is not None:
            valid = face_ids >= 0
            ret[valid] = self.synthetic_faces[face_ids[valid]]
        return ret

    def manifest(self):
        stride=max(1,math.ceil(len(self.faces)/250_000))
        sampled=self.faces[::stride]
        edges=self.vertices[sampled[:,[1,2,0]]] - self.vertices[sampled]
        length=np.linalg.norm(edges,axis=2)
        return {"asset_id":"mesh_"+self.hash[:12],"mesh_sha256":self.hash,"unit":self.unit,
                "vertices":len(self.vertices),"faces":len(self.faces),"dependency_hashes":self.dependencies,"face_provenance":self.face_provenance,
                "edge_quantiles":np.quantile(length,[.05,.5,.95]).tolist(),
                "edge_quantile_face_count":len(sampled),
                "bounds":{k:v.tolist() for k,v in self.bounds.items()},
                "world_to_canonical":np.vstack((np.c_[np.eye(3)*self.scale,-self.center*self.scale],[0,0,0,1])).tolist(),
                "parts":[{"face_start":a,"face_end_exclusive":b,"node_id":node,"geometry_id":g,"color":s[0] if s else None}
                         for a,b,_,node,g,s in self.parts],
                "axis_convention":"canonical axes parallel to file; six candidate views; choose actual reading direction from evidence"}

    def camera(self,panel,rect=None,res=512,yaw=0.,pitch=0.,center_depth=None):
        rect=np.asarray(self.bounds[panel] if rect is None else rect,dtype=float)
        u,v,n=self.frames[panel]
        ctr=(rect[0]+rect[2])/2*u + (rect[1]+rect[3])/2*v
        origin=ctr
        if yaw or pitch:
            a,b=np.deg2rad([yaw,pitch])
            u,n=np.cos(a)*u-np.sin(a)*n, np.sin(a)*u+np.cos(a)*n
            v,n=np.cos(b)*v-np.sin(b)*n, np.sin(b)*v+np.cos(b)*n
            # Anchor orbit on the visible surface instead of the asset center.
            if center_depth is None:
                z,_,_=self.raster(self.camera(panel,rect,64))
                center_depth=float(np.nanmedian(z)) if np.isfinite(z).any() else 0.
            origin=ctr+center_depth*self.frames[panel][2]
        w,h=rect[2:]-rect[:2]
        W=max(1,round(res*w/max(w,h))); H=max(1,round(res*h/max(w,h)))
        return Camera(panel,origin.tolist(),u.tolist(),v.tolist(),n.tolist(),[-w/2,-h/2,w/2,h/2],W,H)

    def raster(self,cam):
        W,H=cam.width,cam.height
        p=cam.project(self.vertices)
        p[:,:2]*=[W,H]
        z=np.full(W*H,-np.inf); fid=np.full(W*H,-1,dtype=np.int32)
        bary=np.zeros((W*H,2),dtype=np.float32)
        # Bound all temporary triangle/coverage arrays independently of mesh size.
        for face_start in range(0,len(self.faces),200_000):
            tri=p[self.faces[face_start:face_start+200_000]]
            mn=np.maximum(np.ceil(tri[:,:,:2].min(1)-.5),0)
            mx=np.minimum(np.floor(tri[:,:,:2].max(1)-.5),[W-1,H-1])
            e=tri[:,1]-tri[:,0]; g=tri[:,2]-tri[:,0]
            det=e[:,0]*g[:,1]-e[:,1]*g[:,0]
            face_idx=np.flatnonzero(((mx>=mn).all(1)) & (np.abs(det)>1e-12))
            self._raster_chunk(tri,mn,mx,e,g,det,face_idx,face_start,W,z,fid,bary)
        z[~np.isfinite(z)]=np.nan
        return z.reshape(H,W),fid.reshape(H,W),bary.reshape(H,W,2)

    @staticmethod
    def _raster_chunk(tri,mn,mx,e,g,det,face_idx,face_start,W,z,fid,bary):
        area=np.prod(mx[face_idx]-mn[face_idx]+1,axis=1)
        for lower,upper in zip([0,4,16,64,256,1024,4096,16384,65536,262144,1048576],
                               [4,16,64,256,1024,4096,16384,65536,262144,1048576,float("inf")]):
            ii=face_idx[(area>lower)&(area<=upper)]
            chunk=max(1,min(65536,int(250000/min(upper,2097152))))
            for start in range(0,len(ii),chunk):
                ids=ii[start:start+chunk]
                lo=mn[ids].astype(int)
                wh=(mx[ids]-mn[ids]+1).astype(int)
                counts=wh[:,0]*wh[:,1]
                end=np.cumsum(counts)
                j=np.repeat(np.arange(len(ids)),counts)
                k=np.arange(end[-1])-np.repeat(end-counts,counts)
                xi=lo[j,0]+k%wh[j,0]; yi=lo[j,1]+k//wh[j,0]
                f=ids[j]
                dx=xi+.5-tri[f,0,0]; dy=yi+.5-tri[f,0,1]
                a=(dx*g[f,1]-dy*g[f,0])/det[f]
                b=(e[f,0]*dy-e[f,1]*dx)/det[f]
                good=(a>=-1e-9)&(b>=-1e-9)&(a+b<=1+1e-9)
                pos=(yi*W+xi)[good]; f=f[good]; a=a[good]; b=b[good]
                d=tri[f,0,2]+a*e[f,2]+b*g[f,2]
                order=np.lexsort((f,-d,pos))
                unique=np.r_[True,np.diff(pos[order])!=0] if len(order) else np.zeros(0,bool)
                k=order[unique]
                f=f+face_start
                sel=(d[k]>z[pos[k]])|((d[k]==z[pos[k]])&(f[k]<fid[pos[k]]))
                k=k[sel]; j=pos[k]
                z[j]=d[k]; fid[j]=f[k]; bary[j]=np.c_[a[k],b[k]]

    def color_and_normals(self,fid,bary,cam,want_texture=False):
        mask=fid>=0; f=fid[mask]; ab=bary[mask]
        weights=np.c_[1-ab.sum(1),ab]
        vi=self.faces[f]
        if self.normals is None:
            vv=self.vertices[vi]
            ns=np.cross(vv[:,1]-vv[:,0],vv[:,2]-vv[:,0])
        else:
            ns=np.einsum("ni,nij->nj",weights,self.normals[vi])
            # Some PLY exporters write invalid authored normals. Recover
            # shading from the native hit face without changing any ray data.
            fallback=(~np.isfinite(ns).all(1)) | (np.einsum("ni,ni->n",ns,ns)<=1e-24)
            if fallback.any():
                vv=self.vertices[vi[fallback]]
                ns[fallback]=np.cross(vv[:,1]-vv[:,0],vv[:,2]-vv[:,0])
        normals=normalized(ns) @ cam.basis.T
        normals[normals[:,2]<0]*=-1
        img=np.zeros((*fid.shape,3),dtype=np.float32); img[mask]=normals
        tex=None
        if want_texture:
            if not any(s for *_,s in self.parts):
                raise ValueError("UNSUPPORTED_MODE: no texture or colors")
            rgb=np.full((len(f),3),128,dtype=np.uint8)
            for begin,end,off,_,_,sampler in self.parts:
                if not sampler: continue
                take=(f>=begin)&(f<end)
                if sampler[0]=="uv":
                    uv=np.einsum("ni,nij->nj",weights[take],sampler[1][vi[take]-off])%1
                    pic=sampler[2]; H,W=pic.shape[:2]
                    rgb[take]=pic[np.minimum(H-1,((1-uv[:,1])*H).astype(int)),(uv[:,0]*W).astype(int)]
                elif sampler[0]=="face": rgb[take]=sampler[1][f[take]-begin]
                else: rgb[take]=np.einsum("ni,nij->nj",weights[take],sampler[1][vi[take]-off])
            tex=np.zeros((*fid.shape,3),dtype=np.uint8); tex[mask]=rgb
        return img,tex


def surface_base(z):
    good=np.isfinite(z)
    if not good.any(): return np.full_like(z,np.nan)
    # Upper-biased robust plane. Sample a bounded subset for numerical fits.
    y,x=np.indices(z.shape,dtype=float)
    A=np.stack([x/max(z.shape[1]-1,1), y/max(z.shape[0]-1,1), np.ones_like(x)],axis=-1)
    xx=A[good]; zz=z[good]
    stride=max(1,len(zz)//30000); xx=xx[::stride]; zz=zz[::stride]
    beta=np.linalg.lstsq(xx,zz,rcond=None)[0]
    for _ in range(4):
        res=zz-xx@beta
        scale=np.median(np.abs(res-np.median(res)))+1e-9
        weights=np.sqrt(np.minimum(1.,2.5*scale/np.maximum(np.abs(res),1e-9)) * np.where(res<0,.3,1.))
        beta=np.linalg.lstsq(xx*weights[:,None],zz*weights,rcond=None)[0]
    out=A@beta
    out[~good]=np.nan
    return out


def local_relief_window_px(shape):
    """Odd full side of the legacy closing footprint in raster pixels."""
    return max(3,min(17,(max(shape)//62)|1))


def local_relief(z,base):
    """Local upper envelope after detrending; never fills missing pixels as evidence."""
    mask=np.isfinite(z)
    if not mask.any(): return np.full_like(z,np.nan)
    residual=z-base
    if not mask.all():
        # Fill temporarily only for computing the morphological neighborhood.
        # Original no-hit pixels are still NaN in the returned scalar field.
        nearest=distance_transform_edt(~mask,return_distances=False,return_indices=True)
        residual=residual[tuple(nearest)]
    radius=local_relief_window_px(z.shape)
    upper=grey_closing(residual,size=(radius,radius),mode="nearest")
    upper=gaussian_filter(upper,sigma=max(1,radius/4),mode="nearest")
    rel=upper-residual
    rel[~mask]=np.nan
    return rel


def validity_colors(mask):
    """Magenta: enclosed no hit in THIS view; dark: exterior/unbounded no hit."""
    inside=binary_fill_holes(mask)
    out=np.full((*mask.shape,3),[25,28,32],dtype=np.uint8)
    out[mask]=[226,226,226]
    out[inside & ~mask]=[230,44,150]
    return out


def depth_layer(z,pitch):
    """Return grayscale for the measured far layer, with a visible nearer-layer marker."""
    present=np.isfinite(z)
    v=np.sort(z[present])
    far=present.copy()
    split=None
    if len(v)>=40:
        n=max(2,round(len(v)*.03))
        gaps=np.diff(v)
        k=int(n-1+np.argmax(gaps[n-1:len(v)-n]))
        if gaps[k]>max(4*max(pitch),.12*(v[-n]-v[n])):
            split=float((v[k]+v[k+1])/2)
            far=present&(z<=split)
    lo,hi=(np.quantile(z[far],[.05,.95]) if far.any() else (0,1))
    val=np.uint8((.12+.80*np.clip((np.nan_to_num(z,nan=float(lo))-lo)/max(float(hi-lo),1e-9),0,1))*255)
    img=np.repeat(val[:,:,None],3,axis=2)
    img[present&~far]=[232,155,51]
    img[~present]=[25,28,32]
    return Image.fromarray(img),{"split_toward_camera":split,"far_range":[float(lo),float(hi)],
                                 "nearer_pixel_count":int((present&~far).sum()),
                                 "note":"Only measured first hits. No rays pass through the foreground."}


def draw(mode,z,base,normal,tex,azimuth=40.,elevation=22.,local=None):
    mask=np.isfinite(z)
    if mode=="validity":
        return Image.fromarray(validity_colors(mask))
    if mode=="texture":
        if tex is None: raise ValueError("UNSUPPORTED_MODE")
        img=tex.copy()
    elif mode=="normal_rgb":
        img=np.uint8(np.clip(normal*.5+.5,0,1)*255)
    elif mode in {"rubbing","height","relief_local"}:
        d=(base-z if mode=="rubbing" else local if local is not None else local_relief(z,base)) if mode!="height" else z
        vals=d[mask]
        lo,hi=(np.quantile(vals,[.05,.95]) if len(vals) else (0,1))
        s=np.clip((np.nan_to_num(d,nan=float(lo))-lo)/max(float(hi-lo),1e-9),0,1)
        vals=np.uint8((.93-.80*s if mode in {"rubbing","relief_local"} else .12+.80*s)*255)
        img=np.repeat(vals[:,:,None],3,axis=2)
    elif mode in {"neutral","raking_light"}:
        a,e=np.deg2rad((azimuth,elevation) if mode=="raking_light" else (35.,65.))
        l=[math.cos(a)*math.cos(e),math.sin(a)*math.cos(e),math.sin(e)]
        s=np.uint8((.24+.72*np.maximum(0,normal@l))*255)
        img=np.repeat(s[:,:,None],3,axis=2)
    else:
        raise ValueError("UNSUPPORTED_MODE")
    img[~mask]=[25,28,32]
    return Image.fromarray(img)
