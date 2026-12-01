"""Generate anonymous carved triangle meshes, with private, spatial ground truth."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter

CHARS="天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結為霜金生麗水玉出崑岡劍號巨闕珠稱夜光果珍李柰菜重芥薑海鹹河淡鱗潛羽翔龍師火帝鳥官人皇始制文字乃服衣裳推位讓國有虞陶唐吊民伐罪周發殷湯坐朝問道垂拱平章愛育黎首臣伏戎羌遐邇壹體率賓歸王"


def make(out,gt_dir,font,seed=42,rows=8,cols=8,grid=512,depth=.65,challenge=False,erased=0,cover_fragment=False,erase_behind_cover=False):
    import trimesh
    if not (1<=rows<=16 and 1<=cols<=16 and 64<=grid<=1536 and .05<=depth<=5):
        raise ValueError("invalid synthetic dimensions/depth")
    if erase_behind_cover and not cover_fragment: raise ValueError("Erasing behind a cover requires the cover fixture")
    if type(erased) is not int or not 0<=erased<=min(rows*cols//4,6): raise ValueError("Invalid erased slot count")
    out,gt_dir=Path(out),Path(gt_dir)
    if gt_dir.resolve()==out.resolve() or gt_dir.resolve().is_relative_to(out.resolve()):
        raise ValueError("GT directory must be separate from input directory")
    out.mkdir(parents=True,exist_ok=True); gt_dir.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    W=max(48,round(grid*.75)); H=grid
    R=np.indices((H,W))
    h,w=400.,300.
    xs=np.linspace(-w/2,w/2,W); ys=np.linspace(h/2,-h/2,H)
    font=ImageFont.truetype(str(font),size=max(9,int(.77*min(W/(cols+1),H/(rows+1)))))
    ink=Image.new("L",(W,H)); d=ImageDraw.Draw(ink)
    left,top=.06,.06; step_x,step_y=.88/cols,.88/rows
    glyphs=[]
    for j in range(cols-1,-1,-1):
        for i in range(rows):
            t=str(rng.choice(list(CHARS)))
            xa,ya=left+j*step_x,top+i*step_y
            x1,y1=xa+step_x,ya+step_y
            qx,qy=round((xa+x1)*W/2),round((ya+y1)*H/2)
            bx,by,ex,ey=d.textbbox((0,0),t,font=font)
            d.text((qx-(bx+ex)/2,qy-(by+ey)/2),t,font=font,fill=255)
            glyphs.append({"text":t,"order":len(glyphs),"panel":"front","world_rect":[
                -w/2+xa*w,h/2-y1*h,-w/2+x1*w,h/2-ya*h]})
    mask=np.asarray(ink)>120
    ds=distance_transform_edt(mask)
    groove=depth*np.minimum(ds/2.5,1.)
    xx,yy=np.meshgrid(xs,ys)
    base=.09*(1-(xx/(w/2))**2)*(1-(yy/(h/2))**2)
    if challenge:
        base+=.64*np.sin(xx/31+yy/155)+.34*np.sin(yy/42-xx/100)
    base+=gaussian_filter(rng.normal(0,.065,(H,W)),1.1)
    base[[0,-1],:]=0; base[:,[0,-1]]=0
    clean=base-groove
    damage=np.zeros_like(R[0],np.uint8); z=clean.copy()
    def oval(rx,ry):
        cy,cx=rng.uniform(.16,.84,2)*[H,W]
        return ((R[0]-cy)/(ry*H))**2+((R[1]-cx)/(rx*W))**2<=1
    for label,rx,ry in ((1,.065,.045),(2,.045,.045),(3,.055,.03),(4,.025,.025)):
        m=oval(rx,ry); damage[m]=label
        if label==1: z[m]=base[m]-(.05 if challenge else .17)*groove[m]
        elif label==2: z[m]=base[m]-(.27 if challenge else .12)
        elif label==3: z[m]=np.minimum(base[m]+.06,z[m]+depth*.72)
    crack=(np.abs(R[1]-W*.48-.13*(R[0]-H*.5)-2*np.sin(R[0]*.06))<1.1)&(R[0]>H*.21)&(R[0]<H*.61)
    damage[crack]=5; z[crack]-=depth*1.2
    def erase_slots(slots):
        for idx in slots:
            rec=glyphs[int(idx)]
            if rec.get("observability")=="fully_erased": continue
            x0,y0,x1,y1=rec["world_rect"]
            slot=(xx>=x0)&(xx<=x1)&(yy>=y0)&(yy<=y1)
            # Remove original incision; preserve independent geometry interventions.
            add=slot & ~np.isin(damage,[2,3,4])
            z[add]+=groove[add] * np.where(damage[add]==1,.05 if challenge else .17,1.)
            z[slot & (damage==3)]=base[slot & (damage==3)]+.06
            rec["observability"]="fully_erased"
    if erased:
        erase_slots(np.random.default_rng(seed+81371).choice(len(glyphs),erased,replace=False))
    v=np.arange(W*H,dtype=np.int32).reshape(H,W)
    a,b,c,e=v[:-1,:-1],v[:-1,1:],v[1:,:-1],v[1:,1:]
    faces=np.stack((np.stack((a,c,b),-1),np.stack((b,c,e),-1)),axis=-2).reshape(-1,3)
    holes=(damage==4).ravel()[faces].any(1)
    back=trimesh.creation.box(extents=(w,h,8.))
    back.apply_translation((0,0,-4.02))
    # Remove the box's top, otherwise a scan hole would hit a phantom backing 0.02 mm behind.
    back.update_faces(np.abs(back.face_normals[:,2])<.5)
    def surface(zz,ff):
        mesh=trimesh.Trimesh(vertices=np.c_[xx.ravel(),yy.ravel(),zz.ravel()],faces=ff,process=False)
        rear=trimesh.Trimesh(vertices=np.c_[xx.ravel(),yy.ravel(),np.full(W*H,-8.02)],
                             faces=ff[:,::-1],process=False)
        return trimesh.util.concatenate([mesh,rear,back])
    mesh=surface(z,faces[~holes]); clean_mesh=surface(clean,faces)
    if cover_fragment:
        if rows!=4 or cols!=4: raise ValueError("Occlusion probe requires the fixed 4×4 layout")
        rng_cover=np.random.default_rng(seed+112)
        vertical=bool(rng_cover.integers(0,2))
        if vertical:
            j=int(rng_cover.integers(1,3)); first=int(rng_cover.integers(0,2))
            indices=[(cols-1-j)*rows+i for i in (first,first+1)]
        else:
            i=int(rng_cover.integers(1,3)); first=int(rng_cover.integers(0,2))
            indices=[(cols-1-j)*rows+i for j in (first,first+1)]
        boxes=np.array([glyphs[i]["world_rect"] for i in indices])
        c0=boxes[:,:2].min(0); c1=boxes[:,2:].max(0); ctr=(c0+c1)/2
        extent=(c1-c0)*([.73,.93] if vertical else [.93,.74])
        z_height=float(rng_cover.uniform(63.,78.))
        occluder=trimesh.creation.box(extents=(*extent,3.))
        occluder.apply_translation((*ctr,z_height))
        if erase_behind_cover:
            erase_slots(indices)
            mesh=surface(z,faces[~holes])
        mesh=trimesh.util.concatenate([mesh,occluder])
        # Stable PLY exporter retains front faces first; private oracle labels are
        # area references only, never read by the Agent.
        front=faces[~holes]
        fxy=np.c_[xx.ravel(),yy.ravel()][front].mean(axis=1)
        carved=np.mean(groove.ravel()[front],axis=1)>.20*depth
        for j in indices:
            g=glyphs[j]; x0,y0,x1,y1=g["world_rect"]
            filt=carved&(fxy[:,0]>=x0)&(fxy[:,0]<=x1)&(fxy[:,1]>=y0)&(fxy[:,1]<=y1)
            g["surface_face_ids"]=np.flatnonzero(filt).tolist()
    # PLY metadata does not contain a transcript, labels, or original dataset paths.
    (out/"input.ply").write_bytes(mesh.export(file_type="ply"))
    (gt_dir/"intact.ply").write_bytes(clean_mesh.export(file_type="ply"))
    np.savez_compressed(gt_dir/"damage_mask.npz",damage=damage,instance_id=damage,clean_z=clean,observed_z=z)
    (gt_dir/"gt.json").write_text(json.dumps({"unit":"mm","seed":seed,"rows":rows,"cols":cols,
        "glyphs":glyphs,"challenge_curved":challenge,"occlusion_probe":cover_fragment,"erase_behind_cover":erase_behind_cover,
        "damage_grid":{"panel":"front","world_rect":[-w/2,-h/2,w/2,h/2],"shape":[H,W],
                       "row0":"top","pixel_centers":"inclusive_endpoint_vertices",
                       "instances":[{"id":i,"label":i} for i in range(1,6) if (damage==i).any()],
                       "sha256":hashlib.sha256((gt_dir/"damage_mask.npz").read_bytes()).hexdigest()},
        "mesh_sha256":hashlib.sha256((out/"input.ply").read_bytes()).hexdigest(),
        "damage_labels":{"0":"intact","1":"abrasion","2":"spall","3":"fill","4":"missing","5":"crack"}},
        ensure_ascii=False,indent=2),encoding="utf-8")
    return out/"input.ply"
