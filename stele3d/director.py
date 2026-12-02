"""Bounded acquisition scheduler; the reader never owns geometry or task progress."""
from dataclasses import asdict
import numpy as np
from PIL import Image, ImageOps
from .geometry import Camera, draw, local_relief, sha_file, pixel_slice
from .engine import inside, intersect
from .active_view import nominate
from scipy.ndimage import binary_fill_holes, label
from scipy.spatial import ConvexHull, QhullError


def init(state):
    return state.setdefault("director", {"primed":{}, "slot_jobs":{}, "damage_done":[], "damage_unresolved":{}, "grid":{}, "fractures":{}, "attempts":{}, "skipped":[]})


def next_job(survey):
    s=survey.state
    d=init(s)
    pending=survey.pending()
    # Interpret each classified text tile before leaving it. Store jobs and attempts in SQLite.
    for r in s["regions"].values():
        rid=r["id"]
        if not r["required"] or rid not in d["primed"] or r["status"] not in {"text","non_text"} or (r["status"]=="non_text" and r["panel"]!="front"): continue
        if r["status"]=="text" and rid not in d["grid"]: return ("prepare_grid",rid)
        for pos in d["grid"].get(rid,[]):
            if pos["status"]=="ready": return ("gap",pos["id"])
        null=[g for g in s["glyphs"].values() if g["region_id"]==rid and g["observed_text"] is None and not g.get("layout_span")]
        for g in null:
            gid=g["id"]
            job=d["slot_jobs"].get(gid)
            if job and job["status"]=="ready": return ("slot",gid)
        if any(g["id"] not in d["slot_jobs"] for g in null) and len(d["slot_jobs"])<survey.settings["slot_limit"]:
            return ("prepare_slots",rid)
        if rid not in d["damage_done"]: return ("damage",rid)
        if r["status"]=="text" and rid not in d["fractures"]: return ("prepare_fractures",rid)
        if any(x["status"]=="ready" for x in d["fractures"].get(rid,[])): return ("fracture",rid)
    if pending:
        rid=pending[0]["id"]
        return ("survey" if rid in d["primed"] else "prime",rid)
    return ("finish","session")


def fixed(survey, job):
    kind,key=job
    d=init(survey.state)
    if kind in {"prime","prepare_grid","prepare_slots","prepare_fractures","finish"} or d["attempts"].get(kind+":"+key,0)>=2:
        return {"tool":"director_host","args":{"kind":kind,"key":key}}


def model_frame(survey, job):
    kind,key=job
    s=survey.state; d=init(s)
    last=s["last"]["result"] if s["last"] and s["last"]["result"].get("error") else None
    if kind=="slot":
        views=d["slot_jobs"][key]["views"]
        texture_only_role=any(s["views"][v].get("provenance")=="native_texture_slot" for v in views)
        instruction=("这两张图来自同一个已定位但未读出的字位，一张是原始贴图，一张是几何凹凸。"
                     "只读这个字，不根据别字补全；纹理不是新增深度证据。不确定写 null。"
                     if texture_only_role else
                     "每张图是同一个字位的单独测量视图。灰色空白无观测。用 read_slot，选择支持这个字的 view_id，仅认一个字，读不出写 null。不要根据上下文补字。")
        if any(s["views"][v].get("texture_display_variant")=="contrast" for v in views):
            instruction+=" 贴图只做过亮暗范围归一化，浅色也可能是反光，不要自动当成刻痕。"
        return {"phase":"slot","allowed_tools":["read_slot"],"glyph_id":key,"view_ids":views,
                "instruction":instruction,
                "example":{"tool":"read_slot","args":{"glyph_id":key,"view_id":views[0],"observed_text":None,"reason":"笔画不足"}},
                "last_error":last}, [(i,m) for i in views for m in ("texture","relief_local") if m in s["views"][i]["images"]]
    if kind=="gap":
        gap=next(x for v in d["grid"].values() for x in v if x["id"]==key)
        return {"phase":"gap","allowed_tools":["assess_gap"],"candidate_id":key,"view_id":gap["view_id"],
                "instruction":"这是由相邻字的行列推得的候选空位，不是假定存在的字。可见刻字时 confirmed 并读一字；仍可能是挡住的或风化的，写 unresolved + null；可见清楚空白且不认为是字位时 reject + null。",
                "example":{"tool":"assess_gap","args":{"candidate_id":key,"view_id":gap["view_id"],"decision":"unresolved","observed_text":None,"reason":"遮挡或不确定"}},
                "last_error":last},[(gap["view_id"],"relief_local"),(gap["view_id"],"rubbing"),(gap["view_id"],"validity")]
    if kind=="fracture":
        v=d["primed"][key]
        ready=[x for x in d["fractures"][key] if x["status"]=="ready"]
        offers=[{"groove_id":x["id"],"polygon_1000":s["grooves"][x["id"]]["suggested_polygon_1000"],
                 "note":"Measured depression; classification is not automatic."} for x in ready]
        return {"phase":"fracture","allowed_tools":["register_damage","skip_damage"],"view_id":v,
                "instruction":"绿色是宿主测得窄槽，不必然是裂纹。查看图确认其不属于刻字笔画或凸片边缘；仅接受真实裂纹时 register_damage，原样复制对应 groove_id 与 polygon_1000。否则 skip_damage。",
                "proposals":offers,"example":{"tool":"register_damage","args":{"view_id":v,"items":[
                   {"groove_id":offers[0]["groove_id"],"polygon_1000":offers[0]["polygon_1000"],"damage_status":"suspected_crack"}]}},
                "last_error":last},[(v,"relief_local"),(v,"validity")]
    v=d["primed"][key]
    if kind=="damage":
        return {"phase":"damage","validity_hole_candidates":hole_candidates(survey.engine,s["views"][v]),"allowed_tools":["register_damage","trace_groove","skip_damage"],"view_id":v,
                "instruction":"只用当前正面几何证据，登记独立损伤；暗色笔画或凸片轮廓不是损坏。粉色表示未命中；validity_hole_candidates 是几何候选，不自动等同损坏，确认后可用其 polygon_1000。细裂纹不要画大框；先给 trace_groove 中心线，宿主保留计算的候选供下轮确认。无法确认请 skip_damage。",
                "groove_proposal":({k:s["last"]["result"][k] for k in ("groove_id","suggested_polygon_1000") if k in s["last"]["result"]} if s["last"] else None),
                "last_error":last}, [(v,m) for m in ("relief_local","validity","rubbing") if m in s["views"][v]["images"]]
    panel=s["regions"][key]["panel"]
    modes=[m for m in ("relief_local","texture","rubbing","validity","neutral") if m in s["views"][v]["images"]]
    opposite=s["regions"][key].get("opposite_support")
    hints=(" 当前纹理只辅助识字，不是刻槽或损伤深度。" if "texture" in modes else "")
    if opposite is not None:
        hints+=" 此视图与对面部分使用同一原始三角面，镜像不是第二份碑文。蓝灰色遮罩是排除叠影，不是缺损。只登记由独立表面支持的字位；无法分辨标 unresolved。"
    return {"phase":"survey","opposite_surface_support":opposite,"allowed_tools":["register_findings"],"region_id":key,"view_id":v,"panel":panel,
            "padded_camera_window":s["views"][v].get("provenance")=="padded_camera_window",
            "instruction":"黑色未命中背景不是碑面。证据已拍好，不要调用 inspect。只登记当前区域。逐字标 0..1000 框，不可读的有定位字位用 null；逐字只给 bbox_1000、observed_text，必要时加 uncertainty_reason。不要给 confidence_class 或 order_hint；宿主处理。判定整面阅读方向。无字才标 non_text，不确定则 unresolved。"+hints,
            "example":{"tool":"register_findings","args":{"region_id":key,"view_id":v,"status":"text","direction":"vertical_right_to_left",
                "glyphs":[{"bbox_1000":[10,20,90,110],"observed_text":None,"uncertainty_reason":"示例，坐标需重测"}]}},
            "last_error":last}, [(v,m) for m in modes]


def normalize_survey_action(action):
    """Discard unsupported advisory scores without ever changing claimed text or coordinates."""
    if not isinstance(action,dict) or action.get("tool")!="register_findings": return action
    args=action.get("args")
    if not isinstance(args,dict): return action
    args=dict(args)
    if args.get("direction") is None: args.pop("direction",None)
    if "glyphs" not in args: return {**action,"args":args}
    if not isinstance(args["glyphs"],list): return action
    glyphs=[]
    for g in args["glyphs"]:
        if not isinstance(g,dict): return action
        g=dict(g)
        # JSON null is equivalent to omitting this optional advisory field, not an OCR decision.
        if g.get("uncertainty_reason") is None:
            g.pop("uncertainty_reason",None)
        conf=g.pop("confidence_class",None); g.pop("order_hint",None)
        if conf in ("inferred_from_source","inferred_from_context") or g.get("candidates"):
            raise ValueError("SURVEY_OBSERVED_ONLY: contextual candidates are not observed characters")
        if g.get("observed_text") is None:
            g["confidence_class"]="unknown"
        elif conf=="observed_clear" and not g.get("uncertainty_reason"):
            g["confidence_class"]="observed_clear"
        else:
            g["confidence_class"]="observed_partial"
        glyphs.append(g)
    return {**action,"args":{**args,"glyphs":glyphs}}


def hole_candidates(engine, ref):
    """Conservative convex outline of sufficiently pure enclosed missing-ray components."""
    if not ref["aligned"] or "validity" not in ref["images"]: return []
    _,face,_,_=engine.raw(ref)
    hit=face>=0
    connected,n=label(binary_fill_holes(hit)&~hit)
    counts=np.bincount(connected.ravel())
    out=[]
    for ident in sorted(range(1,n+1),key=lambda i:-counts[i])[:6]:
        if counts[ident]<16: continue
        y,x=np.nonzero(connected==ident)
        xy=np.c_[(x+.5)/hit.shape[1],(y+.5)/hit.shape[0]]
        try:
            poly=np.unique(np.rint(1000*xy[ConvexHull(xy).vertices]).astype(int),axis=0)
            if len(poly)>24:
                ext=ConvexHull(poly).vertices
                poly=poly[ext[np.linspace(0,len(ext),24,endpoint=False,dtype=int)]]
            poly=poly[ConvexHull(poly).vertices].tolist()
            g,_,_=engine.damage_geometry(ref,poly)
        except (QhullError,ValueError):
            continue
        if g["enclosed_miss_count"]/g["pixel_count"]>=.55:
            out.append({"polygon_1000":poly,"enclosed_no_hit_pixels":g["enclosed_miss_count"],
                        "note":"ray hole on this view, not a causal diagnosis"})
    return out


def foreground_base(engine, ref, glyphs):
    """Identify separated foreground on flat or detrended locally stable curved surfaces."""
    cam=Camera(**ref["camera"])
    z,_,_,base_z=engine.raw(ref)
    valid_mask=np.isfinite(z)
    valid=z[valid_mask]
    if len(valid)<100: return None
    base=float(np.percentile(valid,45))
    pitch=max(cam.pitch)
    flat_ok=(np.ptp(np.percentile(valid,[12,55]))<=4*pitch and np.mean(np.abs(valid-base)<=4*pitch)>=.45)
    detrended=None
    if not flat_ok:
        # Curved/tilted fallback: verify stability against the fitted upper-biased base surface.
        if base_z is None or not np.isfinite(base_z[valid_mask]).all():
            return None
        detrended=z-base_z
        dvalid=detrended[valid_mask]
        dmed=float(np.percentile(dvalid,45))
        if np.ptp(np.percentile(dvalid,[12,55]))>4.5*pitch or np.mean(np.abs(dvalid-dmed)<=4.5*pitch)<.45:
            return None
    selected=[]
    for g in glyphs:
        sl,_=pixel_slice(cam,g.get("layout_bbox_1000",g["bbox_1000"]))
        if flat_ok:
            a=z[sl]; ok=np.isfinite(a)
            if ok.sum()>=25 and np.mean(ok & (a>base+8*pitch))>=.30:
                selected.append(g)
        else:
            a=detrended[sl]; b_local=base_z[sl]; ok=np.isfinite(a)&np.isfinite(b_local)
            if ok.sum()>=25 and np.mean(ok & (a>8*pitch))>=.30:
                g_copy=dict(g)
                g_copy["_local_base"]=float(np.median(b_local[ok]))
                selected.append(g_copy)
    return (base,pitch,selected) if selected else None


def slot_views(engine, ref, glyphs, step):
    """Render wider than ROI, then mask/crop actual first hits with original face and barycentrics."""
    fitted=foreground_base(engine,ref,glyphs)
    if fitted is None: return {},0
    base,pitch,glyphs=fitted
    mesh=engine.mesh; panel=ref["panel"]; frame=mesh.frames[panel]
    rects={}
    for g in glyphs:
        rects[g["id"]]=intersect(engine.locate(ref,g.get("layout_bbox_1000",g["bbox_1000"]),padding=.22)[0],g["territory"])
    ar=np.asarray(list(rects.values()))
    roi=np.r_[ar[:,:2].min(0),ar[:,2:].max(0)]
    margin=(roi[2:]-roi[:2])*np.array([1.15,.32])
    window=np.r_[roi[:2]-margin,roi[2:]+margin]
    nominated=nominate(engine,panel,roi,[ref],2,adaptive=True)
    rank=nominated["candidates"][0]
    preferred=-40 if rank["yaw_deg"]<0 else 40
    poses=[(preferred,0),(-preferred,0)] if abs(rank["yaw_deg"])>=abs(rank["pitch_deg"]) else [(0,40),(0,-40)]
    out={g["id"]:[] for g in glyphs}
    processed=nominated["preview_pixels_processed"]
    for index,(yaw,tilt) in enumerate(poses):
        cam=mesh.camera(panel,window,1024,yaw,tilt,center_depth=base)
        z,f,b,fit=engine.samples(cam)
        processed+=cam.width*cam.height
        norm,_=mesh.color_and_normals(f,b,cam,False)
        rgb=np.asarray(draw("relief_local",z,fit,norm,None,40,22,local=local_relief(z,fit)).convert("RGB"))
        yy,xx=np.nonzero(f>=0)
        xyz=cam.unproject((xx+.5)/cam.width,(yy+.5)/cam.height,z[yy,xx])
        uv=xyz@frame[:2].T
        depth_along_n=xyz@frame[2]
        for g in glyphs:
            gid=g["id"]
            g_base=g.get("_local_base",base)
            shallow=np.abs(depth_along_n-g_base)<4*pitch
            a,h,c,d=rects[gid]
            pick=shallow&(uv[:,0]>=a)&(uv[:,0]<=c)&(uv[:,1]>=h)&(uv[:,1]<=d)
            ys,xs=yy[pick],xx[pick]
            if len(ys)<100 or np.ptp(ys)<12 or np.ptp(xs)<12: continue
            ident=f"slot{step:04}_{gid}_{index+1}"
            x0,x1=int(xs.min()),int(xs.max())+1
            y0,y1=int(ys.min()),int(ys.max())+1
            u0,v0,u1,v1=cam.window
            cc=Camera(panel,cam.origin,cam.right,cam.up,cam.normal,
                      [u0+x0*cam.pitch[0],v1-y1*cam.pitch[1],u0+x1*cam.pitch[0],v1-y0*cam.pitch[1]],x1-x0,y1-y0)
            shape=(cc.height,cc.width); select=(ys-y0,xs-x0)
            color=np.full((*shape,3),134,np.uint8); color[select]=rgb[ys,xs]
            depth=np.full(shape,np.nan); depth[select]=z[ys,xs]
            face=np.full(shape,-1,np.int32); face[select]=f[ys,xs]
            bary=np.zeros((*shape,2),np.float32); bary[select]=b[ys,xs]
            expected=g["canonical_rect"]
            minxy=uv[pick].min(0);maxxy=uv[pick].max(0)
            overlap=max(0,min(expected[2],maxxy[0])-max(expected[0],minxy[0]))*max(0,min(expected[3],maxxy[1])-max(expected[1],minxy[1]))
            if overlap < .35*(expected[2]-expected[0])*(expected[3]-expected[1]): continue
            raw=f"evidence/{ident}.npz"; image=f"evidence/{ident}_relief_local.png"
            Image.fromarray(color).save(engine.out/image)
            np.savez_compressed(engine.out/raw,z=depth,face_id=face,barycentric_12=bary,base_z=np.full(shape,np.nan))
            out[gid].append({"id":ident,"panel":panel,"mesh_sha256":mesh.hash,"camera":asdict(cc),"canonical_rect":rects[gid],
                "aligned":False,"unit":mesh.unit,"pixel_pitch":cc.pitch,"hit_fraction":len(xs)/face.size,
                "images":{"relief_local":image},"quality_flags":[],"raw":raw,"raw_sha256":sha_file(engine.out/raw),
                "image_sha256":{"relief_local":sha_file(engine.out/image)},"parent_view_id":ref["id"],"provenance":"masked_measured_slot",
                "slot_id":gid,"selection":{"base_depth":g_base,"half_depth_band":4*pitch,"pose":[yaw,tilt],"wide_window":window.tolist(),
                "curved_detrended": "_local_base" in g},
                "display_legend":{"relief_local":"grey mask excludes other depths/slots; preserved pixels are measured first hits"},
                "light":{"azimuth_deg":40,"elevation_deg":22}})
    return out,processed


def geometric_order(glyphs, direction):
    """Robust per-panel row/column bins, not bbox-dependent per-item rounding."""
    if direction not in {"vertical_right_to_left","vertical_left_to_right","horizontal_right_to_left","horizontal_left_to_right"}:
        return None
    if not glyphs: return []
    vert=direction.startswith("vertical")
    axis=0 if vert else 1; other=1-axis
    rect=lambda g:g.get("layout_rect",g["canonical_rect"])
    centers=lambda g,j:(rect(g)[j]+rect(g)[j+2])/2
    width=np.median([rect(g)[axis+2]-rect(g)[axis] for g in glyphs])
    groups=[]
    for g in sorted(glyphs,key=lambda x:(centers(x,axis),x["id"])):
        if not groups or centers(g,axis)-np.median([centers(x,axis) for x in groups[-1]])>max(1e-7,.6*width):
            groups.append([])
        groups[-1].append(g)
    if not vert or direction=="vertical_right_to_left": groups.reverse()
    sign=-1 if vert or direction=="horizontal_right_to_left" else 1
    return [g for group in groups for g in sorted(group,key=lambda x:(sign*centers(x,other),x["id"]))]


def texture_slot(engine,ref,g,step,variant):
    """Same-surface native reprojection of a *located* unknown; not an independent witness."""
    if not ref["aligned"] or g.get("layout_candidate_id") or g.get("layout_span"):
        return None
    cam=Camera(**ref["camera"])
    box=g.get("layout_bbox_1000",g["bbox_1000"])
    # Do not bypass the obscured-base protocol just to read foreground texture.
    if foreground_base(engine,ref,[g]) is not None:
        return None
    _,f,*_=engine.raw(ref)
    sl,_=pixel_slice(cam,box)
    cut=f[sl]
    if not cut.size or min(cut.shape)<8 or np.mean(cut>=0)<.75:
        return None
    rect=engine.locate(ref,box)[0]
    spans=np.subtract(rect[2:],rect[:2])
    if not inside(rect,g["territory"]) or min(spans)<max(spans)/6:
        return None
    ident=f"texture{step:04}_{g['id']}"
    ev=engine.render(ident,ref["panel"],rect,256,("texture","relief_local"),parent=ref["id"])
    ev.update(provenance="native_texture_slot",slot_id=g["id"],
              geometric_independence="same_source_native_resampling",texture_display_variant=variant)
    if variant=="contrast":
        original=ev["images"]["texture"]
        with Image.open(engine.out/original) as im:
            adjusted=ImageOps.autocontrast(im.convert("RGB"),cutoff=2,preserve_tone=True)
        dest=f"evidence/{ident}_contrast.png"
        adjusted.save(engine.out/dest)
        ev["original_color_display"]={"path":original,"sha256":ev["image_sha256"]["texture"]}
        ev["images"]["texture"]=dest
        ev["image_sha256"]["texture"]=sha_file(engine.out/dest)
        ev["display_legend"]["texture"]="same native texture; percentile luminance contrast only, not geometric evidence"
    return ev
