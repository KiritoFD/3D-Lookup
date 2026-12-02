"""Read-only downstream contract. A packet is evidence, never a mesh-write authorization."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_fill_holes, label
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from .geometry import Camera, normalized, sha_file
from .engine import Engine
from .director import geometric_order
from .verify_gap import verify_gap
from .metrics import audit_run, _path, GEOMETRY
from .report import dump

SCHEMA="stele3d-repair-handoff-v1"
VALID_STATUS={"surveyed","surveyed_with_unresolved","partial_budget_exhausted","paused_transport"}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _index_digest(array,dtype):
    h=sha256()
    for i in range(0,len(array),200_000):
        h.update(np.ascontiguousarray(array[i:i+200_000],dtype=dtype).tobytes())
    return h.hexdigest()


def _load_observation(run,v):
    raw=_path(run,v["raw"])
    if sha_file(raw)!=v["raw_sha256"]: raise ValueError("Raw observation hash mismatch")
    with np.load(raw,allow_pickle=False) as f:
        z,face,bary=[f[k] for k in ("z","face_id","barycentric_12")]
    c=Camera(**v["camera"])
    if z.shape!=(c.height,c.width) or face.shape!=z.shape or bary.shape!=(*z.shape,2):
        raise ValueError("Observation dimensions do not match camera")
    if not np.array_equal(np.isfinite(z),face>=0): raise ValueError("Inconsistent measured support")
    return z,face,bary


def _claims(trace):
    glyphs={}; damage={}; delivered={}; reads={}
    def record(k,observed,candidates,view):
        glyphs[k]=(observed,candidates)
        reads.setdefault(k,[]).append({"step":e["step"],"actor":e.get("actor"),"tool":tool,
                                      "primary_view_id":view,"observed":observed,
                                      "images":tuple((o["view_id"],o["mode"]) for o in e["observations"] if o.get("view_id"))})
    for e in trace:
        for o in e["observations"]:
            if o["view_id"]: delivered.setdefault(o["view_id"],set()).add(o["mode"])
        r=e["result"]; a=e.get("validated_action") or e.get("action") or {}
        if r.get("error"): continue
        args=a.get("args",{}); tool=a.get("tool")
        if tool=="register_damage":
            for k,i in zip(r.get("damage_ids",[]),args["items"],strict=True):
                damage[k]=(i["damage_status"],i["polygon_1000"],args["view_id"])
        if tool=="register_findings":
            for k,i in zip(r.get("glyphs",[]),args.get("glyphs",[]),strict=True):
                record(k,i.get("observed_text"),i.get("candidates",[]),i.get("glyph_view_id") or args["view_id"])
        if tool in {"read_slot","assess_gap"}:
            for k in r.get("glyphs",[]): record(k,args["observed_text"],[],args["view_id"])
    return glyphs,damage,delivered,reads


def _poly_pixels(c, frame, poly):
    uv=np.asarray(poly,float)
    xyz=uv@frame[:2]
    p=c.project(xyz)
    img=Image.new("L",(c.width,c.height))
    ImageDraw.Draw(img).polygon([(u*c.width-.5,v*c.height-.5) for u,v in p[:,:2]],fill=1)
    return np.asarray(img,dtype=bool)


def _crop(c,poly):
    y,x=np.nonzero(poly)
    if not len(x): raise ValueError("Damage polygon has no pixels")
    pad=max(8,round(.45*max(np.ptp(x)+1,np.ptp(y)+1)))
    x0,x1=max(0,int(x.min())-pad),min(c.width,int(x.max())+1+pad)
    y0,y1=max(0,int(y.min())-pad),min(c.height,int(y.max())+1+pad)
    a,b,d,e=c.window; px,py=c.pitch
    cc=Camera(c.panel,c.origin,c.right,c.up,c.normal,[a+x0*px,e-y1*py,a+x1*px,e-y0*py],x1-x0,y1-y0)
    return cc,np.s_[y0:y1,x0:x1],(x0,y0,x1,y1)


def _ring(mask, measured):
    return binary_dilation(mask,iterations=2)&~mask&measured


def _alternate_witnesses(run, views, c, holes, fit, ref_id, delivered):
    """Any reliable competing observation near fitted sheet is a conservative veto."""
    if not holes.any(): return []
    y,x=np.nonzero(holes)
    u,v=(x+.5)/c.width,(y+.5)/c.height
    depth=np.c_[np.ones(len(u)),u,v]@fit
    points=c.unproject(u,v,depth)
    n=np.asarray(c.normal)
    tolerance=2.5*max(c.pitch)
    witnesses=[]
    for ve in views.values():
        if ve["id"]==ref_id or ve["panel"]!=c.panel or not GEOMETRY.intersection(delivered.get(ve["id"],())): continue
        ac=Camera(**ve["camera"])
        if np.asarray(ac.normal)@n<.7 or max(ac.pitch)>2*max(c.pitch): continue
        zv,_,_=_load_observation(run,ve)
        p=ac.project(points); ok=(p[:,0]>=0)&(p[:,0]<1)&(p[:,1]>=0)&(p[:,1]<1)
        ix=np.flatnonzero(ok)
        if not len(ix): continue
        xx=(p[ix,0]*ac.width).astype(int); yy=(p[ix,1]*ac.height).astype(int)
        position=ac.unproject((xx+.5)/ac.width,(yy+.5)/ac.height,zv[yy,xx])
        delta=(position-points[ix])@n
        hits=int(np.count_nonzero(np.isfinite(delta)&(np.abs(delta)<=tolerance)))
        if hits: witnesses.append({"view_id":ve["id"],"near_sheet_hits":hits,"target_samples":len(points)})
    return witnesses


def _native_context(mesh,c,holes,fit):
    """Get original 3D context and exact single-loop seam; never fabricate topology."""
    # Project all vertices but retain only the query crop; do not load a second global face copy.
    near=np.zeros(len(mesh.vertices),bool)
    band=np.zeros(len(mesh.vertices),bool)
    pitch=max(c.pitch)
    for start in range(0,len(mesh.vertices),200_000):
        a=mesh.vertices[start:start+200_000]
        q=c.project(a)
        in_xy=(q[:,0]>=0)&(q[:,0]<1)&(q[:,1]>=0)&(q[:,1]<1)
        near[start:start+len(a)]=in_xy
        if fit is not None:
            nominal=fit[0]+fit[1]*q[:,0]+fit[2]*q[:,1]
            band[start:start+len(a)]=in_xy & (np.abs(q[:,2]-nominal)<=3*pitch)
    face_parts=[]
    for start in range(0,len(mesh.faces),200_000):
        f=mesh.faces[start:start+200_000]
        face_parts.append(start+np.flatnonzero(near[f].any(1)))
    ids=np.concatenate(face_parts)
    # Need no silent truncation of native context in a model adapter.
    if len(ids)>250_000:
        return {},[],["native_context_over_budget"]
    ff=mesh.faces[ids]
    verts=np.unique(ff.ravel())
    context={"context_face_ids":ids,"context_vertex_ids":verts,"context_vertices_canonical":mesh.vertices[verts],
             "context_faces":np.searchsorted(verts,ff)}
    if fit is None or not holes.any():
        return context,[],["no_bounded_no_hit_seed"]
    # All possible owners of each retained edge are included via both endpoints, even when
    # the third vertex is outside this crop / depth band.
    pieces=[]
    for start in range(0,len(mesh.faces),200_000):
        f=mesh.faces[start:start+200_000]
        f=f[band[f].sum(1)>=2]
        if len(f):
            edges=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
            pieces.append(np.sort(edges[band[edges].all(1)],axis=1))
    if not pieces: return context,[],["no_native_boundary_loop"]
    ed,mul=np.unique(np.concatenate(pieces),axis=0,return_counts=True)
    links={}
    for a,b in ed[mul==1]:
        if a==b: continue
        links.setdefault(int(a),set()).add(int(b))
        links.setdefault(int(b),set()).add(int(a))
    loops=[]
    remains=set(links)
    while remains:
        seed=min(remains)
        wait=[seed]; block=set()
        while wait:
            v=wait.pop()
            if v in block: continue
            block.add(v); wait.extend(links[v]-block)
        remains-=block
        if len(block)<3 or any(len(links[v])!=2 for v in block): continue
        route=[seed]; prev=seed; v=min(links[seed])
        while v!=seed and len(route)<=len(block):
            route.append(v); prev,v=v,next(iter(links[v]-{prev}))
        if len(route)!=len(block) or v!=seed: continue
        uv=c.project(mesh.vertices[route])[:,:2]
        raster=Image.new("L",(c.width,c.height))
        ImageDraw.Draw(raster).polygon([(x*c.width-.5,y*c.height-.5) for x,y in uv],fill=1)
        hit=np.asarray(raster,dtype=bool)
        score=(hit&holes).sum()/max(1,(hit|holes).sum())
        if score>=.52: loops.append((float(score),route))
    if len(loops)!=1: return context,[],["no_unambiguous_native_boundary_loop"]
    score,seam=loops[0]
    if not np.isin(seam,verts).all(): return context,[],["clipped_native_rim_context"]
    context["seam_vertex_ids"]=np.asarray(seam,np.int64)
    context["seam_vertices_canonical"]=mesh.vertices[seam]
    context["seam_projected_iou"]=np.asarray(score)
    return context,seam,[]


def _render_conflict(mesh, stage, c, witness, ident, parent):
    """Revisit the measured witness and record whether the display really sees that face."""
    xyz=np.asarray(witness["xyz_canonical"])
    frame=mesh.frames[c.panel]
    center=xyz@frame[:2].T
    u0,v0,u1,v1=witness["camera_uv_bounds"]
    r=np.maximum(4*np.asarray(c.pitch),
                 .75*np.array([(u1-u0)*c.width*c.pitch[0],(v1-v0)*c.height*c.pitch[1]]))
    rect=np.r_[center-r,center+r]
    fid=witness["face_id"]
    engine=Engine(mesh,stage)

    def acquire(label,yaw,tilt):
        obs=engine.render("verify_"+ident+label,c.panel,rect,192,("validity","relief_local"),
                          yaw=yaw,pitch=tilt,parent=parent,center_depth=float(xyz@frame[2]))
        with np.load(stage/obs["raw"],allow_pickle=False) as rays:
            pixels=int(np.count_nonzero(rays["face_id"]==fid))
        return {**obs,"delivery_status":"host_verification_only_not_sent_to_reader",
                "query_pose_deg":[yaw,tilt],"witness_face_pixels":pixels}

    views=[acquire("",0,0)]
    if views[0]["witness_face_pixels"]<2:
        tri=mesh.vertices[mesh.faces[fid]]
        fn=normalized(np.cross(tri[1]-tri[0],tri[2]-tri[0]))
        # One extra pose: try to enlarge the projected face, not a general scene panorama.
        poses=[(35,0),(-35,0),(0,35),(0,-35)]
        def projected_area(pose):
            cam=mesh.camera(c.panel,rect,192,*pose,center_depth=float(xyz@frame[2]))
            return abs(fn@np.asarray(cam.normal))
        views.append(acquire("_oblique",*max(poses,key=projected_area)))
    chosen=max(views,key=lambda v:v["witness_face_pixels"])
    return {**chosen,"witness_visibility":"sampled" if chosen["witness_face_pixels"] else "native_receipt_only",
            "attempts":[{"view_id":v["id"],"pose_deg":v["query_pose_deg"],"witness_face_pixels":v["witness_face_pixels"],
                         "pixels_rasterized":v["camera"]["width"]*v["camera"]["height"],"raw":v["raw"],
                         "raw_sha256":v["raw_sha256"]} for v in views]}


def _semantic(g,history,views,native_hits,synthetic_hits=0):
    observed=g["observed_text"]
    primary=g["evidence_ids"][0]
    if history[-1]["primary_view_id"]!=primary:
        raise ValueError("Glyph primary evidence differs from last accepted reader action")
    offered=history[-1]
    # Do not infer reading modality from a matching native depth grid, or from a later delivery.
    actual=[{"view_id":vid,"mode":mode,"image_sha256":views[vid]["image_sha256"][mode],
             "role":"primary_location_view" if vid==primary else "other_delivered_context"}
            for vid,mode in dict.fromkeys(offered["images"])]
    on_slot={row["mode"] for row in actual if row["view_id"]==primary}
    if offered["actor"]!="model" or not on_slot:
        modality="unknown_at_claim"
    elif any(row["mode"]=="texture" for row in actual):
        modality="texture_available_in_claim_turn"
    elif on_slot&GEOMETRY:
        modality="geometric_render_available_in_claim_turn"
    else:
        modality="unknown_at_claim"
    labels=list(dict.fromkeys(r["observed"] for r in history if r["observed"] is not None))
    status=("disputed_reader_hypotheses" if len(labels)>1 else "located_unread" if observed is None else
            "reread_same_source_not_independent" if len(history)>1 or offered["tool"]=="read_slot" else "single_reader_unverified")
    return {"glyph_id":g["id"],"panel":g["panel"],"canonical_rect":g["canonical_rect"],
            "observed":observed,"observability":"located_unread" if observed is None else ("reader_hypothesis_without_unmarked_hits" if native_hits and synthetic_hits==native_hits else "reader_hypothesis_with_measured_support"),
            "confidence_class":g["confidence_class"],"uncertainty_reason":g.get("uncertainty_reason"),"context_hypotheses":g["inferred_candidates"],"evidence_ids":g["evidence_ids"],
            "reading_provenance":{"claim_step":offered["step"],"tool":offered["tool"],
                                  "offered_modality":modality,"offered_images":actual,
                                  "verification_status":status,"earlier_distinct_readings":[x for x in labels if x!=observed],
                                  "does_not_infer_model_attention":True},
            "native_location_provenance":{"view_id":primary,"raw_sha256":views[primary]["raw_sha256"],
                                          "sample_mask_sha256":g["face_mask_sha256"],
                                          "measured_ray_hits":native_hits-synthetic_hits,
                                          "source_file_ray_hits":native_hits,
                                          "publisher_tagged_synthetic_ray_hits":synthetic_hits,
                                          "role":("raster_slot_on_publisher_tagged_synthetic_only" if native_hits and native_hits==synthetic_hits else
                                                  "geometry_locates_the_claim_not_the_character" if native_hits else
                                                  "raster_slot_without_native_hits"),
                                          "observed_stroke_geometry_verified":False},
            "policy":"do not engrave a reading or corpus hypothesis automatically"}




READING_DIRECTIONS=("vertical_right_to_left","vertical_left_to_right",
                    "horizontal_right_to_left","horizontal_left_to_right")


def _order_hypotheses(report):
    """Export unranked order alternatives, never manufacture a continuous transcription."""
    panels={}
    for panel in sorted({g["panel"] for g in report["glyphs"]}):
        glyphs=[g for g in report["glyphs"] if g["panel"]==panel and not g.get("layout_span")]
        if not glyphs: continue
        distinct={}
        for direction in READING_DIRECTIONS:
            signature=tuple(g["id"] for g in geometric_order(glyphs,direction))
            distinct.setdefault(signature,[]).append(direction)
        panels[panel]={"declared_by_reader":report["layout"].get(panel,"unknown"),
                       "status":"multiple_unverified_orders" if len(distinct)>1 else "one_order_from_tested_directions_not_verified",
                       "hypotheses":[{"glyph_ids":list(ids),"compatible_directions":directions}
                                     for ids,directions in distinct.items()]}
    return panels


def build(mesh, run, out):
    run,out=Path(run),Path(out)
    if out.exists(): raise ValueError("Use a new handoff output directory")
    if out.resolve()==run.resolve() or run.resolve().is_relative_to(out.resolve()):
        raise ValueError("Packet cannot overwrite a source run")
    input_hashes={f"{k}_sha256":sha_file(run/kpath) for k,kpath in (("survey","survey.json"),("trace","trace.jsonl"))}
    report=_json(run/"survey.json")
    source=mesh.manifest()
    for key in ("mesh_sha256","unit","faces","vertices","dependency_hashes","world_to_canonical"):
        if report.get(key)!=source[key]: raise ValueError("Survey/source mesh binding mismatch: "+key)
    if report.get("completion_status") not in VALID_STATUS: raise ValueError("Unsupported survey state")
    proof=audit_run(report,[],[],{},run)
    if proof.get("status")!="scored" or proof["delivery"]["invalid_receipts"]:
        raise ValueError("Missing or invalid delivery receipts")
    for c in proof["evidence"].values():
        if c["ungrounded_ids"] or c["face_binding_failure_ids"] or c["exact_face_bindings_scored"]!=c["claims"]:
            raise ValueError("Claim provenance or exact sample binding failed")
    trace=[json.loads(l) for l in (run/"trace.jsonl").read_text(encoding="utf-8").splitlines() if l]
    read,damage,delivered,reading_history=_claims(trace)
    source["index_domain"]={"meaning":"canonical imported stele3d indexed triangle arrays; validate before joining",
                            "canonical_vertices_f64le_sha256":_index_digest(mesh.vertices,"<f8"),
                            "face_indices_i64le_sha256":_index_digest(mesh.faces,"<i8"),
                            "indices_start_at":0}
    views={v["id"]:v for v in report["evidence"]}
    for g in report["glyphs"]:
        if read.get(g["id"])!=(g["observed_text"],g["inferred_candidates"]):
            raise ValueError("Glyph differs from last accepted reader action")
    semantics={}
    for g in report["glyphs"]:
        path=_path(run,g["face_mask"])
        if sha_file(path)!=g["face_mask_sha256"]: raise ValueError("Glyph sample mask changed during export")
        with np.load(path,allow_pickle=False) as samples:
            face_ids=samples["face_id"]
            native_hits=len(face_ids)
            synthetic_hits=int(mesh.synthetic_hit_mask(face_ids).sum())
        semantics[g["id"]]=_semantic(g,reading_history[g["id"]],views,native_hits,synthetic_hits)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".handoff-") as tmp:
        stage=Path(tmp)/"packet";stage.mkdir()
        jobs=[]
        for d in report["damage_candidates"]:
            label_name=d["damage_status"]; ref=views[d["evidence_ids"][0]]
            if damage.get(d["id"])!=(label_name,d["polygon_1000"],ref["id"]):
                raise ValueError("Damage differs from last accepted reader action")
            if not ref["aligned"] or ref["panel"]!=d["panel"]: raise ValueError("Non-aligned primary damage view")
            z,face,bary=_load_observation(run,ref)
            if (face>=len(mesh.faces)).any(): raise ValueError("Face index exceeds source mesh")
            camera=Camera(**ref["camera"]); frame=mesh.frames[ref["panel"]]
            # Rebuild footprint from raw camera-space coordinates, never use free annotation metadata alone.
            xy=np.asarray(d["polygon_1000"],float)/1000.
            vertices=camera.unproject(xy[:,0],xy[:,1],np.zeros(len(xy)))@frame[:2].T
            fullpoly=_poly_pixels(camera,frame,vertices)
            c,sl,window=_crop(camera,fullpoly)
            z,face,bary=z[sl],face[sl],bary[sl]
            locked=face>=0; focus=fullpoly[sl]
            synthetic=mesh.synthetic_hit_mask(face)
            measured=locked&~synthetic
            suspects=focus&measured if label_name!="missing_surface" else np.zeros_like(measured)
            nohit=np.zeros_like(measured); proposal=nohit.copy(); anchor=nohit.copy(); competing=[]
            flags=[]; fit=None; verification=None
            terminal=trace[-1]["result"].get("status")==report["completion_status"]
            if not terminal or report["completion_status"] in {"partial_budget_exhausted","paused_transport"}:
                flags.append("survey_transport_or_budget_incomplete")
            if label_name=="missing_surface":
                # Work with an actual enclosed connected void, never fill a box or the exterior.
                interior=binary_fill_holes(locked)&~locked
                cc,n=label(interior)
                for k in range(1,n+1):
                    item=cc==k; overlapping=(item&focus).sum()
                    if overlapping>=max(4,.80*item.sum()): nohit|=item
                if nohit.any():
                    anchor=_ring(nohit,measured)
                    y,x=np.nonzero(anchor)
                    A=np.c_[np.ones(len(y)),(x+.5)/c.width,(y+.5)/c.height]
                    fit=np.linalg.lstsq(A,z[anchor],rcond=None)[0] if len(y)>=12 else None
                    if _ring(nohit,locked)[synthetic].any():
                        flags.append("publisher_tagged_fill_in_gap_rim")
                    elif fit is None or np.linalg.matrix_rank(A)<3 or np.max(np.abs(A@fit-z[anchor]))>3*max(c.pitch):
                        flags.append("unstable_or_missing_rim")
                    elif (binary_dilation(nohit)&~nohit&~measured).any() or nohit.sum()>min(14000,.24*nohit.size):
                        flags.append("oversized_or_open_boundary")
                    else:
                        competing=_alternate_witnesses(run,views,c,nohit,fit,ref["id"],delivered)
                        if any(v["near_sheet_hits"]>=max(3,.05*v["target_samples"]) for v in competing):
                            flags.append("another_delivered_view_has_near_sheet_hits")
                        if not flags:
                            verification=verify_gap(mesh,c,nohit)
                            if verification["status"]=="no_source_triangle_in_tested_interior":
                                proposal=nohit.copy()
                            else:
                                flags.append(verification["status"])
                else: flags.append("no_bounded_component_with_enough_overlap")
            else: flags.append("measured_geometry_diagnosis_not_deletion")
            rect=[*vertices.min(0).tolist(),*vertices.max(0).tolist()]
            overlap=lambda r: min(r[2],rect[2])>max(r[0],rect[0]) and min(r[3],rect[3])>max(r[1],rect[1])
            glyphs=[semantics[g["id"]] for g in report["glyphs"] if g["panel"]==ref["panel"] and overlap(g["canonical_rect"])]
            center=(vertices.min(0)+vertices.max(0))/2
            same=[g for g in report["glyphs"] if g["panel"]==ref["panel"] and g["observed_text"] is not None
                  and g.get("damage_status") in {"unknown","none"} and not overlap(g["canonical_rect"])]
            same.sort(key=lambda g: (np.linalg.norm((np.asarray(g["canonical_rect"][:2])+g["canonical_rect"][2:])/2-center),g["id"]))
            neighbors=[semantics[g["id"]] for g in same[:4]]
            states=np.zeros_like(face,np.uint8);states[measured]=1;states[suspects]=2;states[nohit]=3;states[synthetic]=4
            rel=f"{d['id']}.npz"
            if len(d["id"])!=6 or not d["id"].startswith("d_") or not d["id"][2:].isdigit():
                raise ValueError("Unexpected damage id")
            pictures={}
            for mode in ("relief_local","validity","rubbing","normal_rgb"):
                if mode not in delivered.get(ref["id"],()): continue
                source_png=_path(run,ref["images"][mode])
                if sha_file(source_png)!=ref["image_sha256"][mode]: raise ValueError("Visual conditioning changed")
                fn=f"{d['id']}_{mode}.png"
                with Image.open(source_png) as im:
                    if im.size!=(camera.width,camera.height):raise ValueError("Conditioning raster/camera mismatch")
                    im.crop(window).save(stage/fn)
                pictures[mode]={"file":fn,"sha256":sha_file(stage/fn),"derived_from_sha256":ref["image_sha256"][mode]}
            if verification is not None and verification["witness"] is not None:
                verification["targeted_view"]=_render_conflict(mesh,stage,c,verification["witness"],d["id"],ref["id"])
            native,seam,native_flags=_native_context(mesh,c,proposal,fit if proposal.any() else None)
            if "context_face_ids" in native:
                native["context_publisher_synthetic"] = mesh.synthetic_hit_mask(native["context_face_ids"])
            np.savez_compressed(stage/rel, depth=z,face_id=face,barycentric_12=bary,state=states,
                                preserve=locked,publisher_synthetic=synthetic,proposal=proposal,anchor=anchor,focus=focus,**native)
            jobs.append({"job_id":d["id"],"kind":label_name,"panel":ref["panel"],
                "source_damage_view":ref["id"],"source_damage_views":d["evidence_ids"],
                "camera":asdict(c),"source_pixel_window":window,"pixel_pitch":c.pitch,
                "data":rel,"data_sha256":sha_file(stage/rel),"proposal_samples":int(proposal.sum()),
                "publisher_synthetic_hit_samples":int(synthetic.sum()),
                "publisher_synthetic_hits_inside_claim":int((synthetic&focus).sum()),
                "action":"preview_missing_sheet_only" if proposal.any() else "diagnostic_only",
                "flags":flags,"competing_views":competing,"source_gap_verification":verification,"semantic_context":glyphs,
                "historical_relief":({
                    "interior_status":"unresolved","stroke_continuity":"unresolved",
                    "candidate_status":"hypotheses_only","unique_reconstruction_authorized":False,
                    "reason":"A view-bounded gap and intact rim constrain seating, not historical interior or stroke continuity.",
                } if label_name=="missing_surface" else {
                    "interior_status":"not_assessed","unique_reconstruction_authorized":False,
                    "reason":"Diagnosis does not authorize alteration of measured relief.",
                }),
                "visual_conditioning":pictures,"neighboring_glyph_hypotheses_reference_only":neighbors,
                "native_patch":{"status":"seat_candidate_only" if seam else "blocked","seam_vertices":len(seam),
                                "flags":native_flags,"existing_vertices_and_faces":"immutable"}})
        if not mesh.intact(): raise ValueError("Source changed while preparing repair packet")
        if (sha_file(run/"survey.json")!=input_hashes["survey_sha256"] or
            sha_file(run/"trace.jsonl")!=input_hashes["trace_sha256"]):
            raise ValueError("Source run changed while exporting")
        requests=[]
        for j in jobs:
            v=j["source_gap_verification"]
            if "publisher_tagged_fill_in_gap_rim" in j["flags"] or j["publisher_synthetic_hits_inside_claim"]:
                requests.append({"job_id":j["job_id"],"query":"review_publisher_tagged_fill",
                                 "preferred":"obtain the pre-fill or an independent scan; never treat the existing fill as historical geometry"})
            if v and v["status"]=="source_geometry_in_raster_gap":
                requests.append({"job_id":j["job_id"],"query":"review_subpixel_source_geometry",
                                 "preferred":"preserve source; inspect the targeted native face and measured local render",
                                 "face_id":v["witness"]["face_id"],"xyz_canonical":v["witness"]["xyz_canonical"],
                                 "targeted_view_id":v["targeted_view"]["id"],"witness_visibility":v["targeted_view"]["witness_visibility"]})
            elif v and v["status"].startswith("unresolved_"):
                requests.append({"job_id":j["job_id"],"query":"hold_gap_without_native_countercheck",
                                 "reason":v["status"],"preferred":"narrow ROI or audit original triangle incidence before preview"})
            elif j["kind"]=="missing_surface" and j["action"]=="diagnostic_only":
                requests.append({"job_id":j["job_id"],"query":"confirm_sheet_or_occluder",
                                 "preferred":"aligned validity and separated oblique depth near the rim",
                                 "stop":"bounded rim confirmed, competing surface measured, or held for independent acquisition"})
            elif j["kind"]=="missing_surface" and j["native_patch"]["status"]=="blocked":
                requests.append({"job_id":j["job_id"],"query":"inspect_native_boundary",
                                 "preferred":"original mesh incidence or independent scan; do not synthesize a loop"})
            elif j["kind"]!="missing_surface":
                requests.append({"job_id":j["job_id"],"query":"verify_profile_and_preserve",
                                 "preferred":"measure cross-sections and neighboring intact glyphs before considering treatment"})
        packet={"schema":SCHEMA,"source":source,"reacquisition_requests":requests,
                "dependencies":input_hashes,
                "policy":{"mesh_write_authorized":False,"printing_or_engraving_authorized":False,
                          "text_evidence":"Claim images describe availability, not causal attribution. Native bindings locate a claim, never verify engraved text. Missing legacy provenance is unknown.",
                          "depth_meaning":"first hit along camera normal, in canonical mesh units; NaN is unknown",
                          "states":{"0":"no observation","1":"measured preserve","2":"measured suspect preserve","3":"bounded observed ray absence; not a claim of lost original material",
                                    "4":"source-file hit on publisher-tagged synthetic geometry; locked, not measured support"}},
                "survey_status":report["completion_status"],"unresolved_regions":report["unresolved_regions"],
                "declared_reading_order":{"status":"unverified_reader_hypothesis","panels":report["layout"],
                                          "alternative_orders":_order_hypotheses(report),
                                          "policy":"do not treat an order hypothesis as textual restoration evidence"},
                "localized_glyphs":[semantics[g["id"]] for g in report["glyphs"]], "jobs":jobs}
        if report.get("surface_identity"):
            # The handoff carries survey disposition, not the underlying full-view proof files.
            packet["surface_identity_summary"]={
                "source":report["surface_identity"],
                "non_independent_region_ids":[r["id"] for r in report["regions"] if r["status"]=="surface_alias"],
                "policy":"same native face from reverse camera is not independent geometric evidence"}
        dump(stage/"handoff.json",packet)
        os.rename(stage,out)
    return packet


def preview(packet_dir, job_id, out):
    """CPU baseline: Dirichlet sheet preview. No modification of input or protected samples."""
    packet_dir,out=Path(packet_dir),Path(out)
    if out.exists() or out.resolve().is_relative_to(packet_dir.resolve()): raise ValueError("Use new output outside evidence packet")
    p=_json(packet_dir/"handoff.json")
    if p.get("schema")!=SCHEMA or p["policy"]["mesh_write_authorized"] is not False:
        raise ValueError("Unexpected repair policy")
    jobs=[j for j in p["jobs"] if j["job_id"]==job_id]
    if len(jobs)!=1 or jobs[0]["action"]!="preview_missing_sheet_only":
        raise ValueError("Job does not authorize even an isolated sheet preview")
    j=jobs[0]; f=_path(packet_dir,j["data"])
    if sha_file(f)!=j["data_sha256"]: raise ValueError("Packet data hash mismatch")
    with np.load(f,allow_pickle=False) as arrays:
        z,allowed,keep,state,face=[arrays[k] for k in ("depth","proposal","preserve","state","face_id")]
    if not (z.shape==allowed.shape==keep.shape==state.shape==face.shape): raise ValueError("Invalid grid dimensions")
    if np.any(allowed&((state!=3)|keep|np.isfinite(z)|(face>=0))) or not np.array_equal(keep,np.isfinite(z)):
        raise ValueError("Preview would overwrite measurements")
    y,x=np.nonzero(allowed); n=len(x); h,w=z.shape
    if not 0<n<=14000 or min(y.min(),x.min(),h-1-y.max(),w-1-x.max())<1: raise ValueError("Unbounded preview")
    ind=np.full(z.shape,-1,np.int32); ind[y,x]=np.arange(n)
    c=Camera(**j["camera"])
    row=[]; col=[]; data=[]; r=np.zeros(n)
    for i,(rr,cc) in enumerate(zip(y,x)):
        diagonal=0.
        for dy,dx,pitch in ((1,0,c.pitch[1]),(-1,0,c.pitch[1]),(0,1,c.pitch[0]),(0,-1,c.pitch[0])):
            wt=1./pitch**2; ty,tx=rr+dy,cc+dx; diagonal+=wt
            if ind[ty,tx]>=0: row.append(i);col.append(ind[ty,tx]);data.append(-wt)
            elif keep[ty,tx]: r[i]+=wt*z[ty,tx]
            else: raise ValueError("Unmeasured preview boundary")
        row.append(i);col.append(i);data.append(diagonal)
    values=spsolve(csr_matrix((data,(row,col)),shape=(n,n)),r)
    if not np.isfinite(values).all(): raise ValueError("Non-finite preview")
    xyz=c.unproject((x+.5)/w,(y+.5)/h,values)
    transform=np.asarray(p["source"]["world_to_canonical"])
    world=(np.c_[xyz,np.ones(n)]@np.linalg.inv(transform).T)[:,:3]
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("xb") as fp:
        np.savez_compressed(fp,row=y,col=x,depth=values,xyz_canonical=xyz,xyz_source=world,
                            source_mesh_sha256=p["source"]["mesh_sha256"],packet_sha256=sha_file(packet_dir/"handoff.json"),
                            job_data_sha256=j["data_sha256"],job_id=job_id,preview_only=True)
    return {"job_id":job_id,"generated_samples":n,"measured_samples_overwritten":0,"preview_only":True}


def check_native(packet_dir, job_id, candidate):
    """Unmerged candidate validation, not proof of all topology or historic correctness."""
    packet_dir,candidate=Path(packet_dir),Path(candidate)
    m=_json(packet_dir/"handoff.json")
    if m.get("schema")!=SCHEMA or m["policy"]["mesh_write_authorized"] is not False:
        raise ValueError("Unexpected repair policy")
    rows=[j for j in m["jobs"] if j["job_id"]==job_id and j["native_patch"]["status"]=="seat_candidate_only"]
    if len(rows)!=1: raise ValueError("No mesh seam for this job")
    j=rows[0]; f=_path(packet_dir,j["data"])
    if sha_file(f)!=j["data_sha256"]: raise ValueError("Packet data hash mismatch")
    with np.load(f,allow_pickle=False) as a:
        seam=a["seam_vertex_ids"]; coords=a["seam_vertices_canonical"]
        context=a["context_vertex_ids"][a["context_faces"]]; allowed=a["proposal"]
    header={"source_mesh_sha256":m["source"]["mesh_sha256"],"packet_sha256":sha_file(packet_dir/"handoff.json"),
            "job_data_sha256":j["data_sha256"],"job_id":job_id}
    with np.load(candidate,allow_pickle=False) as a:
        if set(a.files)!=set(header)|{"seam_vertex_ids","new_vertices_canonical","faces"}:
            raise ValueError("Candidate must be an additive patch without replacement geometry")
        for k,v in header.items():
            if a[k].ndim!=0 or a[k].item()!=v: raise ValueError("Candidate binding mismatch: "+k)
        if not np.array_equal(a["seam_vertex_ids"],seam): raise ValueError("Exact ordered seam IDs required")
        new,faces=a["new_vertices_canonical"],a["faces"]
    k=len(seam); v=np.vstack([coords,new]) if new.ndim==2 and new.shape[1]==3 else None
    if v is None or len(v)>20000 or not np.isfinite(v).all() or len(np.unique(v,axis=0))!=len(v):
        raise ValueError("Invalid/duplicate patch vertices")
    if (faces.ndim!=2 or faces.shape[1]!=3 or not np.issubdtype(faces.dtype,np.integer) or not 0<len(faces)<=40000
        or faces.min()<0 or faces.max()>=len(v) or len(np.unique(faces.ravel()))!=len(v)):
        raise ValueError("Invalid patch triangle indices")
    if len(np.unique(np.sort(faces,axis=1),axis=0))!=len(faces):
        raise ValueError("Duplicate patch triangle")
    c=Camera(**j["camera"]); projected=c.project(v)
    if (projected[:,:2]<0).any() or (projected[:,:2]>=1).any(): raise ValueError("Patch outside crop")
    phi=projected[faces]
    acc=(phi[:,1,0]-phi[:,0,0])*(phi[:,2,1]-phi[:,0,1])-(phi[:,1,1]-phi[:,0,1])*(phi[:,2,0]-phi[:,0,0])
    if np.any(np.abs(acc)<1e-12) or (np.any(acc>0) and np.any(acc<0)):
        raise ValueError("Inverted or degenerate projected sheet triangles")
    wanted={tuple(sorted((i,(i+1)%k))) for i in range(k)}
    # The packet carries source orientation; face IDs and vertex IDs remain immutable.
    source_edges={}
    native_expected={tuple(sorted((int(seam[a]),int(seam[b])))) for a,b in wanted}
    for col in range(3):
        raw=context[:,[col,(col+1)%3]]
        possible=raw[np.isin(raw,seam).all(1)]
        for a,b in possible:
            edge=tuple(sorted((int(a),int(b))))
            if edge in native_expected: source_edges.setdefault(edge,[]).append((int(a),int(b)))
    edges={}
    for i,tri in enumerate(faces):
        for a,b in zip(tri,np.roll(tri,-1)):
            a,b=int(a),int(b)
            if a==b: raise ValueError("Degenerate edge")
            edges.setdefault(tuple(sorted((a,b))),[]).append((i,a,b))
    if {e for e,rs in edges.items() if len(rs)==1}!=wanted or any(len(rs)>2 for rs in edges.values()):
        raise ValueError("Patch boundary does not exactly equal locked seam")
    ties=[set() for _ in faces]
    for e,rs in edges.items():
        if len(rs)==1:
            _,a,b=rs[0]
            ai,bi=int(seam[a]),int(seam[b])
            if source_edges.get(tuple(sorted((ai,bi))))!=[(bi,ai)]: raise ValueError("Patch winding does not match source rim")
        else:
            (i,a,b),(j1,z,y)=rs
            if (a,b)!=(y,z): raise ValueError("Inconsistent patch winding")
            ties[i].add(j1);ties[j1].add(i)
    seen=set(); stack=[0]
    while stack:
        i=stack.pop()
        if i in seen:continue
        seen.add(i);stack.extend(ties[i]-seen)
    if len(seen)!=len(faces):raise ValueError("Disconnected patch")
    # Sheet support is an engineering raster test, not a general 3D self-intersection proof.
    layer=Image.new("L",(c.width,c.height)); draw=ImageDraw.Draw(layer)
    pixels=phi[:,:,:2]*[c.width,c.height]-.5
    for tri in pixels: draw.polygon([tuple(x) for x in tri],fill=1)
    actual=np.asarray(layer,dtype=bool)
    scope=binary_dilation(allowed,iterations=2)
    known_depth=coords@np.asarray(c.normal)-np.asarray(c.origin)@np.asarray(c.normal)
    generated=projected[k:,2]
    if (len(generated) and np.any((generated<known_depth.min()-3*max(c.pitch))|(generated>known_depth.max()+3*max(c.pitch)))):
        raise ValueError("Generated geometry outside conservative depth corridor")
    coverage=(actual&allowed).sum()/max(1,allowed.sum())
    if (actual&~scope).any() or coverage<.80: raise ValueError("Patch spills beyond observed gap or does not cover it")
    return {"job_id":job_id,"status":"engineering_checks_passed_not_authorized",
            "locked_seam_vertices":k,"patch_faces":len(faces),"new_vertices":len(new),"proposal_coverage":float(coverage),
            "source_geometry_replaced":0,"mesh_write_authorized":False}
