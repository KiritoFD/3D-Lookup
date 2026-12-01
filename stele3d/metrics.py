"""Spatial, trace-backed evaluation; never imported by an adapter or exposed to a reader."""
from collections import Counter, defaultdict
from pathlib import Path
import json
from functools import lru_cache
from PIL import Image, ImageDraw
from .geometry import Camera, pixel_slice
import numpy as np
from scipy.optimize import linear_sum_assignment
from .geometry import sha_file

GEOMETRY={"neutral","raking_light","height","normal_rgb","height_layered","rubbing","relief_local","validity"}
EVALUATION_SCHEMA="stele3d-evaluation-v2"


def ratio(a,b):
    return a/b if b else None


def assign(scores,cutoff):
    n,m=scores.shape
    if not (n and m): return {}
    # Maximize valid pair count before total overlap; one prediction cannot claim two targets.
    ii,jj=linear_sum_assignment(-(scores+(scores>=cutoff)*(max(n,m)+1)))
    return {int(i):int(j) for i,j in zip(ii,jj) if scores[i,j]>=cutoff}


def text_quality(ref,hyp,match,edit_counts):
    erased={i for i,x in enumerate(ref) if x.get("observability")=="fully_erased"}
    other=set(range(len(ref)))-erased
    inverse={j:i for i,j in match.items()}
    pred=lambda i: hyp[match[i]].get("observed_text") if i in match else None
    confirmed=sum(bool(pred(i)) for i in other)
    correct=sum(pred(i)==ref[i]["text"] for i in other)
    unknown=sum(i in match and pred(i) is None for i in other)
    n_erased_asserted=sum(bool(pred(i)) for i in erased)
    n_erased_explicit=sum(i in match and pred(i) is None for i in erased)
    ref_seq="".join(ref[i]["text"] for i in sorted(other))
    # Erased matches are removed from visible CER, but extras and missed/abstained
    # visible slots are still errors. Full transcript CER remains independently available.
    hyp_seq="".join(x.get("observed_text") or "□" for j,x in enumerate(hyp) if inverse.get(j) not in erased)
    matched_order=[inverse[j] for j in range(len(hyp)) if j in inverse]
    pairs=len(matched_order)*(len(matched_order)-1)//2
    bad=sum(x>y for a,x in enumerate(matched_order) for y in matched_order[a+1:])
    return {"non_erased_targets":len(other),"known_erased_targets":len(erased),
            "visible_cer":ratio(edit_counts(ref_seq,hyp_seq)[0],len(ref_seq)),
            "grounded_correct_non_erased":correct,"grounded_read_recall":ratio(correct,len(other)),
            "grounded_assertions_non_erased":confirmed,"wrong_assertions_non_erased":confirmed-correct,
            "selective_read_accuracy":ratio(correct,confirmed),
            "explicit_abstentions_non_erased":unknown,
            "missing_non_erased_slots":sum(i not in match for i in other),
            "unmatched_assertions":sum(bool(x.get("observed_text")) and j not in inverse for j,x in enumerate(hyp)),
            "erased_assertions":n_erased_asserted,"erased_assertion_rate":ratio(n_erased_asserted,len(erased)),
            "explicit_erased_abstentions":n_erased_explicit,"erased_abstention_recall":ratio(n_erased_explicit,len(erased)),
            "erased_slots_omitted":sum(i not in match for i in erased),
            "matched_order_pairs":pairs,"matched_order_inversions":bad,"matched_order_accuracy":ratio(pairs-bad,pairs)}


def _path(root,rel):
    root=root.resolve()
    p=(root/rel).resolve()
    if not p.is_relative_to(root): raise ValueError("Evidence path escapes run directory")
    return p


def audit_run(report, ref, rects, match, run_dir, damage_spec=None, damage_gt=None):
    """Conservative front-facing geometric coverage: only delivered and hash-bound raw samples."""
    run=Path(run_dir)
    if not (run/"trace.jsonl").is_file(): return {"status":"unavailable_missing_trace"}
    trace=[json.loads(x) for x in (run/"trace.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if not trace or any("observations" not in e for e in trace):
        return {"status":"unavailable_legacy_or_empty_trace","note":"No image-mode delivery receipts; do not infer viewing from render existence."}
    views={x["id"]:x for x in report["evidence"]}
    attested=defaultdict(set); seen=defaultdict(set); first={}; first_view={}; accepted={}; errors=Counter()
    causes={}; receipt_images=0; receipt_pixels=0; bad_receipts=0
    # Geometry receipt precedes the answer in the same turn. A later recall cannot repair a past invalid claim.
    for event in trace:
        step=event["step"]
        for r in event["observations"]:
            vid,mode=r.get("view_id"),r.get("mode")
            receipt_images+=1; receipt_pixels+=r["pixels"]
            if not vid: continue
            v=views.get(vid)
            if v is None or mode not in v["images"] or r["pixels"]!=v["camera"]["width"]*v["camera"]["height"]:
                bad_receipts+=1; continue
            if mode not in attested[vid]:
                if sha_file(_path(run,v["images"][mode]))!=v["image_sha256"][mode]:
                    raise ValueError("Delivered image hash mismatch: "+vid+"/"+mode)
                attested[vid].add(mode)
            seen[vid].add(mode)
            first.setdefault((vid,mode),step)
            if mode in GEOMETRY:
                first_view.setdefault(vid,step)
        r=event.get("result",{})
        if "error" in r:
            key=r["error"].split(":",1)[0]
            errors[key]+=1
            continue
        for ident in r.get("glyphs",[])+r.get("damage_ids",[]):
            accepted[ident]=step
        if "review_id" in r and r.get("status") in {"resolved","inconclusive"}: causes[r["review_id"]]=step

    @lru_cache(maxsize=3)
    def raw_faces(ident):
        v=views[ident]
        raw=_path(run,v["raw"])
        if sha_file(raw)!=v["raw_sha256"]: raise ValueError("Raw evidence hash mismatch: "+ident)
        with np.load(raw,allow_pickle=False) as arr:
            f,b=arr["face_id"],arr["barycentric_12"]
        if f.shape!=(v["camera"]["height"],v["camera"]["width"]) or b.shape!=(*f.shape,2):
            raise ValueError("Raster shape mismatch")
        return f,b

    def exact_samples(x,v):
        if not all(k in x for k in ("face_mask","face_mask_sha256")): return None
        path=_path(run,x["face_mask"])
        if not path.is_file() or sha_file(path)!=x["face_mask_sha256"]: return False
        f,b=raw_faces(v["id"])
        if "bbox_1000" in x:
            sl,_=pixel_slice(Camera(**v["camera"]),x["bbox_1000"])
            fid,w=f[sl],b[sl]
        elif "polygon_1000" in x:
            h,w0=f.shape
            bitmap=Image.new("L",(w0,h),0)
            ImageDraw.Draw(bitmap).polygon([(u*w0/1000-.5,vv*h/1000-.5) for u,vv in x["polygon_1000"]],fill=1)
            sel=np.asarray(bitmap,dtype=bool)
            fid,w=f[sel],b[sel]
        else: return None
        good=fid>=0
        with np.load(path,allow_pickle=False) as z:
            return (np.array_equal(z["face_id"],fid[good]) and np.array_equal(z["barycentric_12"],w[good]) and
                    (not x.get("observed_text") or bool(good.any())))

    def check_refs(records,geometry=True):
        bad=[]; sample_bad=[]; samples_scored=0
        for x in records:
            ident=x["id"]; step=accepted.get(ident)
            ids=x.get("evidence_ids",[])
            if not ids or step is None or any(v not in views or not any(st<=step for (k,m),st in first.items() if k==v)
                                                for v in ids):
                bad.append(ident); continue
            if geometry and not any(first.get((ids[0],m),1e30)<=step for m in GEOMETRY):
                bad.append(ident); continue
            if x.get("damage_status")=="missing_surface" and ident.startswith("d_") and first.get((ids[0],"validity"),1e30)>step:
                bad.append(ident)
            exact=exact_samples(x,views[ids[0]])
            if exact is not None:
                samples_scored+=1
                if not exact: sample_bad.append(ident)
        return {"claims":len(records),"ungrounded_ids":bad,"evidence_pass_rate":ratio(len(records)-len(bad),len(records)),
                "exact_face_bindings_scored":samples_scored,"face_binding_failure_ids":sample_bad,
                "face_binding_pass_rate":ratio(samples_scored-len(sample_bad),samples_scored)}

    # A 9x9 lattice covers each reference cell rather than giving credit for a single overlap.
    masks={}; eligible=[]
    for ident in sorted(first_view,key=first_view.get):
        v=views[ident]
        if not v["aligned"]: continue
        masks[ident]=raw_faces(ident)[0]>=0
        eligible.append(v)

    covers={}
    frac=(np.arange(9)+.5)/9
    for i,(g,rect) in enumerate(zip(ref,rects)):
        a,b,c,d=rect
        xv,yv=np.meshgrid(a+(c-a)*frac,b+(d-b)*frac)
        measured=np.zeros((9,9),bool); sampled=np.zeros_like(measured); appeared=None
        for v in eligible:
            if v["panel"]!=g["panel"]: continue
            u0,v0,u1,v1=v["canonical_rect"]
            hit=masks[v["id"]]; h,w=hit.shape
            # Do not accept a broad context image with a tiny projected glyph.
            if min((c-a)/(u1-u0)*w,(d-b)/(v1-v0)*h)<48: continue
            ux=(xv-u0)/(u1-u0); vy=(v1-yv)/(v1-v0)
            good=(ux>=0)&(ux<1)&(vy>=0)&(vy<1)
            if not good.any(): continue
            xx=np.minimum(w-1,(ux[good]*w).astype(int)); yy=np.minimum(h-1,(vy[good]*h).astype(int))
            sampled|=good; measured[good]|=hit[yy,xx]
            if appeared is None and measured.mean()>=.75: appeared=first_view[v["id"]]
        covers[i]=(float(measured.mean()),float(sampled.mean()),appeared)
    reach=sum(x[0]>=.75 for x in covers.values())
    classified=check_refs(report["glyphs"])
    bound=set(classified["ungrounded_ids"])
    qualified=sum(covers[i][0]>=.75 and j in range(len(report["glyphs"])) and report["glyphs"][j]["id"] not in bound
                  for i,j in match.items())
    stroke_reach=[]
    for i,(g,box) in enumerate(zip(ref,rects)):
        if "surface_face_ids" not in g or g.get("observability")=="fully_erased": continue
        targets=np.asarray(g["surface_face_ids"],dtype=int)
        vis=np.zeros(len(targets),bool)
        for v in views.values():
            if v["panel"]!=g["panel"] or v["id"] not in first_view: continue
            # Only ever-delivered geometry counts. Exact face ID avoids crediting the occluder.
            ids=raw_faces(v["id"])[0]
            vis|=np.isin(targets,np.unique(ids[ids>=0]))
        evidence=None
        if i in match and report["glyphs"][match[i]].get("face_mask"):
            f=_path(run,report["glyphs"][match[i]]["face_mask"])
            if f.is_file():
                with np.load(f,allow_pickle=False) as z: n=len(np.intersect1d(targets,z["unique_face_id"]))
                evidence=ratio(n,len(targets))
        stroke_reach.append({"order":g["order"],"target_face_count":len(targets),"delivered_exact_stroke_face_recall":ratio(int(vis.sum()),len(targets)),
                             "accepted_claim_stroke_face_recall":evidence})
    rv=report.get("reviews",[])
    damage_reach=None
    if damage_spec and damage_gt and "instances" in damage_spec:
        with np.load(damage_gt,allow_pickle=False) as z:
            inst=z["instance_id"] if "instance_id" in z else None
        if inst is not None:
            H,W=inst.shape; a,b,c,d=damage_spec["world_rect"]
            T=np.asarray(report["world_to_canonical"])
            pitch=max((c-a)/(W-1),(d-b)/(H-1))*T[0,0]
            dam=[]
            for idx in damage_spec["instances"]:
                y,x=np.nonzero(inst==idx["id"])
                x=(a+x/(W-1)*(c-a))*T[0,0]+T[0,3]
                y=(d-y/(H-1)*(d-b))*T[0,0]+T[1,3]
                geom=np.zeros(len(x),bool); viewport=np.zeros(len(x),bool)
                for v in eligible:
                    if v["panel"]!="front" or max(v["pixel_pitch"])>1.6*pitch: continue
                    mask=masks[v["id"]]
                    u0,v0,u1,v1=v["canonical_rect"]
                    ux=(x-u0)/(u1-u0); vy=(v1-y)/(v1-v0)
                    ok=(ux>=0)&(ux<1)&(vy>=0)&(vy<1)
                    hit=mask[(vy[ok]*mask.shape[0]).astype(int),(ux[ok]*mask.shape[1]).astype(int)]
                    viewport|=ok
                    if idx["label"]==4:
                        if "validity" in seen[v["id"]]: geom[ok]|=~hit
                    else: geom[ok]|=hit
                dam.append({**idx,"samples":len(x),"delivered_viewport_fraction":ratio(int(viewport.sum()),len(x)),
                            "delivered_surface_or_validity_support":ratio(int(geom.sum()),len(x))})
            damage_reach={"grid_relative_max_pitch":1.6,"instances":dam}

    return {"status":"scored","delivery":{"confirmed_images":receipt_images,"confirmed_pixels":receipt_pixels,
                "attempted_images":report["stats"]["images_sent"],"attempted_pixels":report["stats"]["pixels_sent"],"invalid_receipts":bad_receipts},
            "damage_acquisition":damage_reach,"occluded_stroke_anchor_audit":stroke_reach,
            "evidence":{"glyph":classified,"damage":check_refs(report.get("damage_candidates",[]))},
            "active_coverage":{"min_projected_pixels_on_short_axis":48,"min_footprint_fraction":.75,"targets":len(ref),
               "measured_covered":reach,"measured_coverage":ratio(reach,len(ref)),
               "observed_viewport_coverage":ratio(sum(x[1]>=.75 for x in covers.values()),len(ref)),
               "claimed_and_measured_coverage":ratio(qualified,len(ref)),
               "per_target":[{"order":ref[i]["order"],"measured_fraction":a,"viewport_fraction":b,"first_covered_step":s}
                              for i,(a,b,s) in covers.items()]},
            "loop":{"n_actions":len(trace),"rejections":dict(errors),"reviews_opened":len(rv),
                    "reviews_closed":sum(r["id"] in causes for r in rv),
                    "reviews_inconclusive":sum(r["status"]=="inconclusive" for r in rv),
                    "reviews_still_open":sum(r["status"]=="open" for r in rv)}}


def instance_scores(preds,targets):
    # Each entry is (label-or-unknown, two-dimensional mask).
    r=np.zeros((len(targets),len(preds)),float)
    for i,(_,gt) in enumerate(targets):
        for j,(_,ph) in enumerate(preds):
            n=(gt|ph).sum(); r[i,j]=(gt&ph).sum()/n if n else 0.
    types=np.array([[a==b for b,_ in preds] for a,_ in targets],bool).reshape(r.shape)
    def summarize(m,thr):
        pairs=assign(m,thr); n=len(pairs); p=len(preds); g=len(targets)
        return {"tp":n,"fp":p-n,"fn":g-n,"gt_instances":g,"predicted_instances":p,
                "false_alarms_on_annotated_negative":p if not g else None,"precision":ratio(n,p),"recall":ratio(n,g),
                "f1":ratio(2*n,p+g),"mean_matched_iou":float(np.mean([m[i,j] for i,j in pairs.items()])) if pairs else None}
    return {str(q):{"agnostic":summarize(r,q),"typed":summarize(r*types,q)} for q in (.25,.5)}
