"""Compare exact transcription and spatial evidence, without sharing GT with agent."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .geometry import sha_file
from .agent import rect_iou
from .metrics import EVALUATION_SCHEMA, assign, text_quality, audit_run, instance_scores


def edit_counts(ref,hyp):
    prev=[(j,0,0,j) for j in range(len(hyp)+1)] # cost, substitution, deletion, insertion
    for i,c in enumerate(ref,1):
        cur=[(i,0,i,0)]
        for j,d in enumerate(hyp,1):
            cost,s,rm,ins=prev[j-1]
            match=(cost+(c!=d),s+(c!=d),rm,ins)
            cost,s,rm,ins=prev[j]
            delete=(cost+1,s,rm+1,ins)
            cost,s,rm,ins=cur[-1]
            insert=(cost+1,s,rm,ins+1)
            cur.append(min((match,delete,insert),key=lambda x:x[0]))
        prev=cur
    return prev[-1]


def evaluate(report,gt,damage_gt=None,run_dir=None):
    if gt.get("mesh_sha256")!=report["mesh_sha256"]:
        raise ValueError("Evaluation ground truth must bind the same mesh SHA-256")
    if gt.get("unit")!=report["unit"]: raise ValueError("Evaluation GT unit does not match survey")
    if any(x["panel"]!="front" for x in gt["glyphs"]):
        raise ValueError("Version-2 world_rect reference schema currently supports the front panel only")
    ref=sorted(gt["glyphs"],key=lambda x:x["order"])
    hyp=report["glyphs"]
    ordered="".join(x["text"] for x in ref)
    observed="".join(x["observed_text"] or "□" for x in hyp)
    cost,sub,deletion,insertion=edit_counts(ordered,observed)
    trans=np.asarray(report["world_to_canonical"])
    rr=[(np.asarray(x["world_rect"])*trans[0,0]+np.tile(trans[:2,3],2)).tolist() for x in ref]
    rows=report["regions"]
    scores=np.array([[rect_iou(a,b["canonical_rect"]) if x["panel"]==b["panel"] else 0 for b in hyp]
                       for a,x in zip(rr,ref)],float).reshape(len(ref),len(hyp))
    match=assign(scores,.25)
    fully_covered=sum(any(r["panel"]==x["panel"] and r["status"]!="unseen" and
          r["rect"][0]<=(a[0]+a[2])/2<=r["rect"][2] and r["rect"][1]<=(a[1]+a[3])/2<=r["rect"][3]
          for r in rows) for a,x in zip(rr,ref))
    right=sum(ref[i]["text"]==hyp[j]["observed_text"] for i,j in match.items())
    result={"schema":EVALUATION_SCHEMA,"text":text_quality(ref,hyp,match,edit_counts),"n_gt":len(ref),"n_pred":len(hyp),"cer":cost/max(1,len(ref)),
             "errors":{"substitutions":sub,"deletions":deletion,"insertions":insertion},
             "grounding":{"matching_iou_threshold":.25,"matched":len(match),
                "mean_matched_bbox_iou":float(np.mean([scores[i,j] for i,j in match.items()])) if match else None,
                "local_exact_character_acc":right/max(1,len(ref)),
                "correct_from_candidate":sum(any(c["text"]==ref[i]["text"] for c in hyp[j]["inferred_candidates"]) for i,j in match.items())},
             "gt_center_region_coverage":fully_covered/max(1,len(ref)),
             "spatially_matched_abstentions":sum(hyp[j]["observed_text"] is None for j in match.values()),
             "mock_not_ocr":str(report.get("contract",{}).get("model","")).startswith("mock"),
             "reader":report.get("contract",{}).get("model","unknown"),
             "cost":report["stats"],
             "scope":"Front glyph order, spatial support and selective reading; optional projected damage and evidence audit. No real-world inference implied."}
    if damage_gt is not None:
        result["damage"]=evaluate_damage(report,gt,damage_gt)
    if run_dir is not None:
        result["trace_audit"]=audit_run(report,ref,rr,match,run_dir,gt.get("damage_grid"),damage_gt)
    return result


def evaluate_damage(report,gt,path):
    spec=gt.get("damage_grid")
    if not spec or sha_file(path)!=spec.get("sha256"):
        raise ValueError("Private damage grid missing, unbound or changed")
    if spec.get("panel")!="front" or spec.get("row0")!="top" or spec.get("pixel_centers")!="inclusive_endpoint_vertices":
        raise ValueError("Unknown damage grid convention")
    with np.load(path,allow_pickle=False) as f:
        truth=f["damage"]
        instances=f["instance_id"] if "instance_id" in f else None
        delta=np.abs(f["observed_z"]-f["clean_z"]) if "observed_z" in f and "clean_z" in f else None
    if truth.shape!=tuple(spec["shape"]): raise ValueError("Damage grid shape mismatch")
    h,w=truth.shape
    names={1:"suspected_erosion",2:"suspected_spall",3:"suspected_fill",4:"missing_surface",5:"suspected_crack"}
    T=np.asarray(report["world_to_canonical"],dtype=float)
    if not np.allclose(T[:3,:3],np.eye(3)*T[0,0]) or T[0,0]<=0:
        raise ValueError("Damage evaluator accepts axis-aligned positive uniform canonical transforms only")
    a,b,c,d=np.asarray(spec["world_rect"])
    preds={k:np.zeros_like(truth,bool) for k in names.values()}
    anypred=np.zeros_like(truth,bool)
    n_unscored=0
    det=[]
    for item in report.get("damage_candidates",[]):
        if item["panel"]!="front":
            n_unscored+=1; continue
        q=(np.asarray(item["panel_polygon"])-T[:2,3])/T[0,0]
        coords=list(zip((q[:,0]-a)/(c-a)*(w-1),(d-q[:,1])/(d-b)*(h-1)))
        bitmap=Image.new("L",(w,h),0); ImageDraw.Draw(bitmap).polygon(coords,fill=1)
        m=np.asarray(bitmap,dtype=bool)
        anypred|=m
        det.append((item["damage_status"],m))
        if item["damage_status"] in preds: preds[item["damage_status"]]|=m
    def rates(p,g):
        hit=int((p&g).sum()); pp=int(p.sum()); gg=int(g.sum())
        return {"tp_pixels":hit,"pred_pixels":pp,"gt_pixels":gg,"precision":hit/pp if pp else None,
                "recall":hit/gg if gg else None,"iou":hit/(pp+gg-hit) if (pp+gg-hit) else None}
    visibility={}
    if delta is not None:
        for i in (1,2,3,5):
            g=truth==i
            visibility[names[i]]={"area_pixels":int(g.sum()),
                 "changed_on_grid_at_0p05_units":int((g&(delta>=.05)).sum())}
    instance_metrics=None
    if instances is not None and "instances" in spec:
        if instances.shape!=truth.shape or set(np.unique(instances))-{0,*[x["id"] for x in spec["instances"]]}:
            raise ValueError("Unbound damage instance labels")
        labels=spec["instances"]
        if len({x["id"] for x in labels})!=len(labels) or any(x["id"]<=0 or x["label"] not in names or
                not (instances==x["id"]).any() or not np.all(truth[instances==x["id"]]==x["label"]) for x in labels):
            raise ValueError("Damage instance and semantic labels disagree")
        instance_metrics=instance_scores(det,[(names[x["label"]],instances==x["id"]) for x in labels])
    return {"front_only":True,"instance_detection":instance_metrics,"geometry_change_diagnostic":visibility,"unscored_predictions_other_panels":n_unscored,
            "predictions":len(report.get("damage_candidates",[])),
            "any_candidate":rates(anypred,truth>0),
            "by_label":{name:rates(preds[name],truth==i) for i,name in names.items()},
            "scope":"2D front-grid polygon overlap; unknown causes may count toward any-candidate only; no background-negative claims for other panels."}
