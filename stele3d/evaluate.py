"""Compare exact transcription and spatial evidence, without sharing GT with agent."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .agent import rect_iou
from .engine import intersect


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


def evaluate(report,gt):
    if gt.get("mesh_sha256")!=report["mesh_sha256"]:
        raise ValueError("Evaluation ground truth must bind the same mesh SHA-256")
    if gt.get("unit")!=report["unit"]: raise ValueError("Evaluation GT unit does not match survey")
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
    match={}
    if len(ref) and len(hyp):
        # Prefer maximizing valid assignments, then overlap.
        ii,jj=linear_sum_assignment(-(scores + (scores>=.25)*max(len(ref),len(hyp))))
        match={int(i):int(j) for i,j in zip(ii,jj) if scores[i,j]>=.25}
    fully_covered=sum(any(r["panel"]==x["panel"] and r["status"]!="unseen" and
          r["rect"][0]<=(a[0]+a[2])/2<=r["rect"][2] and r["rect"][1]<=(a[1]+a[3])/2<=r["rect"][3]
          for r in rows) for a,x in zip(rr,ref))
    right=sum(ref[i]["text"]==hyp[j]["observed_text"] for i,j in match.items())
    return {"n_gt":len(ref),"n_pred":len(hyp),"cer":cost/max(1,len(ref)),
             "errors":{"substitutions":sub,"deletions":deletion,"insertions":insertion},
             "grounding":{"matching_iou_threshold":.25,"matched":len(match),
                "mean_matched_bbox_iou":float(np.mean([scores[i,j] for i,j in match.items()])) if match else None,
                "local_exact_character_acc":right/max(1,len(ref)),
                "correct_from_candidate":sum(any(c["text"]==ref[i]["text"] for c in hyp[j]["inferred_candidates"]) for i,j in match.items())},
             "gt_center_region_coverage":fully_covered/max(1,len(ref)),
             "spatially_matched_abstentions":sum(hyp[j]["observed_text"] is None for j in match.values()),
             "mock_not_ocr":str(report.get("contract",{}).get("model","")).startswith("mock"),
             "cost":report["stats"],
             "scope":"BBox metric and CER only; no surface damage/depth or open-source VLM benchmark implied."}
