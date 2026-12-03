"""Offline draft crop diagnostics; reference geometry never enters a reader bundle."""
from collections import Counter

from .geometry import bbox1000

RUBRIC={"min_target_purity":.90,"max_neighbor_cell_fraction":.05,
        "min_target_cell_area_fraction":.05,"min_target_overlap_axis_fraction":.20}


def _span(b):
    return b[2]-b[0],b[3]-b[1]


def _overlap(a,b):
    return (max(0,min(a[2],b[2])-max(a[0],b[0])),
            max(0,min(a[3],b[3])-max(a[1],b[1])))


def describe_crop(box,slots):
    bbox1000(box)
    w,h=_span(box)
    x,y=(box[0]+box[2])/2,(box[1]+box[3])/2
    target=next((r for r in slots if r["bbox_1000"][0]<=x<r["bbox_1000"][2]
                 and r["bbox_1000"][1]<=y<r["bbox_1000"][3]),None)
    result={"bbox_1000":box,"view_span_fraction":[w/1000,h/1000]}
    if target is None:
        return {**result,"flags":["no_center_slot"]}
    cell=target["bbox_1000"]
    u,v=_span(cell)
    iw,ih=_overlap(box,cell)
    purity=iw*ih/(w*h)
    coverage=iw*ih/(u*v)
    axes=[iw/u,ih/v]
    neighbors=[]
    for s in slots:
        if s["id"]==target["id"]: continue
        b=s["bbox_1000"]
        sw,sh=_span(b)
        ox,oy=_overlap(box,b)
        if ox*oy: neighbors.append({"slot_id":s["id"],"cell_fraction":ox*oy/(sw*sh)})
    max_neighbor=max((r["cell_fraction"] for r in neighbors),default=0.)
    flags=[]
    if purity<RUBRIC["min_target_purity"] or max_neighbor>RUBRIC["max_neighbor_cell_fraction"]:
        flags.append("context_risk")
    if coverage<RUBRIC["min_target_cell_area_fraction"] or min(axes)<RUBRIC["min_target_overlap_axis_fraction"]:
        flags.append("small_extent_risk")
    return {**result,"center_slot_id":target["id"],"target_purity":purity,
            "target_coverage":coverage,"target_axis_coverage":axes,"neighbors":neighbors,
            "flags":flags or ["contained_extent"]}


def case_scope(reference,draft,decisions,eligible,score_args):
    from .review_eval import _rewrite
    from .slot_eval import score
    before=score(reference,draft,**score_args)
    after=score(reference,_rewrite(draft,decisions),**score_args)
    assignment={a["glyph_id"]:(a["status"],b["status"]) for a,b in zip(before["rows"],after["rows"])
                if "glyph_id" in a}
    rows=[]
    for g in draft:
        if g["id"] not in eligible: continue
        a,b=assignment.get(g["id"],("not_selected_by_center_score",)*2)
        rows.append({"glyph_id":g["id"],"center_score_transition":a+" -> "+b,
                     **describe_crop(g["bbox_1000"],reference["slots"])})
    return rows


def summarize_scope(rows):
    counts={}
    for r in rows:
        key="+".join(r["flags"])
        counts.setdefault(key,Counter()).update([r["center_score_transition"]])
    return {key:{"count":sum(c.values()),"center_score_transitions":dict(c)} for key,c in counts.items()}
