"""Strict message validation; tool arguments cannot name arbitrary files or URLs."""
import math
from .geometry import bbox1000, MODES

ALLOWED={
    "inspect":({"region_id","view_id","bbox_1000","resolution","modes","yaw_deg","pitch_deg","azimuth_deg","elevation_deg","padding"},set()),
    "profile":({"view_id","polyline","samples"},{"view_id","polyline"}),
    "compare":({"view_id_a","view_id_b"},{"view_id_a","view_id_b"}),
    "search_text":({"query","top_k"},{"query"}),
    "register_findings":({"region_id","view_id","status","direction","glyphs"},{"region_id","view_id","status"}),
    "trace_groove":({"view_id","polyline","half_width_1000"},{"view_id","polyline"}),
    "register_damage":({"view_id","items"},{"view_id","items"}),
    "suggest_views":({"region_id","top_k"},{"region_id"}),
    "open_review":({"view_id","bbox_1000","kind","question"},{"view_id","bbox_1000","kind","question"}),
    "close_review":({"review_id","view_id","decision","note"},{"review_id","view_id","decision","note"}),
    "recall":({"view_id","mode"},{"view_id"}),
    "director_host":({"kind","key"},{"kind","key"}),
    "assess_gap":({"candidate_id","view_id","decision","observed_text","reason"},{"candidate_id","view_id","decision","observed_text","reason"}),
    "read_slot":({"glyph_id","view_id","observed_text","reason"},{"glyph_id","view_id","observed_text","reason"}),
    "skip_damage":({"reason"},{"reason"}),
    "verify_hypothesis":({"glyph_id","hypothesis_id","view_id","candidate_text","source_ids","residue_recall","intact_stone_conflict","abraded_fraction","verdict","note"},{"view_id","candidate_text"}),
    "query_region":({"region_id"},{"region_id"}),
    "query_surface":({"region_id"},{"region_id"}),
    "query_topology":({"region_id"},{"region_id"}),
    "measure_relief":({"region_id","view_id"},{"region_id"}),
    "query_visibility":({"region_id","top_k"},{"region_id"}),
    "compare_regions":({"region_id_a","region_id_b"},{"region_id_a","region_id_b"}),
    "propose_hypothesis":({"region_id","candidate_texts","question"},{"region_id","candidate_texts"}),
    "trace_stroke":({"view_id","polyline","half_width_1000"},{"view_id","polyline"}),
    "execute_plan":({"items"},{"items"}),
    "finish":({"summary","status"},set()),
}
STATES={"text","non_text","unresolved"}
TERMINAL={"resolved","falsified","ambiguous","insufficient_mesh","unobserved","budget_exhausted"}
CONF={"observed_clear","observed_partial","inferred_from_source","inferred_from_context","unknown"}
DIRECTIONS={"vertical_right_to_left","vertical_left_to_right","horizontal_left_to_right",
            "horizontal_right_to_left","mixed","unknown"}
DAMAGE={"unknown","none","suspected_erosion","suspected_crack","suspected_spall","suspected_fill","missing_surface","unclassified_discontinuity"}


def number(x,lo,hi,field="value"):
    if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi:
        raise ValueError(f"INVALID_ARGS: {field} must be a finite number in [{lo},{hi}], got {x!r}")
    return x


def integer(x,lo,hi,field="value"):
    if type(x) is not int:
        raise ValueError(f"INVALID_ARGS: {field} must be an integer, got {type(x).__name__} {x!r}")
    return number(x,lo,hi,field)


def string(x,n=240,empty=False):
    if not isinstance(x,str) or len(x)>n or (not empty and not x.strip()):
        raise ValueError("Invalid text field")
    return x


def validate(result):
    if not isinstance(result,dict) or set(result)-{"tool","args","purpose"}:
        raise ValueError("Expected object with tool, args, optional purpose")
    t=result.get("tool"); a=result.get("args")
    if not isinstance(t,str) or t not in ALLOWED or not isinstance(a,dict):
        raise ValueError("Unknown tool or invalid arguments")
    permitted, needed=ALLOWED[t]
    if set(a)-permitted or needed-set(a):
        raise ValueError(
            f"INVALID_ARGS for {t}: unexpected={sorted(set(a)-permitted)} missing={sorted(needed-set(a))} "
            f"allowed={sorted(permitted)}"
        )
    string(result.get("purpose",""),240,True)
    for key in ("region_id","view_id","view_id_a","view_id_b","region_id_a","region_id_b"):
        if key in a: string(a[key],60)
    if t=="finish" and "status" in a and a["status"] not in TERMINAL:
        raise ValueError("Invalid terminal status")
    if t=="query_visibility": integer(a.get("top_k",3),1,7)
    if t=="propose_hypothesis":
        string(a["question"],240)
        candidates=a["candidate_texts"]
        if not isinstance(candidates,list) or not 2<=len(candidates)<=5:
            raise ValueError("A hypothesis needs 2–5 candidate texts")
        for candidate in candidates: string(candidate,1)
    if t=="execute_plan":
        items=a["items"]
        if not isinstance(items,list) or not 1<=len(items)<=8:
            raise ValueError("A plan needs 1–8 read-only queries")
        for item in items:
            if not isinstance(item,dict) or set(item)!={"tool","args"} or not isinstance(item["args"],dict):
                raise ValueError("Invalid plan item")
            if item["tool"] not in {"query_region","query_surface","query_topology","measure_relief","query_visibility","compare_regions","profile","compare","suggest_views"}:
                raise ValueError("Plan permits read-only geometry queries only")
    if t=="director_host":
        string(a["kind"],32); string(a["key"],60)
    if t=="assess_gap":
        string(a["candidate_id"],60); string(a["reason"],180)
        if a["decision"] not in {"confirmed","unresolved","reject"}: raise ValueError("Invalid grid decision")
        if (a["decision"]=="confirmed") != (a["observed_text"] is not None): raise ValueError("Only a confirmed position can assert a glyph")
        if a["observed_text"] is not None: string(a["observed_text"],1)
    if t=="read_slot":
        string(a["glyph_id"],60); string(a["reason"],180)
        if a["observed_text"] is not None: string(a["observed_text"],1)
    if t=="skip_damage": string(a["reason"],180)
    if t=="verify_hypothesis":
        if not ({"glyph_id","hypothesis_id"} & set(a)):
            raise ValueError("INVALID_ARGS for verify_hypothesis: provide glyph_id or hypothesis_id")
        for key in ("glyph_id","hypothesis_id"):
            if key in a: string(a[key],60)
        string(a["candidate_text"],1)
        if "verdict" in a and a["verdict"] not in {"supported_partial_residue","rejected_intact_conflict","weak_partial_match","inconclusive_over_abraded"}:
            raise ValueError("Invalid hypothesis verification verdict")
        for metric in ("residue_recall","intact_stone_conflict","abraded_fraction"):
            if metric in a: number(a[metric],0,1)
        sids=a.get("source_ids",[])
        if not isinstance(sids,list) or len(sids)>6: raise ValueError("Invalid hypothesis source_ids")
        for sid in sids: string(sid,120)
        string(a.get("note",""),240,True)
    if t=="suggest_views": integer(a.get("top_k",3),1,7)
    if t=="open_review":
        bbox1000(a["bbox_1000"])
        if a["kind"] not in {"text","damage"}: raise ValueError("Review kind must be text or damage")
        string(a["question"],240)
    if t=="close_review":
        string(a["review_id"],60); string(a["note"],240)
        if a["decision"] not in {"resolved","inconclusive"}: raise ValueError("Invalid review decision")
    if t=="inspect":
        if (set(a)&{"region_id","view_id","bbox_1000"}) not in ({"region_id"},{"view_id","bbox_1000"}):
            raise ValueError("inspect requires region_id OR view_id with bbox_1000")
        if "bbox_1000" in a: bbox1000(a["bbox_1000"])
        integer(a.get("resolution",512),64,1536,"resolution")
        modes=a.get("modes",["neutral"])
        if not isinstance(modes,list) or not 1<=len(modes)<=3 or any(x not in MODES for x in modes) or len(set(modes))!=len(modes):
            raise ValueError("Invalid modes; request 1–3 distinct expressions")
        for key,lo,hi,default in (("yaw_deg",-60,60,0),("pitch_deg",-60,60,0),
                 ("azimuth_deg",-360,360,40),("elevation_deg",0,90,22),("padding",0,.2,0)):
            number(a.get(key,default),lo,hi,key)
    if t in {"profile","trace_groove","trace_stroke"}:
        if t=="profile": integer(a.get("samples",128),8,384)
        else: integer(a.get("half_width_1000",14),5,55)
        line=a["polyline"]
        if not isinstance(line,list) or not 2<=len(line)<=(16 if t=="trace_groove" else 6):
            raise ValueError("Invalid profile polyline")
        for p in line:
            if not isinstance(p,list) or len(p)!=2: raise ValueError("Invalid profile coordinate")
            for x in p: integer(x,0,1000)
        if not any(x!=line[0] for x in line): raise ValueError("Degenerate profile")
    if t=="search_text":
        string(a["query"],40); integer(a.get("top_k",4),1,8)
    if t=="finish": string(a.get("summary",""),1000,True)
    if t=="recall" and a.get("mode") is not None and a["mode"] not in MODES:
        raise ValueError("Unknown display mode")
    if t=="register_damage":
        items=a["items"]
        if not isinstance(items,list) or not 1<=len(items)<=12:
            raise ValueError("Expected 1–12 damage items")
        for item in items:
            if not isinstance(item,dict) or set(item)-{"polygon_1000","damage_status","support_view_ids","support_profile_ids","note","damage_id","groove_id"}:
                raise ValueError("Invalid damage item")
            if item.get("damage_status") not in DAMAGE-{"none","unknown"}:
                raise ValueError("Use a candidate or observation label")
            xy=item.get("polygon_1000")
            if not isinstance(xy,list) or not 3<=len(xy)<=32:
                raise ValueError("Damage polygon needs 3–32 vertices")
            for pt in xy:
                if not isinstance(pt,list) or len(pt)!=2: raise ValueError("Invalid damage polygon coordinate")
                for v in pt: integer(v,0,1000)
            area=abs(sum(x*y2-y*x2 for (x,y),(x2,y2) in zip(xy,xy[1:]+xy[:1])))
            if not area: raise ValueError("Degenerate damage polygon")
            ids=item.get("support_view_ids",[])
            if not isinstance(ids,list) or len(ids)>4: raise ValueError("Invalid supporting views")
            for vid in ids: string(vid,60)
            ps=item.get("support_profile_ids",[])
            if not isinstance(ps,list) or len(ps)>4: raise ValueError("Invalid supporting profiles")
            for pid in ps: string(pid,60)
            if "groove_id" in item: string(item["groove_id"],60)
            string(item.get("note",""),300,True)
            if "damage_id" in item: string(item["damage_id"],60)
    if t=="register_findings":
        if a["status"] not in STATES or a.get("direction","unknown") not in DIRECTIONS:
            raise ValueError("Invalid region classification")
        glyphs=a.get("glyphs",[])
        if not isinstance(glyphs,list) or len(glyphs)>32 or (glyphs and a["status"]!="text"):
            raise ValueError(f"INVALID_ARGS: only text regions may record glyphs, at most 32 per call "
                             f"(got {len(glyphs) if isinstance(glyphs,list) else type(glyphs).__name__}); "
                             "submit large sets in several calls")
        for g in glyphs:
            if not isinstance(g,dict) or set(g)-{"bbox_1000","observed_text","confidence_class",
                "candidates","damage_status","order_hint","glyph_id","support_view_ids","uncertainty_reason","glyph_view_id"} or "bbox_1000" not in g:
                raise ValueError("Invalid glyph schema")
            bbox1000(g["bbox_1000"])
            c=g.get("confidence_class","unknown")
            if "uncertainty_reason" in g:
                if c=="observed_clear": raise ValueError("Clear reading cannot have an uncertainty reason")
                string(g["uncertainty_reason"],180)
            if c not in CONF or g.get("damage_status","unknown") not in DAMAGE: raise ValueError("Invalid glyph class")
            tx=g.get("observed_text")
            if c in {"observed_clear","observed_partial"}:
                string(tx,1)
                if tx in {"□","?"}: raise ValueError("Use null and unknown for an unread glyph")
            elif tx is not None: raise ValueError("Inferred glyphs cannot have observed_text")
            cand=g.get("candidates",[])
            if not isinstance(cand,list) or len(cand)>5: raise ValueError("Invalid candidates")
            for item in cand:
                if not isinstance(item,dict) or set(item)-{"text","source_ids"}: raise ValueError("Invalid candidate")
                string(item.get("text"),1)
                ids=item.get("source_ids",[])
                if not isinstance(ids,list) or len(ids)>4: raise ValueError("Invalid source IDs")
                for x in ids: string(x,60)
            if c=="inferred_from_source" and not any(x.get("source_ids") for x in cand):
                raise ValueError("Source inference must cite a returned document")
            ids=g.get("support_view_ids",[])
            if not isinstance(ids,list) or len(ids)>4: raise ValueError("Invalid glyph support views")
            for vid in ids: string(vid,60)
            if "order_hint" in g: integer(g["order_hint"],0,1000000)
            if "glyph_view_id" in g: string(g["glyph_view_id"],60)
            if "glyph_id" in g: string(g["glyph_id"],60)
    return t,a


TOOL_GUIDE="""Coordinates: bbox_1000=[left,top,right,bottom], integer 0..1000 in the named view. Use IDs provided by host.
inspect args: region_id OR view_id+bbox_1000; optional resolution (64..1536, normally 384–768), modes
[neutral,raking_light,height,height_layered,normal_rgb,rubbing,texture,relief_local,validity] (1–3), yaw_deg,pitch_deg,azimuth_deg,elevation_deg,padding.
profile args: view_id, polyline [[x,y],[x,y],...], optional samples. compare args: view_id_a,view_id_b.
register_findings args: region_id from pending/coverage, view_id of sufficiently detailed frontal evidence,
status text/non_text/unresolved, optional direction, and glyphs [{bbox_1000,observed_text:null or one character,
confidence_class:observed_clear/observed_partial/inferred_from_source/inferred_from_context/unknown,
candidates:[{text,source_ids:[]}], damage_status, support_view_ids, uncertainty_reason, order_hint, glyph_id, glyph_view_id (optional delivered view to which bbox refers) (only when updating)}].
Direction: vertical_right_to_left, vertical_left_to_right, horizontal_left_to_right, horizontal_right_to_left, mixed, unknown.
Damage: unknown, none, suspected_erosion, suspected_crack, suspected_spall, suspected_fill, missing_surface.
trace_groove args: view_id (aligned relief_local observation), polyline, half_width_1000 (relative to long edge); suggests measured width polygon, not diagnosis.
register_damage args: view_id (frontal), items [{polygon_1000:[[x,y],...],damage_status,support_view_ids:[],support_profile_ids:[],groove_id,note,damage_id (for update)}].
Record independent polygons, including between glyphs. Use validity plus an inner measured rim for missing surface; do not call a single dark region a hole.
suggest_views args: region_id, top_k. Ranks preview cameras by recovering surfaces occluded in delivered evidence. Inspect a suggested pose before claiming the content.
open_review args: view_id,bbox_1000,kind (text/damage),question; saves an unresolved target.
close_review args: review_id,view_id (a delivered, different local observation),decision resolved/inconclusive,note.
If the site remains unreadable, register a null glyph at its location; do not silently skip it or present a guessed character as observed.
recall args: view_id, optional mode; sends the exact saved image again. Queries consume budget.
search_text args: query (already observed characters), top_k.
Active Mesh V2 geometry tools (read-only, return unit + native face binding + validity):
query_region args: region_id. query_surface args: region_id. query_topology args: region_id.
measure_relief args: region_id, optional view_id. query_visibility args: region_id, optional top_k.
compare_regions args: region_id_a,region_id_b. propose_hypothesis args: region_id,candidate_texts (2–5 single characters),question.
trace_stroke args: view_id,polyline,half_width_1000 (same measured groove contract as trace_groove).
execute_plan args: items [{tool,args}] (1–8 read-only geometry queries; no mutations or arbitrary code).
finish args: optional summary,status (resolved/falsified/ambiguous/insufficient_mesh/unobserved/budget_exhausted).
verify_hypothesis (legacy loop only): glyph_id, view_id (delivered frontal relief_local containing the slot), candidate_text, optional returned source_ids.
The model proposes only. The host may run a diagnostic when a bound template exists; no candidate changes observed text or authorizes repair.
finish args: optional summary."""
