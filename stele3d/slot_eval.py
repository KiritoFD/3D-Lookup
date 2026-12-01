"""Read-only reference scoring; reference text never enters the survey."""
import math
import unicodedata

from .geometry import bbox1000

SCHEMA="stele3d-slot-reference-v1"


def _char(value):
    if not isinstance(value,str) or len(unicodedata.normalize("NFC",value))!=1:
        raise ValueError("Expected one reference or observed character")
    return unicodedata.normalize("NFC",value)


def _iou(a,b):
    x0,y0,x1,y1=a; u0,v0,u1,v1=b
    i=max(0,min(x1,u1)-max(x0,u0))*max(0,min(y1,v1)-max(y0,v0))
    return i/((x1-x0)*(y1-y0)+(u1-u0)*(v1-v0)-i)


def score(reference,glyphs,*,mesh_sha256,raw_sha256,view_id):
    if reference.get("schema")!=SCHEMA:
        raise ValueError("Unexpected slot reference schema")
    if reference.get("mesh_sha256")!=mesh_sha256 or reference.get("view_raw_sha256")!=raw_sha256:
        raise ValueError("Slot reference belongs to a different mesh or ray grid")
    cells={}
    for slot in reference["slots"]:
        ident=slot["id"]
        if not isinstance(ident,str) or not ident or ident in cells:
            raise ValueError("Empty or duplicate reference slot ID")
        cell=slot["bbox_1000"]; bbox1000(cell)
        if any(_iou(cell,x["bbox_1000"])>0 for x in cells.values()):
            raise ValueError("Reference slots must be disjoint")
        cells[ident]={**slot,"text":_char(slot["text"])}
    if not cells:
        raise ValueError("No reference slots")
    assignments={key:[] for key in cells}
    outside=[]; observed=0; ids=set()
    for rank,g in enumerate(glyphs):
        gid=g["id"]
        if gid in ids or not g.get("evidence_ids") or g["evidence_ids"][0]!=view_id:
            raise ValueError("Duplicate glyph ID or glyph not grounded to the reference view")
        ids.add(gid)
        b=g["bbox_1000"]; bbox1000(b)
        value=None if g["observed_text"] is None else _char(g["observed_text"])
        observed+=value is not None
        x,y=(b[0]+b[2])/2,(b[1]+b[3])/2
        for k,s in cells.items():
            a,c,d,e=s["bbox_1000"]
            if a<=x<d and c<=y<e:
                # Prefer the geometrically best estimate for a slot, never "the right text."
                offset=math.hypot((x-(a+d)/2)/(d-a),(y-(c+e)/2)/(e-c))
                assignments[k].append((offset,rank,gid,value))
                break
        else:
            outside.append(gid)
    rows=[]; order=[]; duplicates=[]
    for key,ref in cells.items():
        options=sorted(assignments[key])
        match=options[0] if options else None
        duplicates.extend(o[2] for o in options[1:])
        if match is None:
            rows.append({"slot_id":key,"label":ref["text"],"status":"missed_slot"})
            continue
        _,rank,gid,value=match
        order.append(rank)
        status="unread_slot" if value is None else "exact" if value==ref["text"] else "wrong_character"
        rows.append({"slot_id":key,"label":ref["text"],"glyph_id":gid,"observed":value,"status":status})
    n=len(rows); matches=len(order)
    exact=sum(r["status"]=="exact" for r in rows)
    wrong=sum(r["status"]=="wrong_character" for r in rows)
    pairs=matches*(matches-1)//2
    correct_pairs=sum(a<b for i,a in enumerate(order) for b in order[i+1:])
    return {"schema":"stele3d-slot-score-v1","reference_slots":n,"reported_slots":len(glyphs),
            "localized_slots":matches,"localization_recall":matches/n,
            "localization_precision":matches/len(glyphs) if glyphs else None,
            "exact_characters":exact,"wrong_characters_in_matched_slots":wrong,
            "unread_localized_slots":matches-exact-wrong,"missed_slots":n-matches,
            "nonnull_predictions":observed,"character_precision":exact/observed if observed else None,
            "character_recall":exact/n,"matched_read_coverage":(exact+wrong)/n,
            "reading_order_correct_pairs":correct_pairs,"reading_order_pairs":pairs,
            "reading_order_accuracy":correct_pairs/pairs if pairs else None,
            "outside_glyph_ids":outside,"duplicate_glyph_ids":duplicates,"rows":rows}


def reference_grid(report,view_id):
    """Keep location in the parent grid when a known bounded zoom only rereads its text."""
    views={v["id"]:v for v in report["evidence"]}
    out=[]
    for g in report["glyphs"]:
        if g.get("coverage_view_id")!=view_id:
            continue
        source=g["evidence_ids"][0]
        if source==view_id:
            out.append(g)
            continue
        ev=views[source]
        if (ev.get("provenance")!="native_texture_slot" or ev.get("parent_view_id")!=view_id
            or ev.get("slot_id")!=g["id"] or g.get("layout_bbox_1000") is None):
            raise ValueError("Cannot score this non-reference view or changed slot")
        # The fixed original alias is only used for evaluation; the survey retains native child evidence.
        out.append({**g,"bbox_1000":g["layout_bbox_1000"],"evidence_ids":[view_id]})
    return out
