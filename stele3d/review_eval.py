"""Offline verifier evaluation; review outputs may change text but never move a slot."""
from collections import Counter

from .slot_eval import score


def _rewrite(draft,decisions):
    by_id={row["id"]:row for row in draft}
    if not set(decisions)<=set(by_id):
        raise ValueError("Review addressed an absent draft glyph")
    new=[]
    for row in draft:
        rule=decisions.get(row["id"],{"action":"keep"})
        action=rule["action"]
        if row["id"] in decisions and row["observed_text"] is None:
            raise ValueError("This verifier trial only reviews nonempty initial readings")
        if action=="keep" and set(rule)=={"action"}:
            new.append(row)
        elif action=="withhold" and set(rule)=={"action"}:
            new.append({**row,"observed_text":None})
        elif action=="replace" and set(rule)=={"action","text"} and isinstance(rule["text"],str):
            new.append({**row,"observed_text":rule["text"]})
        else:
            raise ValueError("Invalid verifier outcome (geometry changes are not allowed)")
    return new


def evaluate_review(reference,draft,decisions,*,mesh_sha256,raw_sha256,view_id,eligible_ids):
    args=dict(mesh_sha256=mesh_sha256,raw_sha256=raw_sha256,view_id=view_id)
    eligible=set(eligible_ids)
    initial_chars={r["id"] for r in draft if r["observed_text"] is not None}
    if not eligible<=initial_chars or not set(decisions)<=eligible:
        raise ValueError("Review addressed a glyph outside the eligible paired set")
    before=score(reference,draft,**args)
    revised=_rewrite(draft,decisions)
    after=score(reference,revised,**args)
    transitions=Counter()
    for a,b in zip(before["rows"],after["rows"],strict=True):
        if a["slot_id"]!=b["slot_id"] or a.get("glyph_id")!=b.get("glyph_id"):
            raise ValueError("Verifier moved the slot instead of revising reading")
        transitions[a["status"]+" -> "+b["status"]]+=1
    initial_count=before["nonnull_predictions"]
    at_coverage=after["nonnull_predictions"]
    if at_coverage>initial_count:
        raise ValueError("Review cannot add readings for empty slots")
    eligible_exact=sum(r["status"]=="exact" and r["glyph_id"] in eligible for r in before["rows"])
    fixed_exact=before["exact_characters"]-eligible_exact
    fixed_reads=initial_count-len(eligible)
    retained=sum(r["id"] in eligible and r["observed_text"] is not None for r in revised)
    expected_exact=fixed_exact+(eligible_exact*retained/len(eligible) if eligible else 0)
    def arm(m):
        return {"exact":m["exact_characters"],"nonnull":m["nonnull_predictions"],
                "accepted_errors":m["nonnull_predictions"]-m["exact_characters"],
                "precision":m["character_precision"],"reference_slots":m["reference_slots"],
                "recall":m["character_recall"]}
    return {"initial":arm(before),"reviewed":arm(after),"transitions":dict(transitions),
            "wrong_corrected":transitions["wrong_character -> exact"],
            "wrong_withheld":transitions["wrong_character -> unread_slot"],
            "correct_overwritten":transitions["exact -> wrong_character"],
            "correct_withheld":transitions["exact -> unread_slot"],
            "eligible_nonempty":len(eligible),"eligible_retained":retained,"untouched_nonempty":fixed_reads,
            "uniform_retention_at_same_count_expected_exact":expected_exact,
            "uniform_retention_at_same_count_expected_errors":fixed_reads+retained-expected_exact}
