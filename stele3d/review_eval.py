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


def evaluate_review(reference,draft,decisions,*,mesh_sha256,raw_sha256,view_id):
    args=dict(mesh_sha256=mesh_sha256,raw_sha256=raw_sha256,view_id=view_id)
    before=score(reference,draft,**args)
    after=score(reference,_rewrite(draft,decisions),**args)
    transitions=Counter()
    for a,b in zip(before["rows"],after["rows"],strict=True):
        if a["slot_id"]!=b["slot_id"] or a.get("glyph_id")!=b.get("glyph_id"):
            raise ValueError("Verifier moved the slot instead of revising reading")
        transitions[a["status"]+" -> "+b["status"]]+=1
    initial_count=before["nonnull_predictions"]
    at_coverage=after["nonnull_predictions"]
    if at_coverage>initial_count:
        raise ValueError("Review cannot add readings for empty slots")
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
            "uniform_retention_at_same_count_expected_exact":
                before["exact_characters"]*at_coverage/initial_count if initial_count else None,
            "uniform_retention_at_same_count_expected_errors":
                (initial_count-before["exact_characters"])*at_coverage/initial_count if initial_count else None}
