"""Explainable information-gain heuristics; the model still chooses the action."""
from __future__ import annotations


def suggest(survey):
    state = survey.state
    actions = []

    def add(tool, args, reason, gain, cost):
        actions.append({"tool": tool, "args": args, "reason": reason,
                        "expected_information_gain": gain, "relative_cost": cost})

    for review in state.get("reviews", {}).values():
        if review["status"] == "open":
            add("inspect", {"region_id": review["id"], "resolution": 768,
                            "modes": ["relief_local", "raking_light"]},
                "open review needs new discriminating evidence", 0.95, 0.8)

    for hypothesis in state.get("hypotheses", {}).values():
        if hypothesis["status"] != "open":
            continue
        glyphs = [g for g in state["glyphs"].values() if g["region_id"] == hypothesis["region_id"]]
        if glyphs:
            glyph = glyphs[-1]
            views = [vid for vid in glyph["evidence_ids"] if state["views"][vid]["aligned"]]
            if views:
                add("verify_hypothesis", {"glyph_id": glyph["id"], "view_id": views[-1],
                                          "candidate_text": hypothesis["candidate_texts"][0]},
                    "score a candidate against surviving native relief", 0.9, 0.35)

    for glyph in state["glyphs"].values():
        if glyph["observed_text"] is not None:
            continue
        views = [state["views"][vid] for vid in glyph["evidence_ids"]]
        best = max((max(v["camera"]["width"], v["camera"]["height"]) for v in views), default=0)
        if best < 512:
            add("inspect", {"region_id": glyph["region_id"], "resolution": 768,
                            "modes": ["relief_local", "rubbing"]},
                "unread glyph lacks a detailed native observation", 0.85, 0.7)
        else:
            add("query_surface", {"region_id": glyph["region_id"]},
                "unread glyph has visual evidence; inspect native surface structure", 0.6, 0.25)

    for region in state["regions"].values():
        if region["required"] and region["status"] == "unseen":
            add("inspect", {"region_id": region["id"], "resolution": 512,
                            "modes": ["neutral", "relief_local"]},
                "required region has not been observed", 0.8, 0.55)
            break

    for damage in list(state.get("damage", {}).values())[-3:]:
        region_id = damage.get("region_id")
        if region_id is None:
            matches = [rid for rid, region in state["regions"].items()
                       if region["panel"] == damage["panel"] and region["rect"][0] <= damage["canonical_rect"][0]
                       and region["rect"][1] <= damage["canonical_rect"][1]
                       and region["rect"][2] >= damage["canonical_rect"][2]
                       and region["rect"][3] >= damage["canonical_rect"][3]]
            region_id = matches[0] if matches else next(iter(state["regions"]))
        add("measure_relief", {"region_id": region_id},
            "damage candidate needs quantitative relief and continuity", 0.65, 0.3)

    if not survey.pending() and not any(r["status"] == "open" for r in state.get("reviews", {}).values()):
        if not state.get("hypotheses") or not any(h["status"] == "open" for h in state["hypotheses"].values()):
            add("finish", {"status": "resolved", "summary": "所需区域已调查，未解决项保留。"},
                "no pending region or open hypothesis remains", 0.0, 0.0)

    priority = {"finish": 0, "verify_hypothesis": 1, "inspect": 2, "query_surface": 3,
                "measure_relief": 4, "query_region": 5, "query_topology": 6, "query_visibility": 7}
    unique = []
    seen = set()
    for action in sorted(actions, key=lambda row: (priority.get(row["tool"], 9), -row["expected_information_gain"], row["relative_cost"])):
        key = (action["tool"], json_key(action["args"]))
        if key not in seen:
            seen.add(key); unique.append(action)
    return unique[:8]


def json_key(value):
    import json
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
