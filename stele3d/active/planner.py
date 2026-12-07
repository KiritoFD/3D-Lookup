"""Explainable information-gain heuristics; the model still chooses the action."""
from __future__ import annotations

import json

RESOLUTIONS = (384, 512, 768)
MODE_SETS = (("neutral", "relief_local"), ("raking_light", "rubbing"), ("height", "validity"))


def _observed(state):
    rows = []
    for vid, view in state["views"].items():
        if not view.get("region_id"):
            continue
        rows.append({
            "view_id": vid, "region_id": view["region_id"],
            "modes": tuple(sorted(view["images"])),
            "resolution": max(view["camera"]["width"], view["camera"]["height"]),
        })
    return rows


def _next_view_plan(observed, region_id):
    used = {(row["modes"], row["resolution"]) for row in observed if row["region_id"] == region_id}
    for modes in MODE_SETS:
        for resolution in RESOLUTIONS:
            if (tuple(sorted(modes)), resolution) not in used:
                return {"modes": list(modes), "resolution": resolution}
    return None


def suggest(survey):
    state = survey.state
    observed = _observed(state)
    actions = []
    empty_hits = {row.get("query") for row in state.get("retrievals", []) if not row.get("doc_ids")}

    def add(tool, args, reason, gain, cost):
        actions.append({"tool": tool, "args": args, "reason": reason,
                        "expected_information_gain": gain, "relative_cost": cost})

    for review in state.get("reviews", {}).values():
        if review["status"] == "open":
            plan = _next_view_plan(observed, review["id"]) or {"modes": ["relief_local"], "resolution": 768}
            add("inspect", {"region_id": review["id"], **plan},
                "open review needs new discriminating evidence", 0.95, 0.8)

    for hypothesis in state.get("hypotheses", {}).values():
        if hypothesis["status"] != "open":
            continue
        glyphs = [g for g in state["glyphs"].values() if g["region_id"] == hypothesis["region_id"]]
        cited = [sid for row in state.get("docs", {}).values() for sid in [row["id"]]]
        if survey.corpus and not cited:
            query = "".join(hypothesis["candidate_texts"])[:40]
            reason = "look up the candidate characters in the approved corpus before scoring"
            if query in empty_hits:
                alternative = next((c for c in hypothesis["candidate_texts"]
                                    if c and c != query and c not in empty_hits), None)
                registered = next((g["observed_text"] for g in glyphs if g["observed_text"]), None)
                if alternative:
                    query, reason = alternative, "the corpus lookup for this candidate came up empty; try a different candidate character"
                elif registered and registered[:40] not in empty_hits:
                    query, reason = registered[:40], "the corpus lookup came up empty; query the registered observed text instead"
                else:
                    query = None
            if query:
                add("search_text", {"query": query, "top_k": 4}, reason, 0.95, 0.2)
        if not glyphs:
            continue
        glyph = glyphs[-1]
        views = [vid for vid in glyph["evidence_ids"] if state["views"][vid]["aligned"]]
        if views:
            args = {"glyph_id": glyph["id"], "view_id": views[-1],
                    "candidate_text": hypothesis["candidate_texts"][0]}
            if cited:
                args["source_ids"] = cited[:4]
            add("verify_hypothesis", args,
                "score a candidate against surviving native relief, citing returned sources", 0.9, 0.35)

    for region in state["regions"].values():
        if not region["required"]:
            continue
        views = [row for row in observed if row["region_id"] == region["id"]]
        if region["status"] == "unseen" and views:
            best = max(views, key=lambda row: row["resolution"])
            add("register_findings", {"region_id": region["id"], "view_id": best["view_id"],
                                      "status": "unresolved"},
                "region already observed; classify it instead of re-rendering", 0.85, 0.05)
            continue
        if region["status"] != "unseen":
            continue
        plan = _next_view_plan(observed, region["id"]) or {"modes": ["neutral", "relief_local"], "resolution": 512}
        add("inspect", {"region_id": region["id"], **plan},
            "required region has no observation yet", 0.8, 0.55)
        break

    for glyph in state["glyphs"].values():
        if glyph["observed_text"] is not None:
            continue
        views = [state["views"][vid] for vid in glyph["evidence_ids"]]
        best = max((max(v["camera"]["width"], v["camera"]["height"]) for v in views), default=0)
        if best < 512:
            plan = _next_view_plan(observed, glyph["region_id"]) or {"modes": ["relief_local", "rubbing"], "resolution": 768}
            add("inspect", {"region_id": glyph["region_id"], **plan},
                "unread glyph lacks a detailed native observation", 0.85, 0.7)
        else:
            add("query_surface", {"region_id": glyph["region_id"]},
                "unread glyph has visual evidence; inspect native surface structure", 0.6, 0.25)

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
        if not any(h["status"] == "open" for h in state.get("hypotheses", {}).values()):
            add("finish", {"status": "resolved", "summary": "所需区域已调查，未解决项保留。"},
                "no pending region or open hypothesis remains", 0.0, 0.0)

    priority = {"finish": 0, "verify_hypothesis": 1, "register_findings": 2, "inspect": 3,
                "query_surface": 4, "measure_relief": 5, "query_region": 6, "query_topology": 7,
                "query_visibility": 8}
    unique, seen = [], set()
    for action in sorted(actions, key=lambda row: (priority.get(row["tool"], 9),
                                                  -row["expected_information_gain"], row["relative_cost"])):
        key = (action["tool"], json.dumps(action["args"], ensure_ascii=False, sort_keys=True))
        if key not in seen:
            seen.add(key)
            unique.append(action)
    return unique[:8]
