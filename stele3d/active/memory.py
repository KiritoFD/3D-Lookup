"""Compact scene memory projected from the authoritative SQLite state."""
from __future__ import annotations


class SceneMemory:
    def __init__(self, survey):
        self.survey = survey

    def sync(self):
        state = self.survey.state
        regions = {}
        for rid, region in state["regions"].items():
            regions[rid] = {
                "id": rid, "panel": region["panel"], "world_bbox": region["rect"],
                "status": region["status"], "required": region["required"],
                "parent_region": region.get("parent_region"),
                "evidence_ids": [vid for vid, view in state["views"].items() if view.get("region_id") == rid],
            }
        evidence = {
            vid: {
                "panel": view["panel"], "modes": list(view["images"]),
                "unit": view["unit"], "raw_sha256": view["raw_sha256"],
                "image_sha256": view["image_sha256"], "aligned": view["aligned"],
                "delivery_status": view.get("delivery_status", "model_delivered"),
            }
            for vid, view in state["views"].items()
        }
        state["scene_memory"] = {
            "schema": "active-mesh-scene-memory-v1",
            "asset": {"mesh_sha256": self.survey.mesh.hash, "unit": self.survey.mesh.unit},
            "surfaces": {panel: {"frame": frame.tolist()} for panel, frame in self.survey.mesh.frames.items()},
            "regions": regions,
            "glyphs": state["glyphs"],
            "damage": state.get("damage", {}),
            "hypotheses": state.get("hypotheses", {}),
            "verifications": state.get("verifications", {}),
            "evidence": evidence,
        }
        return state["scene_memory"]

    def compact(self):
        memory = self.survey.state.get("scene_memory") or self.sync()
        return {
            "schema": memory["schema"], "asset": memory["asset"],
            "counts": {
                "regions": len(memory["regions"]), "glyphs": len(memory["glyphs"]),
                "damage": len(memory["damage"]), "hypotheses": len(memory["hypotheses"]),
                "evidence": len(memory["evidence"]),
            },
            "unresolved_regions": [rid for rid, row in memory["regions"].items() if row["status"] in {"unseen", "unresolved"}],
            "glyphs": [
                {"glyph_id": gid, "region_id": row["region_id"], "panel": row["panel"],
                 "observed_text": row["observed_text"], "bbox_1000": row["bbox_1000"],
                 "confidence_class": row["confidence_class"]}
                for gid, row in list(memory["glyphs"].items())[-24:]
            ],
            "damage": [
                {"damage_id": did, "damage_status": row["damage_status"], "panel": row["panel"],
                 "polygon_1000": row["polygon_1000"]}
                for did, row in list(memory["damage"].items())[-8:]
            ],
            "open_hypotheses": [row for row in memory["hypotheses"].values() if row["status"] == "open"],
            "retrieved_sources": [
                {"id": row["id"], "title": row.get("title", ""), "edition": row["edition"], "url": row["url"]}
                for row in self.survey.state.get("docs", {}).values()
            ],
            "recent_evidence": list(memory["evidence"].items())[-8:],
        }
