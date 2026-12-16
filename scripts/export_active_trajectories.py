#!/usr/bin/env python3
"""Export recorded active-agent runs into the React demo's typed data module.

Run this on the host that owns the runs (the 3090), then rebuild the standalone
demo there. Images are downscaled and embedded so the single-file build stays
self-contained.
"""
import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

HEADER = '''// Generated from recorded runs by scripts/export_active_trajectories.py - do not edit by hand.
export interface ActiveTrajectoryImage { src: string; caption: string }
export interface ActiveTrajectoryStep {
  step: number; actor: string; tool: string | null; args: unknown; purpose?: string | null;
  result: unknown; latency?: number | null; images: ActiveTrajectoryImage[];
  reasoning?: string | null;
  focus?: { kind?: string; question?: string; glyph_id?: string; region_id?: string; panel?: string; options?: string[]; [key: string]: unknown } | null;
  loop_state?: {
    n_pending?: number; n_glyphs?: number; n_unread_glyphs?: number;
    n_hypotheses?: number; n_verifications?: number; n_retrievals?: number;
    consecutive_errors?: number; repeat_count?: number; loop_hits?: number;
  } | null;
  usage?: {
    total_tokens?: number;
    prompt_tokens?: number;
    completion_tokens?: number;
    completion_tokens_details?: { reasoning_tokens?: number };
    [key: string]: unknown;
  };
}
export interface ActiveGlyph { glyph_id: string; observed_text: string | null; bbox_1000: number[]; confidence_class: string }
export interface ActiveTrajectoryStats {
  steps: number; images_sent: number; pixels_sent: number; elapsed_seconds: number;
  invalid_or_repeated: number; host_escalations?: number; loop_detected?: number;
  cached_queries?: number; geometry_queries?: number; usage?: Record<string, number>;
}
export interface ActiveSource {
  id: string; title: string; edition: string; url: string; snippet: string; retrieved_at?: string | null;
}
export interface ActiveRetrieval {
  step: number; query: string; top_k: number; doc_ids: string[]; provider: string;
  endpoint?: string | null; retrieved_at: string; grounding: string;
}
export interface ActiveTrajectory {
  id: string; name: string; model: string; scripted: boolean; goal: string | null;
  status: string; summary: string; stats: ActiveTrajectoryStats; glyphs: ActiveGlyph[];
  hypotheses: unknown[]; verifications: unknown[]; retrievals: ActiveRetrieval[];
  documents: ActiveSource[]; steps: ActiveTrajectoryStep[];
}
export const ACTIVE_TRAJECTORIES: ActiveTrajectory[] = '''


def encode(path, size, quality):
    with Image.open(path) as image:
        image.thumbnail((size, size))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--quality", type=int, default=60)
    args = parser.parse_args()

    trajectories = []
    for run in args.runs:
        doc = json.loads((run / "active_trajectory.json").read_text(encoding="utf-8"))
        survey = json.loads((run / "survey.json").read_text(encoding="utf-8"))
        views = {view["id"]: view for view in survey.get("evidence", [])}
        cache = {}
        steps = []
        for step in doc["steps"]:
            images = []
            for observation in step.get("observations", []):
                view_id, mode = observation.get("view_id"), observation.get("mode")
                if not view_id or not mode or mode == "proposal":
                    continue
                meta = views.get(view_id)
                if not meta or mode not in meta["images"]:
                    continue
                key = (view_id, mode)
                if key not in cache:
                    path = run / meta["images"][mode]
                    if not path.is_file():
                        continue
                    cache[key] = encode(path, args.size, args.quality)
                caption = "{} . {} . {:,}px".format(view_id, mode, observation.get("pixels", 0))
                images.append({"src": cache[key], "caption": caption})
            steps.append({
                "step": step["step"], "actor": step.get("actor", "model"), "tool": step.get("tool"),
                "args": step.get("args"), "purpose": step.get("purpose"), "result": step.get("result"),
                "latency": step.get("latency_seconds"), "images": images,
                "reasoning": step.get("reasoning"),
                "focus": step.get("focus"),
                "loop_state": step.get("loop_state"),
                "usage": step.get("usage"),
            })
        trajectories.append({
            "id": run.name, "name": run.name, "model": doc["model"], "scripted": doc["scripted"],
            "goal": doc.get("goal"), "status": doc["status"], "summary": doc.get("summary", ""),
            "stats": doc["stats"],
            "glyphs": [
                {"glyph_id": row["glyph_id"], "observed_text": row["observed_text"],
                 "bbox_1000": row["bbox_1000"], "confidence_class": row["confidence_class"]}
                for row in doc["scene_memory"]["glyphs"].values()
            ],
            "hypotheses": doc.get("hypotheses", []),
            "verifications": doc.get("verifications", []),
            "retrievals": doc.get("retrievals", []),
            "documents": doc.get("documents", []),
            "steps": steps,
        })
    args.out.write_text(HEADER + json.dumps(trajectories, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(args.out, args.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
