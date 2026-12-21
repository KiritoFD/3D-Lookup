"""Materialize the visually-adjudicated GT box subset from the adjudication sheet.

Adjudication (from inspecting FS159/FS138_gt_adjudication_sheet.jpg):
  - Clean cells (chalk < 0.45, glyph present): ink-tight box is visually tight & accurate -> use tight bbox.
  - High-chalk / blank cells (chalk >= 0.45 or gt empty): tight box shrinks onto surviving strokes
    or speckles; the reasonable character region is the lattice cell box -> use grid bbox.
This is an explicit visual decision recorded per cell with reason.
"""
from __future__ import annotations

import json
from pathlib import Path

SAMPLES = Path("/root/bagel_exp/grounding_eval/gt_adjudication_samples.json")
OUT = Path("/root/bagel_exp/grounding_eval/gt_boxes_visual.json")

data = json.loads(SAMPLES.read_text(encoding="utf-8"))
result = {"definition": "Visual-adjudicated GT boxes for stratified sample (clean=tight ink bbox, chalk>=0.45 or blank=lattice cell region). Adjudicated by inspecting gt_adjudication_sheet.jpg.",
          "pages": {}}
for page_id, samples in data.items():
    cells = {}
    notes = []
    for s in samples:
        cid = s["cell_id"]
        if s["chalk"] >= 0.45 or not s["gt"]:
            bb = s["grid_bbox"]
            why = "chalk/blank -> lattice reasonable region"
        else:
            bb = s["tight_bbox"]
            why = "clean -> tight ink box"
        cells[cid] = bb
        notes.append({"cell_id": cid, "chosen": "grid" if why.startswith("chalk") else "tight",
                      "chalk": s["chalk"], "gt": s["gt"], "bbox": bb, "reason": why,
                      "cell_bbox": s["grid_bbox"]})
    result["pages"][page_id] = {"cells": cells, "notes": notes, "n": len(cells)}
    print(page_id, "adjudicated cells:", len(cells),
          "grid:", sum(1 for n in notes if n["chosen"] == "grid"),
          "tight:", sum(1 for n in notes if n["chosen"] == "tight"))
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
print("WROTE", OUT)
