"""Merge independent agent v5 ledgers per cell into a multi-view evidence state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.stele_joint_eval.agent_v5_core import (
    _sim,
    finalize_ledger,
    update_visual_consensus,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="+", required=True, help="directories containing ledger.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--manual-gt", default="")
    ap.add_argument("--gate-mode", default="balanced")
    args = ap.parse_args()

    ledgers = []
    for v in args.views:
        p = Path(v) / "ledger.json"
        ledgers.append(json.loads(p.read_text(encoding="utf-8")))
    base_cells = ledgers[0]["cells"]
    by_view = []
    for li, led in enumerate(ledgers):
        by_view.append({c["cell_id"]: c for c in led["cells"]})
    merged_cells = []
    image_size = (ledgers[0].get("summary") or {}).get("grid", {}).get("image_size")
    for base in base_cells:
        cid = base["cell_id"]
        cell = dict(base)
        obs = []
        for li, view_map in enumerate(by_view):
            for o in view_map[cid].get("observations", []):
                o2 = dict(o)
                o2["view_group"] = f"v{li}"
                o2["view_id"] = f"v{li}_{o.get('view_id', '')}"
                obs.append(o2)
        cell["observations"] = obs
        # keep best alignment from views that mapped the cell
        chosen = None
        for view_map in by_view:
            al = view_map[cid].get("alignment")
            if al:
                chosen = dict(al)
                break
        cell["alignment"] = chosen
        # merge text hypotheses across views, dedupe
        hyps = []
        seen = set()
        for view_map in by_view:
            for h in view_map[cid].get("text_hypotheses", []):
                key = (h.get("character"), h.get("document_id"), h.get("document_offset"))
                if key not in seen:
                    seen.add(key)
                    hyps.append(h)
        cell["text_hypotheses"] = hyps
        merged_cells.append(cell)
    update_visual_consensus(merged_cells)
    ledger = finalize_ledger(merged_cells, gate_mode=args.gate_mode, image_size=image_size)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "merged_views": [str(v) for v in args.views],
        "cells": len(merged_cells),
        "gate_mode": args.gate_mode,
        "submit": ledger["submit_count"],
    }
    if args.manual_gt:
        gt = json.loads(Path(args.manual_gt).read_text(encoding="utf-8"))["cells"]
        gm = {c["cell_id"]: c for c in gt}
        slots = {s["cell_id"]: s for s in ledger["slots"]}
        subs = [(cid, slots[cid]) for cid in gm if cid in slots and slots[cid]["disposition"] == "submit"]
        ok = sum(1 for cid, s in subs if gm[cid]["damage"] and _sim(s.get("recovered_character")) == _sim(gm[cid]["char"]))
        summary["manual_eval"] = {
            "manual_gt_cells": len(gm),
            "manual_submitted": len(subs),
            "manual_submit_correct": ok,
            "manual_submit_precision": round(ok / max(1, len(subs)), 4) if subs else None,
            "manual_damage_coverage": round(ok / max(1, sum(g["damage"] for g in gm.values())), 4),
        }
    (out / "ledger.json").write_text(json.dumps({
        "cells": merged_cells,
        "slots": ledger["slots"],
        "summary": summary,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("merged", len(merged_cells), "cells ->", out, "|", json.dumps(summary.get("manual_eval", {}), ensure_ascii=False))


if __name__ == "__main__":
    main()
