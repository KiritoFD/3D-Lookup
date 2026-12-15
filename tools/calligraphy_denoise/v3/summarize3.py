"""Assemble the Round-3 evidence index (no metric is invented here)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from contracts import dump


def read_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    arms = {}
    for name in ("B0", "B1"):
        arms[name] = {"audit": read_json(run / f"{name.lower()}_test.json"),
                      "completion": read_json(run / name / "completion.json"),
                      "config": read_json(run / name / "config.json")}
    arms["B2_ranker"] = read_json(run / "ranker.metrics.json")
    for name in ("B0_5k", "B1_5k"):
        arms[name] = {"audit": read_json(run / f"{name.lower()}_test.json"),
                      "completion": read_json(run / name / "completion.json")}
    report = {
        "status": "complete" if arms.get("B0", {}).get("audit") and arms.get("B1", {}).get("audit") else "partial",
        "p0_audit": read_json(run / "p0_audit.json"),
        "arms": arms,
        "round2_reference": read_json(run / "summary.json"),
        "m3_gray": read_json(run / "m3_gray_test.json"),
        "vlm_calibration_round2": read_json(run / "vlm_calibration_v2.json"),
        "boundary": ("Synthetic paired-degradation metrics only. No real-scan restoration accuracy, "
                     "no clean7 modification, no DiT training."),
        "decision_options": ["keep_current_baseline", "advance_structural_local_restoration", "fix_candidate_generation"],
    }
    dump(args.output, report)


if __name__ == "__main__":
    main()
