"""Write one auditable result index after the equal-budget arms finish."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from contracts import dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data_contract = json.loads((args.data / "data_contract.json").read_text())
    rows = json.loads((args.data / "aligned_manifest.json").read_text())
    work_splits = defaultdict(set)
    for row in rows:
        if row["source_work"]:
            work_splits[row["source_work"]].add(row["split"])
    arms = {}
    for name in ("A0", "A1", "A2", "A3", "A4"):
        metrics_path = args.run / "m2" / name / "test_metrics_last.json"
        selected_metrics_path = metrics_path if metrics_path.exists() else args.run / "m2" / name / "test_metrics.json"
        completion_path = args.run / "m2" / name / "completion.json"
        if selected_metrics_path.exists():
            arms[name] = {"metrics": json.loads(selected_metrics_path.read_text()),
                          "selection_metrics": json.loads((args.run / "m2" / name / "test_metrics.json").read_text()) if metrics_path.exists() else None,
                          "completion": json.loads(completion_path.read_text()) if completion_path.exists() else None}
    calibration_path = args.run / "vlm_calibration_v2.json"
    calibration = json.loads(calibration_path.read_text()) if calibration_path.exists() else None
    m3_path = args.run / "m3_gray_test.json"
    m3 = json.loads(m3_path.read_text()) if m3_path.exists() else None
    synthetic_pass = all(
        row["metrics"]["by_kind"].get("stone", {}).get("mean", {}).get("remove_precision", 0) >= 0.95
        for row in arms.values()) if arms else False
    decision = "pass_provisional" if calibration and calibration["high_confidence_gate"] and synthetic_pass else "fail"
    report = {"status": "complete" if len(arms) >= 3 else "partial", "decision": decision,
              "data_contract": data_contract, "source_work_overlap": sum(len(value) > 1 for value in work_splits.values()),
              "source_work_count": len(work_splits), "vlm_calibration": calibration, "m3_gray": m3,
              "arms": arms, "real_pseudo_images": 0 if calibration and not calibration["high_confidence_gate"] else None,
              "boundary": "Synthetic test metrics are paired-degradation accuracy; no true real-scan restoration accuracy is claimed."}
    dump(args.output, report)


if __name__ == "__main__":
    main()
