"""Summarize measured arm results. Missing trials never count as passes."""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from .common import ROOT, dump, read


def safety(reference, current, tolerance=0.05):
    ratios = {}
    for suite in ("iid", "cross_operator"):
        for metric in ("mae", "normal_deg"):
            before = reference[suite][metric]
            after = current[suite][metric]
            if not np.isfinite([before, after]).all() or before <= 0:
                raise ValueError("invalid anchor")
            ratios[f"{suite}.{metric}"] = after / before - 1
    return {"stable": max(ratios.values()) <= tolerance, "relative": ratios}


def compare(cfg, split="val"):
    summaries = {}
    folders = {}
    table = []
    for arm, spec in cfg["arms"].items():
        folder = ROOT / spec["stage"] / arm
        path = folder / split / "metrics.json"
        if not path.exists():
            continue
        entry = read(path)
        if entry["manifest"] != read(ROOT / f"manifests/{split}.json")["manifest"]:
            raise ValueError("incompatible validation manifests")
        summaries[arm] = entry["results"]
        folders[arm] = folder
        for suite, stats in entry["results"].items():
            table.append({"arm": arm, "suite": suite, **stats})
    out = ROOT / "final"
    out.mkdir(parents=True, exist_ok=True)
    if table:
        columns = list(dict.fromkeys(k for row in table for k in row))
        with (out / f"comparison_{split}.csv").open(
            "w", encoding="utf8", newline=""
        ) as f:
            writer = csv.DictWriter(f, columns)
            writer.writeheader()
            writer.writerows(table)
    report = {
        "available": list(summaries),
        "missing": sorted(set(cfg["arms"]) - set(summaries)),
        "gates": {},
        "selected": None,
    }
    for current, reference in (
        ("A3", "A0"),
        ("A4", "A3-cont"),
        ("A5", "A4-cont"),
        ("A6-s", "A4"),
        ("A6-r", "A6-s"),
    ):
        if current not in summaries or reference not in summaries:
            continue
        result = safety(summaries[reference], summaries[current])
        result["reference"] = reference
        result["action"] = "review" if result["stable"] else "rollback"
        if current == "A3":
            result["cross_operator_gain"] = (
                min(
                    v
                    for k, v in result["relative"].items()
                    if k.startswith("cross_operator")
                )
                <= -0.1
            )
        if current in ("A4", "A5"):
            a, b = [read(folders[k] / "stage.json") for k in (current, reference)]
            same = (
                read(folders[current] / "fork.json")["hash"]
                == read(folders[reference] / "fork.json")["hash"]
            )
            result["matched"] = same and a["completed"] == b["completed"]
            if not result["matched"] or (current == "A4" and not a["calibrated"]):
                result["action"] = "no_comparison"
        if current in ("A5", "A6-r"):
            real = []
            for k in (reference, current):
                rows = read(folders[k] / split / "real.json")
                real.append({r["id"]: r["obs_error"] for r in rows})
            if real[0].keys() != real[1].keys():
                raise ValueError("different real crops")
            result["observation_gain"] = float(
                np.mean(list(real[0].values())) - np.mean(list(real[1].values()))
            )
            if result["observation_gain"] <= 0:
                result["action"] = "rollback"
        if current.startswith("A6"):
            ambiguity = summaries[current]["ambiguity"]
            result["heads_used"] = sum(x > 0.05 for x in ambiguity["usage"])
            result["oracle_gain"] = (
                ambiguity["oracle"] < summaries[reference]["ambiguity"]["top1"]
            )
            if result["heads_used"] < 3 or not result["oracle_gain"]:
                result["action"] = "retain_B0"
        report["gates"][current] = result
    dump(out / f"gates_{split}.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=("val", "test"))
    args = parser.parse_args()
    print(
        compare(
            yaml.safe_load(Path("configs/v61_single4090.yaml").read_text()), args.split
        )
    )
