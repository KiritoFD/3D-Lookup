"""CPU audit of complete, saved Phase 1 neighborhood blends on SSH 4094."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.stele_joint_eval.run_hirbench_stage3 import _trad_eq


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def audit(root, inputs, images, baseline):
    runs = {"S8": baseline, "S6": "qwen_q2_s6_full50", "S4": "qwen_q2_s4_full50"}
    summaries = {k: read(root / d / "summary.json") for k, d in runs.items()}
    pids = sorted(p.name for p in inputs.iterdir() if p.is_dir())
    if len(pids) != 50 or len({s["lora_sha256"] for s in summaries.values()}) != 1:
        raise ValueError("Expected 50 pages and a shared LoRA")
    stats = {k: {"pass1": 0, "final_retry": 0} for k in runs}
    groups = ("damaged", "severe", "intact", "all")
    paired = {k: {g: [] for g in groups} for k in runs}
    n_slots = outside = 0
    for pid in pids:
        original = gray(images / pid / "page.png")
        h, w = original.shape
        mask = np.zeros_like(original, dtype=bool)
        for slot in read(inputs / pid / "qwen_input/conditions.json"):
            x, y, u, v = slot["edit_bbox"]
            if not (0 <= x < u <= w and 0 <= y < v <= h):
                raise ValueError((pid, slot["cell_id"]))
            mask[y:v, x:u] = True
            n_slots += 1
        outside += int((~mask).sum())
        rows = {}
        for k, run in runs.items():
            for stage in stats[k]:
                path = root / run / stage / "pages" / pid
                result = gray(path / "nb_blend.png")
                if result.shape != original.shape:
                    raise ValueError((pid, k, stage, result.shape))
                stats[k][stage] += int(((original != result) & ~mask).sum())
            rows[k] = read(root / run / "final_retry/pages" / pid / "ocr.json")
        identity = [(r["id"], r["bbox"], r["gt"], r["grade"]) for r in rows["S8"]]
        for k, seq in rows.items():
            if [(r["id"], r["bbox"], r["gt"], r["grade"]) for r in seq] != identity:
                raise ValueError((pid, k, "OCR rows differ"))
        grades = np.array([r["grade"] for r in rows["S8"]])
        hits = {k: np.array([_trad_eq(r["nb_blend"], r["gt"]) for r in seq]) for k, seq in rows.items()}
        for g in groups:
            keep = (grades != "intact" if g == "damaged" else
                    np.ones(len(grades), dtype=bool) if g == "all" else grades == g)
            ref = hits["S8"][keep]
            for k in runs:
                a = hits[k][keep]
                paired[k][g].append([len(a), a.sum(), (a & ~ref).sum(), (~a & ref).sum()])
    if n_slots != 4852:
        raise ValueError(f"Expected 4852 slots, got {n_slots}")
    draws = np.random.default_rng(42).integers(0, len(pids), (2000, len(pids)))
    results = {}
    for k in runs:
        results[k] = {}
        for g in groups:
            arr = np.asarray(paired[k][g])
            n, correct, wins, losses = map(int, arr.sum(0))
            metric = summaries[k]["score_final"]["ocr"][g]
            if (n, correct) != (metric["n"], metric["nb_blend"]):
                raise ValueError((k, g, "official count mismatch"))
            sample = arr[draws].sum(1)
            delta = 100 * (sample[:, 2] - sample[:, 3]) / sample[:, 0]
            results[k][g] = dict(n=n, correct=correct, wins=wins, losses=losses,
                                 delta_pp=round(100 * (wins - losses) / n, 4),
                                 ci95_pp=np.percentile(delta, [2.5, 97.5]).round(4).tolist())
    return dict(runs=runs, pages=len(pids), slots=n_slots, outside_pixels=outside,
                changed_outside=stats, bootstrap_draws=2000, seed=42, final_vs_S8=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    base = Path("/root/bagel_exp")
    parser.add_argument("--root", type=Path, default=base / "ggl_exp/phase1_24h")
    parser.add_argument("--baseline", default="qwen_q0_full50")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.root, base / "ggl_exp/stage3_v5_zero_autohdr/inputs_O1_3D_Raking4",
                   base / "hsr50_bf16_1224/image_inputs", args.baseline)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
