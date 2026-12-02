#!/usr/bin/env python3
"""Stele3D-Bench v3: Headless 24-specimen calibrated benchmark runner & validator.

Validates benchmarks/stele3d_bench_v3/dataset_24_calibrated.json (24 historical steles,
11 pure-subtractive damage modes, zero floating occluders) and runs deterministic Python
v2 vs v3 hypothesis_verify comparison checks when numpy is installed.
"""

import argparse
import json
import sys
import time
from pathlib import Path


def compute_stele3d_score_v3(
    t1: float,
    t2: float,
    t3: float,
    t4: float,
    t5: float,
    hallucination_rate: float,
) -> float:
    raw = 0.20 * t1 + 0.20 * t2 + 0.15 * t3 + 0.20 * t4 + 0.25 * t5 - 35.0 * hallucination_rate
    return round(max(0.0, min(100.0, raw)), 1)


def validate_calibrated_dataset_v3(cfg: dict) -> dict:
    tracks = {t["id"]: t for t in cfg.get("tracks", [])}
    specimens = cfg.get("specimens_summary", [])
    expected_count = int(cfg.get("specimen_count", 24))
    if len(specimens) != expected_count or expected_count != 24:
        raise ValueError(f"Expected 24 calibrated specimens, found {len(specimens)}")

    weight_sum = round(sum(float(t["weight"]) for t in tracks.values()), 4)
    if abs(weight_sum - 1.0) > 1e-3:
        raise ValueError(f"Track weights must sum to 1.0, got {weight_sum}")

    seen_ids = set()
    geometries = {}
    modes = {}
    track_counts = {}

    for sp in specimens:
        sid = sp["id"]
        if sid in seen_ids:
            raise ValueError(f"Duplicate specimen id: {sid}")
        seen_ids.add(sid)
        tr = sp["track"]
        if tr not in tracks:
            raise ValueError(f"Specimen {sid} references unknown track {tr}")
        track_counts[tr] = track_counts.get(tr, 0) + 1
        gp = sp["geometry"]
        geometries[gp] = geometries.get(gp, 0) + 1
        md = sp["mode"]
        modes[md] = modes.get(md, 0) + 1

    return {
        "benchmark_id": cfg["benchmark_id"],
        "version": cfg["version"],
        "damage_physics": cfg["damage_physics"],
        "specimen_count": len(specimens),
        "track_count": len(tracks),
        "track_counts": track_counts,
        "geometry_profiles": geometries,
        "damage_modes": modes,
        "v3_upgrades_count": len(cfg.get("v3_algorithm_upgrades", [])),
        "valid": True,
    }


def run_benchmark(cfg: dict) -> dict:
    t0 = time.perf_counter()
    validation = validate_calibrated_dataset_v3(cfg)
    try:
        import numpy as np  # type: ignore

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from stele3d.hypothesis_verify import (
            plan_next_loop_action,
            verify_candidate_glyph,
        )
    except ImportError:
        return {
            "mode": "calibration_validation_only",
            "reason": "numpy is not installed in this Python runtime; full 24-specimen live v2 vs v3 3D heightfield execution runs directly in the browser Stele3D-Bench v3 UI.",
            "validation": validation,
        }

    # Stress-test v2 vs v3 on ultra-shallow (0.14mm) + acid-rain pitted blank in numpy
    size = 64
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:size, 0:size]
    valid_all = np.ones((size, size), dtype=bool)
    carved_stroke = ((xx >= 14) & (xx <= 19) & (yy >= 12) & (yy <= 52)) | (
        (xx >= 14) & (xx <= 46) & ((yy >= 12) & (yy <= 17) | (yy >= 30) & (yy <= 35))
    )

    # Case A: Pitted blank (S17) - isolated 1px acid-rain pits, zero real carving
    pitted_blank = rng.uniform(0.0002, 0.0014, size=(size, size))
    pit_mask = rng.random((size, size)) < 0.032
    pitted_blank[pit_mask] = 0.011
    r_s17_v2 = verify_candidate_glyph(pitted_blank, valid_all, carved_stroke, engine_version="v2")
    r_s17_v3 = verify_candidate_glyph(pitted_blank, valid_all, carved_stroke, engine_version="v3")

    # Case B: Ultra-shallow 0.14mm carving (S23)
    shallow_relief = rng.uniform(0.0002, 0.0012, size=(size, size))
    shallow_relief[carved_stroke] = 0.0044
    r_s23_v2 = verify_candidate_glyph(shallow_relief, valid_all, carved_stroke, engine_version="v2")
    r_s23_v3 = verify_candidate_glyph(shallow_relief, valid_all, carved_stroke, engine_version="v3")

    dec_s23_v3 = plan_next_loop_action([r_s23_v3])

    return {
        "mode": "python_numpy_v2_vs_v3_stress_test",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        "s17_pitted_blank": {
            "v2_verdict": r_s17_v2["verdict"],
            "v3_verdict": r_s17_v3["verdict"],
            "v3_depitted_px": r_s17_v3["depitted_pixels"],
        },
        "s23_ultra_shallow": {
            "v2_verdict": r_s23_v2["verdict"],
            "v3_verdict": r_s23_v3["verdict"],
            "v3_adaptive_thresh": r_s23_v3["adaptive_threshold"],
            "v3_action": dec_s23_v3["action"],
        },
        "validation": validation,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stele3D-Bench v3 24-specimen calibrated suite")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("benchmarks/stele3d_bench_v3/dataset_24_calibrated.json"),
        help="Path to Stele3D-Bench v3 dataset JSON",
    )
    parser.add_argument("--out", type=Path, help="Optional output path for JSON report")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    report = run_benchmark(cfg)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
