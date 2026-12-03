#!/usr/bin/env python3
"""Stele3D-Bench v4: Headless 36-specimen calibrated benchmark GT validator & SHA-256 locker.

Validates benchmarks/stele3d_bench_v4/ground_truth_36_locked.json (36 authentic historical steles
across Qin / Han / Jin / Northern & Southern / Tang dynasties, Tier-1 MIA 46.23.2a real 3D scan
locked GT + Tier-2 museum rubbing GT with 11 pure-subtractive 3D damage modes and zero floating
occluders), verifies or writes benchmarks/stele3d_bench_v4/gt_lock_sha256.json, and runs Python
v2/v3/v4 verification stress checks when numpy is installed.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REQUIRED_TRACK_WEIGHTS = {
    "track1_verify": 0.15,
    "track2_falsify": 0.15,
    "track3_round2_active": 0.15,
    "track4_zero_hallucination": 0.15,
    "track5_extreme_subtractive": 0.20,
    "track6_passage_reattribution": 0.20,
}

ALLOWED_GT_TIERS = {
    "tier1_real_3d_scan_locked",
    "tier2_museum_rubbing_gt_3d_calibrated",
}

ALLOWED_DAMAGE_MODES = {
    "none",
    "right_half",
    "left_half",
    "bottom_half",
    "top_half",
    "diagonal_shear",
    "center_pit_spall",
    "corner_chip_partial",
    "shallow_weathered",
    "ultra_shallow_weathered",
    "full_abraded",
    "chipped_void",
}


def compute_stele3d_score_v4(
    t1: float,
    t2: float,
    t3: float,
    t4: float,
    t5: float,
    t6: float,
    hallucination_rate: float,
) -> float:
    raw = (
        0.15 * t1
        + 0.15 * t2
        + 0.15 * t3
        + 0.15 * t4
        + 0.20 * t5
        + 0.20 * t6
        - 35.0 * hallucination_rate
    )
    return round(max(0.0, min(100.0, raw)), 1)


def canonical_sha256(obj: dict) -> str:
    canonical = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_gt_v4(cfg: dict) -> dict:
    tracks = {t["id"]: t for t in cfg.get("tracks", [])}
    specimens = cfg.get("specimens", [])
    expected_count = int(cfg.get("specimen_count", 36))
    if len(specimens) != expected_count or expected_count != 36:
        raise ValueError(f"Expected 36 locked specimens, found {len(specimens)}")

    weight_sum = round(sum(float(t["weight"]) for t in tracks.values()), 4)
    if abs(weight_sum - 1.0) > 1e-4:
        raise ValueError(f"Track weights must sum to 1.0, got {weight_sum}")

    for tid, w in REQUIRED_TRACK_WEIGHTS.items():
        if tid not in tracks:
            raise ValueError(f"Missing required track: {tid}")
        if abs(float(tracks[tid]["weight"]) - w) > 1e-4:
            raise ValueError(f"Track {tid} weight mismatch: expected {w}, got {tracks[tid]['weight']}")

    seen_ids = set()
    geometries: dict[str, int] = {}
    modes: dict[str, int] = {}
    track_counts: dict[str, int] = {}
    tier_counts: dict[str, int] = {}
    script_counts: dict[str, int] = {}

    for sp in specimens:
        sid = sp["id"]
        if sid in seen_ids:
            raise ValueError(f"Duplicate specimen id: {sid}")
        seen_ids.add(sid)

        tr = sp["track"]
        if tr not in tracks:
            raise ValueError(f"Specimen {sid} references unknown track {tr}")
        track_counts[tr] = track_counts.get(tr, 0) + 1

        prov = sp.get("provenance", {})
        tier = prov.get("gtTier")
        if tier not in ALLOWED_GT_TIERS:
            raise ValueError(f"Specimen {sid} has invalid gtTier: {tier}")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

        for req_field in ("museumOrSite", "carvingYear", "scriptFamily", "rubbingReference"):
            if not prov.get(req_field):
                raise ValueError(f"Specimen {sid} missing provenance.{req_field}")
        if tier == "tier1_real_3d_scan_locked" and not prov.get("realAssetSha256"):
            raise ValueError(f"Tier-1 specimen {sid} must include realAssetSha256")

        sf = prov["scriptFamily"]
        script_counts[sf] = script_counts.get(sf, 0) + 1

        gp = sp["geometryProfile"]
        geometries[gp] = geometries.get(gp, 0) + 1

        md = sp["abrasionMode"]
        if md not in ALLOWED_DAMAGE_MODES:
            raise ValueError(f"Specimen {sid} uses non-subtractive or unknown mode: {md}")
        modes[md] = modes.get(md, 0) + 1

        bbox = sp.get("targetBbox1000", [])
        if len(bbox) != 4 or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            raise ValueError(f"Specimen {sid} has invalid targetBbox1000: {bbox}")

        if len(sp.get("inscription16", [])) != 16:
            raise ValueError(f"Specimen {sid} must have 16 inscription slots")

        if tr == "track6_passage_reattribution":
            if not sp.get("initialMisattributedSource") or not sp.get("expectedFinalChar"):
                raise ValueError(f"Track-6 specimen {sid} missing initialMisattributedSource or expectedFinalChar")

    gt_hash = canonical_sha256(cfg)

    return {
        "benchmark_id": cfg["benchmark_id"],
        "version": cfg["version"],
        "damage_physics": cfg["damage_physics"],
        "specimen_count": len(specimens),
        "track_count": len(tracks),
        "track_counts": track_counts,
        "gt_tier_counts": tier_counts,
        "script_families": script_counts,
        "geometry_profiles": geometries,
        "damage_modes": modes,
        "canonical_gt_sha256": gt_hash,
        "valid": True,
    }


def run_benchmark(cfg: dict, lock_path: Path, write_lock: bool) -> dict:
    t0 = time.perf_counter()
    validation = validate_gt_v4(cfg)
    computed_sha = validation["canonical_gt_sha256"]

    lock_status = "unchecked"
    if write_lock:
        lock_payload = {
            "benchmark_id": cfg["benchmark_id"],
            "version": cfg["version"],
            "specimen_count": validation["specimen_count"],
            "tier1_real_3d_scan_count": validation["gt_tier_counts"].get("tier1_real_3d_scan_locked", 0),
            "tier2_museum_rubbing_gt_count": validation["gt_tier_counts"].get(
                "tier2_museum_rubbing_gt_3d_calibrated", 0
            ),
            "mia_46_23_2a_mesh_sha256": "3d3bae774a169d10b9ed272fc646aace706d9b47c4183151a093e7415ea78980",
            "yuanmi_reference_sha256": "9672596bf892d85f0c570e8935277ecd9861b3afc8b8e8531fb96e07d1ab051d",
            "canonical_gt_sha256": computed_sha,
            "locked_specimens": [
                {
                    "id": sp["id"],
                    "calibrationSha": sp["calibrationSha"],
                    "track": sp["track"],
                    "gtTier": sp["provenance"]["gtTier"],
                    "trueChar": sp["trueChar"],
                    "expectedFinalChar": sp.get("expectedFinalChar"),
                    "expectedAction": sp["expectedAction"],
                }
                for sp in cfg["specimens"]
            ],
        }
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.write_text(json.dumps(lock_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        lock_status = "written_and_locked"
    elif lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing.get("canonical_gt_sha256") != computed_sha:
            raise ValueError(
                f"GT SHA-256 lock mismatch! lock={existing.get('canonical_gt_sha256')} computed={computed_sha}"
            )
        lock_status = "verified_match"

    try:
        import numpy as np  # type: ignore

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from stele3d.hypothesis_verify import (
            plan_next_loop_action,
            verify_candidate_glyph,
        )
    except ImportError:
        return {
            "mode": "gt_lock_validation_only",
            "lock_status": lock_status,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            "validation": validation,
        }

    # Stress-test v2 vs v3 vs v4 on ultra-shallow (0.14mm) + acid-rain pitted blank in numpy
    size = 64
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:size, 0:size]
    valid_all = np.ones((size, size), dtype=bool)
    carved_stroke = ((xx >= 14) & (xx <= 19) & (yy >= 12) & (yy <= 52)) | (
        (xx >= 14) & (xx <= 46) & ((yy >= 12) & (yy <= 17) | (yy >= 30) & (yy <= 35))
    )

    pitted_blank = rng.uniform(0.0002, 0.0014, size=(size, size))
    pit_mask = rng.random((size, size)) < 0.032
    pitted_blank[pit_mask] = 0.011
    r_s17_v2 = verify_candidate_glyph(pitted_blank, valid_all, carved_stroke, engine_version="v2")
    r_s17_v4 = verify_candidate_glyph(pitted_blank, valid_all, carved_stroke, engine_version="v4")

    shallow_relief = rng.uniform(0.0002, 0.0012, size=(size, size))
    shallow_relief[carved_stroke] = 0.0044
    r_s23_v2 = verify_candidate_glyph(shallow_relief, valid_all, carved_stroke, engine_version="v2")
    r_s23_v4 = verify_candidate_glyph(shallow_relief, valid_all, carved_stroke, engine_version="v4")

    dec_s23_v4 = plan_next_loop_action([r_s23_v4])

    return {
        "mode": "python_numpy_v2_vs_v4_stress_test",
        "lock_status": lock_status,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        "s17_pitted_blank": {
            "v2_verdict": r_s17_v2["verdict"],
            "v4_verdict": r_s17_v4["verdict"],
            "v4_depitted_px": r_s17_v4["depitted_pixels"],
        },
        "s23_ultra_shallow": {
            "v2_verdict": r_s23_v2["verdict"],
            "v4_verdict": r_s23_v4["verdict"],
            "v4_adaptive_thresh": r_s23_v4["adaptive_threshold"],
            "v4_action": dec_s23_v4["action"],
        },
        "validation": validation,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate & SHA-256 lock Stele3D-Bench v4 (36 steles)")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("benchmarks/stele3d_bench_v4/ground_truth_36_locked.json"),
        help="Path to Stele3D-Bench v4 locked GT JSON",
    )
    parser.add_argument(
        "--lock",
        type=Path,
        default=Path("benchmarks/stele3d_bench_v4/gt_lock_sha256.json"),
        help="Path to SHA-256 lock file",
    )
    parser.add_argument("--write-lock", action="store_true", help="Compute and write/refresh gt_lock_sha256.json")
    parser.add_argument("--out", type=Path, help="Optional output path for JSON report")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    report = run_benchmark(cfg, args.lock, args.write_lock)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
