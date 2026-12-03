"""Analytic read-only comparison; use the production Python scorer, not a scanner."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from stele3d.hypothesis_verify import (
    partition_slot_zones, plan_next_loop_action, verify_candidate_glyph,
)


def fixed_difference_probe(z, hit, a, b, threshold):
    """Prototype only: no registration, full coverage required on the fixed difference."""
    a_only, b_only = a & ~b, b & ~a
    diff = a_only | b_only
    if not a_only.any() or not b_only.any():
        return {"status": "no_two_sided_candidate_difference"}
    valid = hit & np.isfinite(z)
    observed = int((valid & diff).sum())
    expected = int(diff.sum())
    if observed != expected:
        return {"status": "incomplete_difference_support",
                "difference_observed": observed, "difference_expected": expected}
    zones = partition_slot_zones(z, valid, abraded_mask=np.zeros(z.shape, dtype=bool),
                                stroke_threshold=threshold, positive_depth=True)
    hits = zones["intact_carved"]
    a_frac, b_frac = (int((hits & m).sum())/int(m.sum()) for m in (a_only,b_only))
    return {"status": "analytic_difference_readout",
            "a_only_hits_fraction": a_frac, "b_only_hits_fraction": b_frac,
            "contrast_a_minus_b": a_frac-b_frac,
            "difference_observed": observed, "difference_expected": expected,
            "residue_outside_both": int((hits & ~(a | b)).sum())}


def report():
    plain = np.zeros((48,48))
    a = plain.astype(bool)
    a[8:24,8:12] = True
    b = np.roll(a,10,axis=1)
    plain[a] = .30
    extra = plain.copy()
    extra[8:24,28:36] = .16
    assert plain[a | b].tobytes() == extra[a | b].tobytes()
    all_hit = np.ones_like(a)
    missing = all_hit.copy()
    missing[8:24,8:10] = False
    measurements = {}
    for label,z,t in (("base",plain,.15),("extra_patch",extra,.15),("threshold_sweep",extra,.20)):
        candidates = {}
        for candidate,template in (("a",a),("b",b)):
            result = verify_candidate_glyph(
                z, all_hit, template, abraded_mask=np.zeros_like(a), registration_radius=1,
                scales=(1.,), tolerance_px=1, stroke_threshold=t, positive_depth=True)
            candidates[candidate] = {**result, "legacy_assist_action": plan_next_loop_action([result])["action"]}
        measurements[label] = {"threshold_mm":t,"candidates":candidates,
                               "separate_difference_probe":fixed_difference_probe(z,all_hit,a,b,t)}
    return {"scope":"analytic thresholded depth, not real scan evidence or OCR",
            "local_candidate_bytes_unchanged":True,"runs":measurements,
            "missing_difference_control":fixed_difference_probe(extra,missing,a,b,.15)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.parse_args().out.write_text(json.dumps(report(),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
