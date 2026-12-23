"""Compare with the already generated V3 corpus, independently of the new sampler."""

import json
from pathlib import Path

import numpy as np
import v3_reference as v3
from PIL import Image

from .common import ROOT, digest, dump


def main():
    if (
        digest(v3.__file__)
        != "afcb23bacd1660306b9a5a75e6a703cb0c076c153e5f938601c495e26bfc7263"
    ):
        raise ValueError("Use simulator_v3.py from 0552ab9 as v3_reference.py")
    src = Path("/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_32k")
    out = ROOT / "golden_fixtures"
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line)
        for line in (src / "index_train.jsonl").read_text().splitlines()
    ]
    chars = sorted({r["character"] for r in rows})
    psd = v3.load_or_build_psd()
    print("V3 charset", len(chars))
    checks = []
    for code in "ABCDE":
        row = next(r for r in rows if r["condition_scenario"] == code)
        sid = row["sample_id"]
        base = src / "samples/train" / sid
        sample = v3.generate_sample_v3(
            sid,
            row["character"],
            row["font"],
            "train",
            row["resolution"],
            row["seed"],
            psd,
            row["damage_bin"],
            code,
            chars,
            True,
            row["generator_params"]["stroke_weight_frac"],
        )
        ref = {
            "H0": np.load(base / "height_clean.npy"),
            "Hd": np.load(base / "height_damaged.npy"),
            "I": np.asarray(Image.open(base / "damaged.png")),
        }
        diffs = {
            k: float(np.abs(ref[k].astype("f4") - v).max())
            for k, v in zip(
                ref,
                [
                    sample["H_clean"],
                    sample["H_damaged"],
                    np.asarray(sample["files"]["damaged.png"]),
                ],
            )
        }
        target = out / (sid + ".npz")
        np.savez(target, **ref)
        checks.append(
            {"id": sid, "recipe": row, "max_error": diffs, "sha256": digest(target)}
        )
        print(sid, code, diffs)
    if any(max(e["max_error"].values()) > 0 for e in checks):
        raise ValueError("V3 reproduction mismatch")
    dump(
        out / "golden.json",
        {"v3_sha256": digest(v3.__file__), "chars": chars, "checks": checks},
    )


if __name__ == "__main__":
    main()
