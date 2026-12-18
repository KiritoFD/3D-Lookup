"""Run UniHIR full + local Phase-B AR on a real page from a VLM-agent ledger."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "UniHIR") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "UniHIR"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default=str(REPO_ROOT / "UniHIR" / "UniHIR"))
    parser.add_argument("--modes", nargs="+", default=["full", "local_phase_b"])
    parser.add_argument("--num-timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--residency", default="expert", choices=["expert", "legacy"])
    args = parser.parse_args()

    from external_understanding import run_external_ar
    from utils import UniHIRInferencer, invert_image, load_model

    src = Image.open(args.image).convert("RGB")
    internal = invert_image(src)
    slots = json.loads(Path(args.ledger).read_text(encoding="utf-8"))["slots"]

    model, tok, vae, vt, vtg, vitt, ntid = load_model(args.model_path, residency=args.residency)
    inf = UniHIRInferencer(model, vae, tok, vt, vtg, vitt, ntid)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"image": args.image, "ledger": args.ledger, "modes": {}}
    for mode in args.modes:
        t0 = time.time()
        print(f"[real-ar] mode={mode} start", flush=True)
        kwargs = {}
        if mode == "local_phase_b":
            kwargs = {"roi_size": 768, "context": 96, "latent_inpaint": True,
                      "output_dir": str(out / "local_phase_b_debug")}
        res = run_external_ar(
            inf, internal, slots, mode=mode,
            num_timesteps=args.num_timesteps, seed=args.seed, **kwargs,
        )
        repaired = invert_image(res["repaired_image"]).convert("RGB")
        if repaired.size != src.size:
            repaired = repaired.resize(src.size, Image.Resampling.LANCZOS)
        name = f"vlm_{mode}.png"
        repaired.save(out / name)
        wall = round(time.time() - t0, 1)
        summary["modes"][mode] = {
            "wall_seconds": wall,
            "accepted_count": res["accepted_count"],
            "text_merge": res["text_merge"],
            "output": name,
        }
        print(f"[real-ar] mode={mode} done wall={wall}s accepted={res['accepted_count']}", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[real-ar] SUMMARY", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "text_merge"} for k, v in summary["modes"].items()}), flush=True)


if __name__ == "__main__":
    main()
