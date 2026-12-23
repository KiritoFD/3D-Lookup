"""Train the damage surrogate and rubbing-to-relief inverse on one GPU."""

import argparse
import time
from pathlib import Path

import yaml

from .common import ROOT
from .run import accelerator, code_hash, training_device_ready


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/v61_single4090.yaml"))
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--wait-minutes", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--microbatch", type=int, default=None)
    args = p.parse_args()
    config = yaml.safe_load(args.config.read_text())
    hw = config["hardware"]
    if args.gpu_uuid != hw["gpu_uuid"]:
        raise ValueError("unassigned GPU")
    for _ in range(args.wait_minutes * 6):
        if training_device_ready(hw["pipeline"], args.gpu_uuid, hw["gpu_uuid"]):
            break
        time.sleep(10)
    with accelerator(config, args.gpu_uuid) as device:
        from .audit import audit
        from .joint_loop import execute

        out = args.out or Path(config["joint"].get("out", ROOT / "joint_kai_v3"))
        out.mkdir(exist_ok=True, parents=True)
        if not args.resume:
            audit(device.type, out / "physics")
        execute(config, device, out, code_hash(), args.resume, args.microbatch)


if __name__ == "__main__":
    main()
