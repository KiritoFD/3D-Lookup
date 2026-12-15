"""Record the 3090 and service contract before consuming experiment time."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import torch

from contracts import dump


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    args = parser.parse_args()
    gpu = {"available": torch.cuda.is_available(), "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "total_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0,
           "torch": torch.__version__}
    nvidia = command("nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader")
    files = {}
    for relative in ("data_audit/manifests/master.csv", "assets/clean7/train.csv",
                     "runs/pred_bias_1212/raw_binary_v2/train_corrected.csv"):
        path = args.data_root / relative
        files[relative] = {"exists": path.exists(), "bytes": path.stat().st_size if path.exists() else 0,
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None}
    model_response = None
    key_path = Path("/root/Workspace/qwen4-freetoken-mtp/runtime/qwen4-api.key")
    if key_path.exists():
        request = urllib.request.Request("http://127.0.0.1:8000/v1/models",
                                         headers={"Authorization": "Bearer " + key_path.read_text().strip()})
        with urllib.request.urlopen(request, timeout=15) as response:
            model_response = json.loads(response.read())
    source = list(csv.DictReader((args.data_root / "data_audit/manifests/master.csv").open(encoding="utf-8-sig")))
    dump(args.out, {"status": "ok", "timestamp": time.time(), "pid": os.getpid(), "gpu": gpu,
                    "nvidia_smi": nvidia, "vlm_models": model_response,
                    "assets": files, "master_rows": len(source), "code_root": str(args.code_root)})


if __name__ == "__main__":
    main()
