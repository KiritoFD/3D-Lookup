"""Write environment.json for the Turbo repair run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def _sh(cmd: str) -> str:
    try:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=20)
        return (r.stdout or r.stderr).strip()
    except Exception as e:
        return f"ERROR: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default="/root/bagel_exp/qwen21_turbo_24h/run01")
    args = ap.parse_args()
    run_root = Path(args.run_root)
    sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
    import torch
    import diffusers
    import transformers
    import PIL
    import numpy
    model_dir = Path("/root/models/Qwen-Image-2.1-Turbo")
    mi = model_dir / "model_index.json"
    rev = "modelscope:master@" + hashlib.sha256(mi.read_bytes()).hexdigest()[:12] if mi.exists() else "unknown"
    files = sorted(str(p.relative_to(model_dir)) for p in model_dir.rglob("*") if p.is_file())
    total_bytes = sum((model_dir / f).stat().st_size for f in files)
    manifest_path = run_root / "manifest.jsonl"
    manifest_summary = None
    if manifest_path.exists():
        rows = [json.loads(l) for l in open(manifest_path, encoding="utf-8") if l.strip()]
        manifest_summary = {
            "n_total": len(rows),
            "n_dev": sum(1 for r in rows if r["split"] == "dev"),
            "n_eval": sum(1 for r in rows if r["split"] == "eval"),
            "eval_real": sum(1 for r in rows if r["split"] == "eval" and r["is_real"]),
            "categories": {c: sum(1 for r in rows if r["category"] == c) for c in ("partial_stroke", "severe_missing", "background")},
        }
    env = {
        "run_id": "run01",
        "timestamp": subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "pillow": PIL.__version__,
        "numpy": numpy.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "offload": "enable_sequential_cpu_offload",
        "offload_note": "enable_model_cpu_offload() OOM during text encode on GPU0 (16.3GB free, det_model uses ~1.8GB); sequential offload succeeded.",
        "model": "Qwen/Qwen-Image-2.1-Turbo",
        "model_path": str(model_dir),
        "model_revision": rev,
        "model_files": len(files),
        "model_bytes": total_bytes,
        "model_file_list": files,
        "sample_sigmas": json.loads(mi.read_text(encoding="utf-8")).get("sample_sigmas") if mi.exists() else None,
        "manifest_summary": manifest_summary,
        "gpu_summary": _sh("nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader"),
        "memory": _sh("free -h"),
        "disk": _sh("df -h /root"),
        "services": _sh("ss -ltnp 2>/dev/null | grep -E ':(5000|6006|8004|18000)' || true"),
        "code_commit": os.environ.get("CODE_COMMIT", "working-tree"),
    }
    (run_root / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: env[k] for k in ["python", "torch", "diffusers", "transformers", "model_revision", "model_files", "model_bytes", "gpu_summary", "manifest_summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
