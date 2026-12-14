#!/usr/bin/env bash
set -euo pipefail

# Run from this directory on the 3090 host. The DiT dataset is read in place.
PY=${PY:-/root/miniconda3/envs/s4_cpu_eval/bin/python}
RUN_ROOT=${RUN_ROOT:-/root/Workspace/3D-Lookup/research_runs/calligraphy_denoise_20261215}
DATA_ROOT=${DATA_ROOT:-/root/Workspace/DiT}

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

"$PY" -m unittest discover -q -p "test_*.py"
"$PY" analyze.py --data-root "$DATA_ROOT" --out "$RUN_ROOT/analysis" --workers 48
"$PY" train.py --config configs/3090_pilot.json
"$PY" evaluate.py --checkpoint "$RUN_ROOT/restore_net/checkpoints/best.pt" \
  --features "$RUN_ROOT/analysis/raw_binary_features.csv.gz" --output "$RUN_ROOT/restore_net/checkpoint_eval"
