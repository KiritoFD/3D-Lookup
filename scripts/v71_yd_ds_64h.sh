#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9>runs/v61/single_gpu.lock
flock -n 9 || exit 75
export PYTHONPATH="$PWD:$PWD/vendor:/root/Test"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export CUDA_VISIBLE_DEVICES="GPU-bc37db7b-8795-2333-5422-daa393defc29"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

exec python3 -u scripts/v71_supervise.py \
  --config configs/v71_yd_ds_64h.yaml \
  "$@"
