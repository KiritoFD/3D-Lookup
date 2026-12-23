#!/usr/bin/env bash
set -euo pipefail
cd /root/bagel_exp/stele_v61
export PYTHONPATH="$PWD:$PWD/vendor:/root/Test"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

OUT="runs/v61/joint_kai_v3_full48h_big64k4"
ARGS=(--gpu-uuid GPU-bc37db7b-8795-2333-5422-daa393defc29 --config configs/v61_single4090.yaml --out "$OUT" --wait-minutes 5)
if [ -f "$OUT/latest.pt" ]; then
  ARGS+=(--resume)
fi
exec python3 -u -m stele_train.bidirectional "${ARGS[@]}"
