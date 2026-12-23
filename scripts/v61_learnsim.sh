#!/usr/bin/env bash
set -euo pipefail
cd /root/bagel_exp/stele_v61
export PYTHONPATH="$PWD:$PWD/vendor:/root/Test"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="GPU-bc37db7b-8795-2333-5422-daa393defc29"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

exec python3 -u -m stele_train.learn_sim_loop \
  --config configs/v61_learnsim.yaml \
  --out runs/v61/learnsim_v1 \
  --gpu-uuid GPU-bc37db7b-8795-2333-5422-daa393defc29
