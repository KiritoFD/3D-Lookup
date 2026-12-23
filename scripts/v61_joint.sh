#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE PYTHONHASHSEED=0
export PYTHONPATH="$PWD:$PWD/vendor:/root/Test" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cfg=configs/v61_single4090.yaml
uuid=$(python3 -c 'import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))["hardware"]["gpu_uuid"])' "$cfg")
mkdir -p runs/v61/joint
exec 9>runs/v61/joint/launcher.lock
flock -n 9
date -Is
echo "Waiting for real490 to release $uuid"
exec python3 -u -m stele_train.bidirectional --gpu-uuid "$uuid" --config "$cfg" --wait-minutes 30 "$@"
