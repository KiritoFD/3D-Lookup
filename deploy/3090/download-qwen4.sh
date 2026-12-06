#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/Workspace/3D-Lookup
MODEL=$ROOT/models/Qwen4-35B-A3B-BF16
REVISION=04cbdb17f3178938b2528c7056c7115056fa285c
MODELSCOPE=/root/miniconda3/envs/s4_cpu_eval/bin/modelscope

if [[ -s "$MODEL/config.json" && -s "$MODEL/model.safetensors.index.json" ]]; then
  echo "ModelScope snapshot already present: $MODEL"
  exit 0
fi

exec "$MODELSCOPE" download \
  --model Qwen/Qwen4-35B-A3B \
  --revision "$REVISION" \
  --local_dir "$MODEL" \
  --max-workers 8
