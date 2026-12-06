#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/Workspace/3D-Lookup
PROJECT=$ROOT/project
SOURCE=$ROOT/models/Qwen4-35B-A3B-BF16
TARGET=$ROOT/models/Qwen4-35B-A3B-W4A16
VLLM_ENV=/root/miniconda3/envs/stele-qwen38

MODEL=$SOURCE
if [[ ! -s "$MODEL/config.json" ]]; then
  OLD_MODEL=$ROOT/models/Qwen4-35B-A3B
  if [[ -s "$OLD_MODEL/config.json" && -s "$OLD_MODEL/model.safetensors.index.json" ]]; then
    mv "$OLD_MODEL" "$MODEL"
  fi
fi

test -s "$MODEL/config.json"
test -s "$MODEL/model.safetensors.index.json"
"$VLLM_ENV/bin/python" "$PROJECT/deploy/3090/patch-vllm-qwen4.py"
"$VLLM_ENV/bin/python" "$PROJECT/deploy/3090/test-quantizer.py"
"$VLLM_ENV/bin/python" "$PROJECT/deploy/3090/quantize_qwen4_w4a16.py" "$MODEL" "$TARGET"
