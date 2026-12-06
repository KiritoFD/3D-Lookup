#!/usr/bin/env bash
set -euo pipefail

RUNTIME=/root/Workspace/qwen4-freetoken-mtp/runtime
INSTALL=$RUNTIME/runtimes/freetoken
CUDA_HOME=$INSTALL/venv/lib/python3.12/site-packages/nvidia/cu13
MODEL=$RUNTIME/models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
MMPROJ=$RUNTIME/models/qwen4/mmproj-F16.gguf
DFLASH=$RUNTIME/models/qwen4/dflash2
KEY_FILE=$RUNTIME/qwen4-api.key
PORT=${PORT:-8000}
CTX_SIZE=${CTX_SIZE:-32768}
PREFILL_CHUNK=${PREFILL_CHUNK:-1024}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-4}
CUDA_GRAPH_MAX_BS=${CUDA_GRAPH_MAX_BS:-4}

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=$CUDA_HOME
export PATH=$INSTALL/venv/bin:$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
export FREETOKEN_QWEN4_DFLASH_FEATURES=attention
export PYTHONPATH=$INSTALL/freetoken-src/python
export XDG_CACHE_HOME=$INSTALL/cache
export TMPDIR=$INSTALL/tmp
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR=$INSTALL/cache/triton
export CUDA_CACHE_PATH=$INSTALL/cache/cuda
export FLASHINFER_WORKSPACE_BASE=$INSTALL/cache/flashinfer-work
IFS= read -r FREETOKEN_API_KEY < "$KEY_FILE"
export FREETOKEN_API_KEY

cd "$RUNTIME"
exec "$INSTALL/venv/bin/ft" serve \
  --model "$MODEL" \
  --served-model-name qwen4-35b-a3b \
  --host 127.0.0.1 \
  --port "$PORT" \
  --max-seq-len-override "$CTX_SIZE" \
  --num-tokens "$CTX_SIZE" \
  --max-running-requests "$MAX_RUNNING_REQUESTS" \
  --max-prefill-length "$PREFILL_CHUNK" \
  --moe-strategy fused \
  --mmproj "$MMPROJ" \
  --mm-encoder-weights host \
  --memory-ratio 0.91 \
  --ple-backend disk \
  --cuda-graph-max-bs "$CUDA_GRAPH_MAX_BS" \
  --speculative-algorithm dflash \
  --speculative-draft-model-path "$DFLASH" \
  --enable-cache-report \
  --enable-timings-report
