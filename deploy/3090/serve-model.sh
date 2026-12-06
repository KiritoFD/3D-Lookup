#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/Workspace/3D-Lookup
PROJECT=$ROOT/project
MODEL_DIR=$ROOT/models/Qwen4-35B-A3B-W4A16
VLLM=/root/miniconda3/envs/stele-qwen38/bin/vllm
PORT=${PORT:-8000}
KV_BYTES=${KV_BYTES:-300000000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-1}

cd "$PROJECT"
test -s "$MODEL_DIR/config.json"
test -s "$MODEL_DIR/model.safetensors.index.json"
test -s "$MODEL_DIR/quantization-report.json"

PCI_BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i 0 | cut -d: -f2-)
GPU_BDF=$(echo "$PCI_BUS" | tr '[:upper:]' '[:lower:]')
GPU_BDF="0000:${GPU_BDF#00000000:}"
NUMA_NODE=$(cat "/sys/bus/pci/devices/$GPU_BDF/numa_node")
NUMA_NODE=${NUMA_NODE:--1}
PHYSICAL_CPUS=$(lscpu -p=CPU,CORE,NODE | awk -F, -v node="$NUMA_NODE" \
  '!/^#/ && $3 == node && !seen[$2]++ {print $1}' | head -n 6 | paste -sd, -)
if [[ -z "$PHYSICAL_CPUS" ]]; then
  PHYSICAL_CPUS=$(lscpu -p=CPU,CORE | awk -F, '!/^#/ && !seen[$2]++ {print $1}' | head -n 6 | paste -sd, -)
fi

export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
unset PYTORCH_CUDA_ALLOC_CONF

CPU_BIND=()
if command -v numactl >/dev/null 2>&1 && (( NUMA_NODE >= 0 )); then
  CPU_BIND=(numactl --physcpubind="$PHYSICAL_CPUS" --membind="$NUMA_NODE")
else
  CPU_BIND=(taskset -c "$PHYSICAL_CPUS")
fi

exec "${CPU_BIND[@]}" "$VLLM" serve "$MODEL_DIR" \
  --served-model-name qwen4-35b-a3b \
  --trust-remote-code \
  --host 127.0.0.1 \
  --port "$PORT" \
  --dtype bfloat16 \
  --language-model-only \
  --enforce-eager \
  --kv-cache-dtype fp8 \
  --kv-cache-memory-bytes "$KV_BYTES" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens 512 \
  --engram-config '{"cpu_offload":true,"disk_offload":false,"use_thp":false}'
