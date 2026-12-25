#!/usr/bin/env bash
# Simple, robust service controller for Stele Stage3-v3 + Qwen-Image 256² (GPU 0 swap + GPU 1 resident).
# Usage:
#   stele_serve_ctl.sh start|stop|restart|status|health|logs [n]|restore <img_path> [mode=v3b] [out_dir]
set -euo pipefail

HOST="${STELE_SERVE_HOST:-127.0.0.1}"
PORT="${STELE_SERVE_PORT:-18256}"
GPU_GEN="${STELE_GPU_GEN:-0}"
GPU_FRONT="${STELE_GPU_FRONT:-1}"
DET_PORT="${STELE_DET_PORT:-12348}"
VLM_URL="${STELE_VLM_URL:-http://127.0.0.1:18148/v1/chat/completions}"
DIT_BS="${STELE_DIT_BS:-16}"

RUN_DIR="${STELE_SERVE_DIR:-/root/bagel_exp/stele_v3_serve}"
SERVER_PY="${STELE_SERVER_PY:-/root/Test/benchmarks/stele_joint_eval/stele_v3_serve.py}"
PID_FILE="$RUN_DIR/server.pid"
LOG_FILE="$RUN_DIR/server.log"
LOCK_FILE="$RUN_DIR/ctl.lock"

mkdir -p "$RUN_DIR"

_is_alive() {
    [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}

_preflight() {
    local free0 free1
    free0=$(nvidia-smi -i "$GPU_GEN" --query-gpu=memory.free --format=csv,noheader,nounits)
    free1=$(nvidia-smi -i "$GPU_FRONT" --query-gpu=memory.free --format=csv,noheader,nounits)
    echo "[preflight] GPU${GPU_GEN} free=${free0} MiB (need >=16800) | GPU${GPU_FRONT} free=${free1} MiB (need >=3600)"
    if (( free0 < 16800 )); then
        echo "ERROR: GPU${GPU_GEN} free VRAM (${free0} MiB) < 16800 MiB required for DiT/NoViT swap!" >&2
        return 1
    fi
    if (( free1 < 3600 )); then
        echo "ERROR: GPU${GPU_FRONT} free VRAM (${free1} MiB) < 3600 MiB required for resident frontend!" >&2
        return 1
    fi
    if ! python3 -c "import socket; s=socket.create_connection(('127.0.0.1', ${DET_PORT}), 2); s.close()" 2>/dev/null; then
        echo "ERROR: AutoHDR det_model TCP port ${DET_PORT} is not listening!" >&2
        return 1
    fi
    echo "[preflight] AutoHDR det_model :${DET_PORT} OK"
}

cmd_start() {
    exec 9>"$LOCK_FILE"
    flock -n 9 || { echo "Another start/stop is already in progress."; exit 1; }
    if _is_alive; then
        echo "Already running (PID=$(cat "$PID_FILE")) on http://${HOST}:${PORT}"
        return 0
    fi
    _preflight
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2
    nohup python3 -u "$SERVER_PY" \
        --host "$HOST" --port "$PORT" \
        --gpu-gen "$GPU_GEN" --gpu-front "$GPU_FRONT" \
        --det-port "$DET_PORT" --vlm-url "$VLM_URL" --dit-bs "$DIT_BS" \
        >>"$LOG_FILE" 2>&1 </dev/null 9>&- &
    local pid=$!
    echo "$pid" >"$PID_FILE"
    echo "[start] Launched PID=$pid, waiting for /health on http://${HOST}:${PORT} (takes ~35-55s to load CPU weights)..."
    for _ in $(seq 1 90); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "ERROR: Server exited during startup! Last 30 lines of $LOG_FILE:" >&2
            tail -n 30 "$LOG_FILE" >&2
            rm -f "$PID_FILE"
            exec 9>&-
            return 1
        fi
        if curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
            echo "[start] READY! Health:"
            curl -sf "http://${HOST}:${PORT}/health" | python3 -m json.tool
            exec 9>&-
            return 0
        fi
        sleep 2
    done
    echo "ERROR: Timed out waiting for /health! Check $LOG_FILE" >&2
    exec 9>&-
    return 1
}

cmd_stop() {
    exec 9>"$LOCK_FILE"
    flock -n 9 || { echo "Another start/stop is already in progress."; exit 1; }
    if ! _is_alive; then
        echo "Not running."
        rm -f "$PID_FILE"
        exec 9>&-
        return 0
    fi
    local pid
    pid=$(cat "$PID_FILE")
    echo "[stop] Sending SIGTERM to PID=$pid (and children)..."
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
        if ! kill -0 "$pid" 2>/dev/null; then
            rm -f "$PID_FILE"
            sleep 2
            echo "[stop] Cleanly stopped."
            exec 9>&-
            return 0
        fi
        sleep 0.5
    done
    echo "[stop] Force killing PID=$pid (and children)..."
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
    sleep 2
    rm -f "$PID_FILE"
    exec 9>&-
}

cmd_status() {
    if _is_alive; then
        echo "RUNNING PID=$(cat "$PID_FILE") on http://${HOST}:${PORT}"
        curl -sf "http://${HOST}:${PORT}/health" | python3 -m json.tool || echo "(health endpoint unreachable)"
    else
        echo "STOPPED"
    fi
    nvidia-smi -i "${GPU_GEN},${GPU_FRONT}" --query-gpu=index,utilization.gpu,memory.used,memory.free,memory.total --format=csv
}

cmd_restore() {
    local img="${1:?Usage: $0 restore <image_path> [mode=v3b] [out_dir]}"
    local mode="${2:-v3b}"
    local out_dir="${3:-}"
    local payload resp code
    payload=$(python3 -c 'import json,sys; d={"image_path":sys.argv[1],"mode":sys.argv[2]}; sys.argv[3] and d.update({"out_dir":sys.argv[3]}); print(json.dumps(d))' "$img" "$mode" "$out_dir")
    resp=$(curl -sS --max-time 600 -w "\n%{http_code}" -X POST "http://${HOST}:${PORT}/restore" \
        -H "Content-Type: application/json" -d "$payload")
    code=$(echo "$resp" | tail -n 1)
    echo "$resp" | sed '$d' | python3 -m json.tool 2>/dev/null || echo "$resp" | sed '$d'
    [[ "$code" == "200" ]]
}

case "${1:-status}" in
    start)   cmd_start ;;
    stop)    cmd_stop ;;
    restart) cmd_stop; cmd_start ;;
    status)  cmd_status ;;
    health)  curl -sf "http://${HOST}:${PORT}/health" | python3 -m json.tool ;;
    logs)    tail -n "${2:-50}" "$LOG_FILE" ;;
    restore) shift; cmd_restore "$@" ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|health|logs [n]|restore <img_path> [mode=v3b] [out_dir]}" >&2
        exit 2
        ;;
esac
