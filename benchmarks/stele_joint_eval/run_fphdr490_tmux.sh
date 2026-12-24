#!/bin/bash
# Run from the prepared experiment directory on 4094.
set -euo pipefail
cd "$(dirname "$0")/.."
self=code/run_fphdr490_tmux.sh
export PYTHONPATH="$PWD/code:/root/Test:/root/bagel_exp/qimg21-pkgs"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1
role=$1
if [[ $role == start ]]; then
  python3 code/fphdr_queue.py --check
  cmd="exec python3 -u code/fphdr_queue.py >>schedule.log 2>&1"
  if ! ./tmux has-session -t =ours490 2>/dev/null; then
    ./tmux new-session -d -s ours490 -n schedule -c "$PWD" "$cmd"
  elif ! ./tmux list-windows -t ours490 -F '#W' | grep -qx schedule; then
    ./tmux new-window -d -t ours490 -n schedule -c "$PWD" "$cmd"
  elif [[ $(./tmux display-message -p -t ours490:schedule '#{pane_dead}') == 1 ]]; then
    ./tmux respawn-pane -t ours490:schedule -c "$PWD" "$cmd"
  fi
  ./tmux set-window-option -t ours490:schedule remain-on-exit on
  ./tmux list-panes -s -t ours490 -F '#W pid=#{pane_pid} dead=#{pane_dead}'
  exit
fi
case "$role" in
  text) lock=stage3 ;;
  inputs|vlm0|handoff|render) lock=$role ;;
  *) echo "usage: bash $self start|inputs|vlm0|text|handoff|render" >&2; exit 2 ;;
esac
exec 9>"$lock.lock"
flock -n 9
case "$role" in
  inputs)
    export CUDA_VISIBLE_DEVICES=1
    exec python3 -m benchmarks.stele_joint_eval.run_fphdr_inputs real490
    ;;
  vlm0)
    export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16
    for attempt in 1 2 3; do
      if (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) < 15000 )); then
        sleep 90
        continue
      fi
      opts=(--fit on --fit-target 2304 --fit-ctx 24576)
      if (( attempt > 1 )); then opts=(-ngl 48 --fit off); fi
      /root/eval_work/llama.cpp/build/bin/llama-server \
        -m /root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf \
        --mmproj /root/eval_work/models/qwen38/mmproj-F16.gguf \
        --host 127.0.0.1 --port 18048 -a fphdr-q27 -np 4 -c 24576 -b 1024 -ub 256 \
        -t 16 -tb 24 -fa on -ctk q8_0 -ctv q8_0 --jinja -lv 4 "${opts[@]}" && exit 0
      [[ -e vlm.complete ]] && exit 0
      sleep 15
    done
    exit 1
    ;;
  text)
    export CUDA_VISIBLE_DEVICES=0 OURS_VLM_TIMEOUT=900
    for _ in {1..90}; do
      if curl -fsS --max-time 4 http://127.0.0.1:18048/health >/dev/null; then
        exec python3 -m benchmarks.stele_joint_eval.run_hirbench_stage3 \
          --out-root "$PWD/real490" --target-total 490 --watch --reg-bs 32 \
          --fphdr-labels /root/Downloads/FPHDR_ACL2025/FPHDR/labels --use-edge-vlm \
          --vlm-endpoint http://127.0.0.1:18048/v1 --vlm-model fphdr-q27 --qwen4-key-file '' --vlm-workers 4
      fi
      sleep 5
    done
    exit 1
    ;;
  handoff)
    export CUDA_VISIBLE_DEVICES=''
    exec python3 -m benchmarks.stele_joint_eval.fphdr_handoff real490 --watch
    ;;
  render)
    export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    python3 code/fphdr_queue.py --require-render
    args=(--out-root "$PWD/real490" --verified-root "$PWD/real490/image_inputs"
          --target-total 490 --steps 8 --seed 42 --batch-wait-s 25 --transformer-dtype bf16)
    for scale in '3 4 2' '1 2 1' '1 1 1'; do
      read -r pages vae vl <<<"$scale"
      if python3 -m benchmarks.stele_joint_eval.run_hirbench_qwen21_daemon "${args[@]}" \
             --batch-pages "$pages" --vae-bs "$vae" --vl-bs "$vl" --watch; then
        exit 0
      fi
      sleep 90
    done
    exit 1
    ;;
esac
