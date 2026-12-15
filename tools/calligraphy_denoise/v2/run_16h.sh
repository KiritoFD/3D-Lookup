#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-/root/miniconda3/envs/s4_cpu_eval/bin/python}
DATA_ROOT=${DATA_ROOT:-/root/Workspace/DiT}
RUN_ROOT=${RUN_ROOT:-/root/Workspace/3D-Lookup/research_runs/calligraphy_restore_round2_16h}
WORKERS=${WORKERS:-12}
DATA_DIR=${DATA_DIR:-$RUN_ROOT/data_v3}

mkdir -p "$RUN_ROOT"
export PYTHONPATH="$ROOT"
"$PY" -m unittest discover -s "$ROOT/tests" -q
"$PY" "$ROOT/preflight.py" --data-root "$DATA_ROOT" --code-root "$ROOT" --out "$RUN_ROOT/preflight.json"
"$PY" "$ROOT/prepare.py" --data-root "$DATA_ROOT" --out "$DATA_DIR" --workers "$WORKERS" --train 6000 --dev 384 --test 512
"$PY" "$ROOT/propose_rois.py" --manifest "$DATA_DIR/aligned_manifest.json" --out "$RUN_ROOT/roi_candidates.json" --limit 800

# VLM is an optional weak-label queue. An absent cache leaves A1/A2/A3 synthetic-only
# and is recorded by the training completion; it never becomes pixel truth implicitly.
if [[ -f "$RUN_ROOT/roi_candidates.boards.jsonl" ]]; then
  "$PY" "$ROOT/calibrate_vlm.py" --manifest "$DATA_DIR/aligned_manifest.json" --out "$RUN_ROOT/vlm_calibration.json" --limit "${CALIBRATION_LIMIT:-64}"
  "$PY" "$ROOT/vlm_client.py" --boards "$RUN_ROOT/roi_candidates.boards.jsonl" --out "$RUN_ROOT/vlm_responses.jsonl" --limit "${VLM_LIMIT:-100}"
  if "$PY" -c 'import json,sys; x=json.load(open(sys.argv[1])); raise SystemExit(0 if x["high_confidence_gate"] else 1)' "$RUN_ROOT/vlm_calibration.json"; then
    "$PY" "$ROOT/build_pseudo_masks.py" --rois "$RUN_ROOT/roi_candidates.json" \
      --responses "$RUN_ROOT/vlm_responses.jsonl" --out "$RUN_ROOT/pseudo_masks"
  else
    mkdir -p "$RUN_ROOT/pseudo_masks"
    echo '{"version":"vlm-gate-failed","images":{},"accepted":{},"response_count":0}' > "$RUN_ROOT/pseudo_masks/manifest.json"
  fi
fi
PSEUDO=${PSEUDO:-$RUN_ROOT/pseudo_masks/manifest.json}
if [[ ! -f "$PSEUDO" ]]; then
  mkdir -p "$(dirname "$PSEUDO")"
  echo '{"version":"none","images":{}}' > "$PSEUDO"
fi

for ARM in A0 A1 A2 A3; do
    "$PY" "$ROOT/train.py" --arm "$ARM" --manifest "$DATA_DIR/aligned_manifest.json" \
    --pseudo-manifest "$PSEUDO" --output "$RUN_ROOT/m2/$ARM" --steps "${STEPS:-2000}" \
    --batch "${BATCH:-16}" --microbatch "${MICROBATCH:-4}" --workers "$WORKERS"
  "$PY" "$ROOT/evaluate.py" --checkpoint "$RUN_ROOT/m2/$ARM/checkpoints/best.pt" \
    --manifest "$DATA_DIR/aligned_manifest.json" --output "$RUN_ROOT/m2/$ARM/test_metrics.json"
done
