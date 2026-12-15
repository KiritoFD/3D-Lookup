#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-/opt/conda/envs/cu121/bin/python}
RUN_ROOT=${RUN_ROOT:-/root/Workspace/3D-Lookup/research_runs/calligraphy_restore_round3_4090_8h}
MANIFEST=$RUN_ROOT/data_v5/aligned_manifest.json
CACHE=$RUN_ROOT/data_v5/cache
PARENT=$RUN_ROOT/m2/A3/checkpoints/last.pt
STEPS=${STEPS:-2000}
export PYTHONPATH="$(dirname "$ROOT")/v2:$ROOT"

"$PY" -m unittest discover -s "$ROOT/tests" -q
if [[ ! -f "$RUN_ROOT/p0_audit.json" ]]; then
  "$PY" "$ROOT/audit.py" --manifest "$MANIFEST" --cache-root "$CACHE" \
    --checkpoint "$PARENT" --output "$RUN_ROOT/p0_audit.json" --per-kind "${PER_KIND:-64}"
fi

for ARM in B0 B1; do
  "$PY" "$ROOT/train3.py" --arm "$ARM" --manifest "$MANIFEST" --cache-root "$CACHE" \
    --parent "$PARENT" --output "$RUN_ROOT/$ARM" --steps "$STEPS" \
    --batch 16 --microbatch 4 --workers "${WORKERS:-8}" --lr 3e-5 --warmup 100
  "$PY" "$ROOT/evaluate3.py" --checkpoint "$RUN_ROOT/$ARM/checkpoints/last.pt" \
    --manifest "$MANIFEST" --cache-root "$CACHE" --output "$RUN_ROOT/${ARM,,}_test.json" \
    --per-kind 64 --label "$ARM-last"
done

"$PY" "$ROOT/ranker.py" --checkpoint "$RUN_ROOT/B1/checkpoints/last.pt" \
  --manifest "$MANIFEST" --cache-root "$CACHE" --output "$RUN_ROOT/ranker.pt" \
  --train-per-kind 96 --test-per-kind 64

"$PY" "$ROOT/summarize3.py" --run "$RUN_ROOT" --output "$RUN_ROOT/summary3.json"
