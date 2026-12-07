#!/usr/bin/env bash
# Unattended self-improvement loop for the active agent (opencode + local Qwen4).
# One iteration = one opencode run + one test run + one recorded decision.
set -uo pipefail

PROJECT=/root/Workspace/3D-Lookup/project
STATE=$PROJECT/state
RUNS=/root/Workspace/3D-Lookup/runs
PY=/root/miniconda3/envs/stele-qwen38/bin/python
NODE_BIN=/root/miniconda3/envs/stele-web/bin
ROUNDS=${1:-3}

export PATH=$NODE_BIN:$PATH
export QWEN_API_KEY=$(head -n1 /root/Workspace/qwen4-freetoken-mtp/runtime/qwen4-api.key)
export STELE_API_KEY=$QWEN_API_KEY

mkdir -p "$STATE"
cd "$PROJECT"

if [[ ! -f $STATE/progress.json ]]; then
  cat > "$STATE/progress.json" <<'JSON'
{"iteration": 0, "stale_count": 0, "best": {"M1": null, "M2": null, "M3": null}, "next_direction": "known issue #1: verify_hypothesis should accept hypothesis_id"}
JSON
fi

for round in $(seq 1 "$ROUNDS"); do
  echo "=== round $round $(date -Is) ==="
  "$PY" - "$STATE" "$round" <<'PY'
import json, sys
from datetime import datetime, timezone
state, rnd = sys.argv[1], int(sys.argv[2])
progress = json.load(open(f"{state}/progress.json"))
direction = progress.get("next_direction") or "pick from docs/agent/SELF_IMPROVEMENT.md section 4"
with open(f"{state}/iteration_log.jsonl", "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "round": rnd,
                         "event": "start", "direction": direction}, ensure_ascii=False) + "\n")
print(direction)
PY

  DIRECTION=$(tail -n1 "$STATE/iteration_log.jsonl" | "$PY" -c 'import json,sys; print(json.loads(sys.stdin.read())["direction"])')

  timeout 1800 opencode run --model freetoken/qwen4-35b-a3b "Read docs/agent/SELF_IMPROVEMENT.md first (only sections 0-4, use offset/limit reads). You are in round $round. The one direction for this round is: $DIRECTION. Make exactly one small code change that improves the metric named in that direction, keep the original mesh read-only, do not relax any existing test, then run: $PY -m unittest discover -s tests -p test_active_agent.py. If the tests fail, revert your change with git checkout -- . and say so." > "$STATE/round-$round.log" 2>&1
  OC_STATUS=$?

  TESTS_OK=0
  if "$PY" -m unittest discover -s tests > "$STATE/tests-$round.log" 2>&1; then TESTS_OK=1; fi
  CHANGED=$(git status --porcelain | grep -v '^?? state/' | grep -v '^?? .aider' | wc -l)
  DECISION=revert
  if [[ $OC_STATUS -eq 0 && $TESTS_OK -eq 1 && $CHANGED -gt 0 ]]; then DECISION=keep; fi

  "$PY" - "$STATE" "$round" "$DECISION" "$TESTS_OK" "$CHANGED" <<'PY'
import json, sys
from datetime import datetime, timezone
state, rnd, decision, tests_ok, changed = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
path = f"{state}/progress.json"
progress = json.load(open(path))
progress["iteration"] = rnd
if decision == "keep":
    progress["stale_count"] = 0
else:
    progress["stale_count"] = progress.get("stale_count", 0) + 1
with open(f"{state}/iteration_log.jsonl", "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "round": rnd,
                         "event": "end", "tests_ok": tests_ok == "1", "changed_files": int(changed),
                         "decision": decision}, ensure_ascii=False) + "\n")
json.dump(progress, open(path, "w"), ensure_ascii=False, indent=2)
print(f"round={rnd} decision={decision} tests_ok={tests_ok} changed={changed} stale={progress['stale_count']}")
PY

  if [[ $DECISION == revert ]]; then
    git checkout -- . 2>/dev/null
  fi
  if [[ $(grep -o '"stale_count": [0-9]*' "$STATE/progress.json" | grep -o '[0-9]*') -ge 3 ]]; then
    echo "stale_count >= 3: switch to a structural direction (see section 5)"
    break
  fi
done

echo "=== loop finished; see $STATE/iteration_log.jsonl ==="
