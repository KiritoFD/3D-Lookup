#!/usr/bin/env bash
# Run in a prepared 4094 workspace with the V3 corpus and FPHDR mounted.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/vendor:/root/Test"
root=runs/v61
mkdir -p "$root"/{p0,manifests,preflight,seeds,golden_fixtures} vendor
exec 9>"$root/cpu.lock"
flock -n 9
if [[ ! -f vendor/v3_reference.py ]]; then
    git show 0552ab9524814c2ec51ab483137ab020b6d7c247:benchmarks/stele_joint_eval/degradation_sim/simulator_v3.py >vendor/v3_reference.py.pending
    mv vendor/v3_reference.py.pending vendor/v3_reference.py
fi
run_cpu() {
    local module="$1"
    shift
    nice -n 12 python3 -u -m "stele_train.$module" "$@"
}
test -f "$root/preflight/host.json" || run_cpu system
test -f "$root/golden_fixtures/golden.json" || run_cpu golden
test -f "$root/bank/manifest.json" || run_cpu glyph_bank
for split in val test; do
    test -f "$root/manifests/$split.json" || run_cpu freeze --split "$split" --workers 6
done
test -f "$root/p0/cpu.json" || run_cpu bench --mode geometry --scenes 512 --workers 1,8,16,32,48 --out "$root/p0/cpu.json"
test -f "$root/p0/endurance.json" || run_cpu bench --mode geometry --workers 8 --policy dual --minutes 10 --out "$root/p0/endurance.json"
test -f "$root/p0/renderer_cpu.json" || run_cpu audit
test -f "$root/p0/failure_cases.png" || run_cpu evaluate
test -f "$root/p0/ambiguity.json" || run_cpu counterfactual
test -f "$root/p0/cpu_smoke.json" || run_cpu smoke
test -f "$root/p1/A0/val/metrics.json" || run_cpu run --arm A0 --evaluate val
test -f "$root/p2/blind_key.json" || run_cpu calibrate
test -f "$root/p2/severity.json" || run_cpu severity
test -f "$root/p2/shortcut_probe.json" || run_cpu shortcuts
test -f "$root/p2/S1.json" || run_cpu statistics
run_cpu gates --split val
python3 -m pytest tests/v61 -q
