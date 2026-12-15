# Calligraphy RestoreNet v2

This directory implements the 3090 raw-evidence restoration screen. It never
writes the DiT source assets.

* `prepare.py` freezes source-work/source-group splits and verifies that the
  existing binary renderer and the raw scan share one crop (`exact_shared_crop`).
* `model.py` predicts independent remove/add/uncertainty logits. `contracts.py`
  applies source-state-exclusive edits and keeps protected/unknown pixels.
* Arms: A0 binary/small, A1 binary+STD, A2 raw+binary+STD, A3 A2 plus pooled
  global attention. A4 is the larger optional capacity arm.
* `corrupt.py` provides exact paired fade, local gap, junction, erosion,
  segment, stone and real-background-shape transplant events.
* `vlm_client.py` only labels CPU-proposed ROIs. `calibrate_vlm.py` must pass
  the synthetic precision/protection gate before `build_pseudo_masks.py` can
  create weak masks.

The reproducible entry point is:

```bash
PY=/root/miniconda3/envs/s4_cpu_eval/bin/python \
DATA_ROOT=/root/Workspace/DiT \
RUN_ROOT=/root/Workspace/3D-Lookup/research_runs/calligraphy_restore_round2_16h \
bash run_16h.sh
```

The result directory contains the frozen manifests, calibration response,
per-arm checkpoints/metrics, M3 gray baselines and shadow-mode candidate masks.
