# Stele Damage Simulator v1

Constructs paired single-character stele restoration data from standard upright TTF glyphs,
real stele rubbing textures (FS159/FS138), and real damage shapes/statistics extracted from
HDR28K. HDR28K is used only as a feature donor (damage masks + degradation statistics), not
as target glyph content.

## Files

- `extract_library.py` — extract B/W/chalk/speckle patches from FS159/FS138 and HDR28K damage
  mask shapes + contrast/hole statistics into `library/`.
- `simulator.py` — upright TTF rendering (no distortion), real-texture 2D rendering, 2.5D
  height fields (`H_clean = B - D`), 7 damage types, 4D labels (type/location/depth/severity),
  normal/raking-light export.
- `build_dataset.py` — multiprocessing dataset builder (default 32,000 samples: 25,600/3,200/3,200
  train/val/test, 75% 128×128 + 25% 256×256, 10% intact / 60% single / 30% composite).
- `validate_dataset.py` — file/label/leakage checks and contact sheets.
- `hdr_extract.py` — exploratory HDR28K direct single-character extraction (pilot only; not
  used in the main dataset).

## Commands (4094)

```bash
cd /root/Test
export PYTHONPATH=/root/Test
python3 -m benchmarks.stele_joint_eval.degradation_sim.extract_library \
  --out-root /root/bagel_exp/stele_degradation_sim/library
python3 -m benchmarks.stele_joint_eval.degradation_sim.build_dataset \
  --out-root /root/bagel_exp/stele_degradation_sim/stele_sim_v1 \
  --library /root/bagel_exp/stele_degradation_sim/library \
  --n-train 25600 --n-val 3200 --n-test 3200 --res-mix 0.75 --workers 32 --seed 20261221
python3 -m benchmarks.stele_joint_eval.degradation_sim.validate_dataset \
  --root /root/bagel_exp/stele_degradation_sim/stele_sim_v1 --max-check 3000
```

Output: `/root/bagel_exp/stele_degradation_sim/stele_sim_v1/` (~16GB, 32,000 samples).
See `docs/exp/stele-damage-simulator.md` for full report.
