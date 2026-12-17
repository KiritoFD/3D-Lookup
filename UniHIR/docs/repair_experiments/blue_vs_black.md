# Blue/black hints and local generation

## Purpose

Compare local AR visual hints while holding the source, final cached annotations, ROI plan, per-ROI seed, CFG=1, timestep shift=3, 50 Flow steps, frozen weights, and PyTorch SDPA fixed. The existing full-page HiR result is a separate page-level reference; this experiment isolates local ROI hinting.

## Completed four-arm dual-GPU sweep

4094 GPUs 2/3 processed all 20 ROIs. Each GPU loaded one frozen UniHIR expert-residency model, and ROI work was cost-balanced across workers.

| Arm | Visual condition | Total local AR | Mean per ROI | Peak allocated | Peak reserved | Pixels changed outside edit mask |
|---|---|---:|---:|---:|---:|---:|
| Blue fill | Semi-opaque blue filled boxes | 1,077.596 s | 53.880 s | 18.467 GiB | 20.121 GiB | 0 |
| Black outline | Black box outlines | 1,078.105 s | 53.905 s | 18.467 GiB | 20.121 GiB | 0 |
| Blue outline | Blue box outlines | 1,028.976 s | 51.449 s | 18.467 GiB | 20.121 GiB | 0 |
| Unmarked | Original crop; text targets remain in language prompt | 1,029.121 s | 51.456 s | 18.467 GiB | 20.121 GiB | 0 |

The outside-mask metric was corrected to compare RGB arrays directly; all four arms now verify exact outside-mask preservation. Outputs and plans are under `docs/validation/blue_black_local_4094/results/`.

The four-arm page composite is `docs/validation/blue_black_local_4094/results/hint_arm_full_pages_4arm.png`; seven matched ROI crops are in `hint_arm_roi_examples.png`.

**Interpretation:** the black-outline arm is not the literal “same blue fill recolored black” control. The four-arm test shows that filled visual hints were about 48 seconds slower overall than outline/unmarked inputs on this ROI mix. It does not establish a character-quality winner; the page montage still shows local patch artifacts, and no pixel-perfect text-repair GT exists for this real page.

## Completed literal blue-fill vs black-fill color control

To isolate mask color, a separate paired job ran `blue` and `black_fill` on 4094 GPUs 2/3 with identical filled-box geometry, white outline, opacity, annotation, ROI, seed and 50 Flow steps. Only RGB changed. Outputs are under `/root/Test/results/hint_blackfill_pair`.

| Same-shape arm | Total local AR | Mean per ROI | Peak allocated/reserved | Changed outside edit masks |
|---|---:|---:|---:|---:|
| Blue filled | 1,070.147 s | 53.507 s | 18.467 / 20.121 GiB | 0 |
| Black filled | 1,076.141 s | 53.807 s | 18.467 / 20.121 GiB | 0 |

Black fill did not improve speed or peak memory. Both full-page composites show visible rectangular patch artifacts, and this real page has no exact restored text GT; this run does not establish a character-quality winner. The four-arm run and this same-fill pair were separate runs, so compare within-arm deltas within each run rather than their raw wall times. Same-fill visual pair: `docs/validation/blue_black_local_4094/black_fill_pair/side_by_side.png`.

## Files and rerun command

```bash
UNIHIR_SDPA_BACKENDS=efficient,math UNIHIR_SDPA_QUERY_CHUNK=128 \
python3 -m benchmarks.multigpu_local_ar \
  --image examples/FS_12_159_2.jpg \
  --annotations-file examples/FS_12_159_2.txt \
  --output-dir /root/Test/results/hint_blackfill_pair --gpus 2,3 \
  --hints blue black_fill --num-timesteps 50 --seed 42
```

For the initial four-arm sweep, replace `--hints blue black_fill` with `--hints blue black blue_line unmarked`.
