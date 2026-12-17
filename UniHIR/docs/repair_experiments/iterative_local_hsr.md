# Iterative local HSR: unmarked repaired-image feedback

## 1. Question

Can a local AR edit become the next HSR visual input without feeding an artificial character rendering/box overlay back into HSR?

## 2. What is different from the failed run

The failed run used `run_cached_ar`'s default visual condition: blue filled character boxes plus standard gray characters. HSR then saw those synthetic characters as if they were page content and repeatedly added/repositioned boxes around them.

The current run uses a separate `interleave_local_hsr` path:

1. Start from the original damaged page and produce the draft text/boxes once.
2. HSR sees the current repaired page **without blue boxes or rendered standard characters**.
3. Current boxes and target characters are included as text with ROI pixel coordinates in the AR instruction.
4. Every character box in that round is sent through local AR; masks are only used for exact paste-back and are not drawn on the crop sent to BAGEL.
5. Paste all ROI results into the current page and feed that page to the next HSR round.
6. Run all six rounds even if HSR reports convergence, as requested for this experiment.

Command:

```bash
UNIHIR_SDPA_BACKENDS=efficient,math UNIHIR_SDPA_QUERY_CHUNK=128 \
  .venv/bin/python infer.py \
  --img_path examples/FS_12_159_2_damaged_original.jpg \
  --model_path UniHIR --residency expert --ref_count 6 \
  --num_timesteps 50 --seed 42 --ar-in-hsr local \
  --hsr-local-roi-size 512 --no-stop-on-hsr-converged \
  --hsr-local-output-dir results/hsr_local_6rounds_noblue_v2/rounds \
  --save_path results/hsr_local_6rounds_noblue_v2
```

## 3. Six-round run outcome

| Round | Character boxes | ROI calls | Flow tokens | Wall time |
|---:|---:|---:|---:|---:|
| 1 | 105 | 15 | 19,712 | 885.86s |
| 2 | 105 | 15 | 19,712 | 887.99s |
| 3 | 105 | 15 | 19,712 | 894.14s |
| 4 | 105 | 15 | 19,712 | 879.17s |
| 5 | 105 | 15 | 19,712 | 1,013.29s |
| 6 | 105 | 15 | 19,712 | 996.38s |

The 4090 run completed all six local redraws. The process returned status 1 only after inference, when the summary writer hit a missing `json` import; the round images and per-ROI debug outputs were saved. The HSR response did not change the merged box set, so each round repeated 105 boxes and 15 ROIs. The page still shows rectangular/tiled local AR artifacts even though the saved ROI condition is pixel-identical to the original crop. Thus removing blue/gray visual hints did not cure the generator's patch artifact. See `../validation/hsr_local_noblue_v2/round_06.png` and `round_06_roi_000/annotated_condition.png`.

## 4. Readout criteria

- A local ROI input is the unmarked source crop; target character and crop-relative pixel coordinates are text-only.
- The next HSR image must be the just-pasted local result, with no synthetic blue or gray overlay.
- Each round must locally redraw all boxes in that round's merged text, not reuse the previous round's ROI list.
- Inspect HSR box-count growth, accidental detections, added gray/colored tiles, ROI seam artifacts, and protected outside-mask pixels. This run produced tiles despite clean unmarked conditions, so the next iteration must change the generation/edit-mask design, not just the HSR input rendering.
- Do not claim improvement until the six-round image has been checked against the frozen full trajectory and per-round images.

## 5. Negative control

`../validation/paired_original_20261216/hsr_local_6rounds.png` is the earlier gray-hint feedback failure. It demonstrates why prompts and masks must be separated: model target text should be provided linguistically; no standard glyph should be rendered into the visual feedback image.
