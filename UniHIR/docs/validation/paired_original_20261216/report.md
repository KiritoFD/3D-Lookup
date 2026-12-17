# Paired HiR full vs local AR on original damaged rubbing

## Matched inputs and sampler

- Source: `FS_12_159_2_damaged_original.jpg`, 1836×1033. SHA-256: `2cee1c950c2c608e5be76a390cabcfadfd7c60445f8e0a643612cdd6efa8f7a4`.
- Same cached final merge annotation file and 128 character boxes for both arms.
- No DGL/HSR was rerun. Both arms use the same cached result of the earlier 6-round HSR run.
- Seed 42, CFG text/image 1.0, timestep shift 3.0, 50 Flow steps per generated image, expert residency, RTX 4090, PyTorch 2.5.1+cu124, external `flash_attn` absent, PyTorch SDPA `efficient,math`, query chunk 128.

## Results

| Arm | Generation calls | Flow steps per call | Aggregate ROI Flow steps | Wall time | Peak allocated | Peak reserved |
|---|---:|---:|---:|---:|---:|---:|
| Original HiR full AR | 1 | 50 | 50 | 760.4 s | 19.91 GiB | 21.98 GiB |
| Local AR | 20 | 50 | 1,000 | 1,100.8 s | 18.56 GiB | 20.28 GiB |

The local arm does **not** have the same aggregate iteration budget: 50 steps is held constant per generated image, not across the page. Its 20 independent ROI calls make the total sampling budget 20× the full arm, with additional prefill/encode/decode overhead. It is 44.8% slower wall-clock on this dense page while reducing peak allocated memory by 1.35 GiB (6.8%). The planner now splits oversized connected character components rather than dropping those boxes; the corrected damaged-source run planned 20 ROIs.

## Visual comparison and interpretation

See `comparison_before_full_local.png` for the three full pages and four identical damaged-box crops. Full and local both restore strokes in the selected crops. The local arm restricts where pixels can change, but adds ROI seams/gray protected overlays and is slower here. This real damaged page has no pixel-perfect restored ground truth; the visual pair is not enough to claim a quality win. For this dense page, use `auto`, which selects full. Use forced local on sparse pages when locality and lower peak memory matter.

## Failed six-round local-in-HSR experiment

We also tested the user-requested branch in which each of six HSR rounds is followed by a complete local redraw of **all** boxes in that round, and the locally edited image becomes the image context for the next HSR round. It ran to completion with `--ref_count 6 --ar-in-hsr local --no-stop-on-hsr-converged --hsr-local-roi-size 512`, 50 Flow steps per local call, seed 42, and peak allocated memory 18.97 GiB.

| Round | Boxes | ROIs | Local Flow tokens | Round time |
|---:|---:|---:|---:|---:|
| 1 | 127 | 20 | 24,832 | 1,058.2 s |
| 2 | 13 | 12 | 12,288 | 492.6 s |
| 3 | 77 | 19 | 22,528 | 1,011.2 s |
| 4 | 105 | 20 | 24,832 | 1,101.0 s |
| 5 | 70 | 16 | 19,456 | 845.7 s |
| 6 | 67 | 19 | 20,736 | 873.5 s |

The output `hsr_local_6rounds.png` is a clear failure: many gray standard-character tiles and rectangular editing artifacts appear across the page. The locally edited image becomes a misleading HSR input; synthetic gray character prompts are repeatedly re-detected as damage, and the error compounds across rounds. This experiment does **not** show that full HSR is worse; it shows that feeding local AR output back into text/box HSR is unsafe with the current conditioning design. Keep the frozen full HSR text/box trajectory for fair final AR comparisons.

## Source artifacts

- `before.png`, `hir_full_50step.png`, `local_50step.png`
- `hsr_local_6rounds.png` (failed branch, retained as negative result)
- `local_roi_plan.json`
- `comparison.json` (source and annotation hashes, settings, timings, peak memory)
- `crop_*_{before,full,local}.png`
