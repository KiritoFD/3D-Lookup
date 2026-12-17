# UniHIR Adaptive Local AR protocol

Local AR consumes a cached final `text_merge`; it does not rerun DGL or HSR. The source image and annotations stay in the original pixel coordinate system until the ROI plan is created.

## Locked first-pass settings

- Frozen model weights; expert residency on one RTX 4090.
- 50 Flow timesteps, CFG text/image scales 1.0, timestep shift 3.0, seed 42.
- ROI candidates: 512² and 768²; planner may promote a group to 1024² to avoid clipping a character.
- Local VAE transform is exact-size and raises if it would resize. The generated PIL output must match the requested ROI dimensions.
- CLI `auto` is the default for cached annotations. `local` is a forced diagnostic mode; this dense 128-box page must route to full because its local cost is higher. Cached production inference is locked to 50 steps, so a short shape smoke cannot be mistaken for a restoration output.
- A monochrome source ROI gets a monochrome generated palette before compositing. This prevents the blue annotation overlay from bleeding into stone output; color source ROIs retain generated color. Each ROI uses a deterministic seed derived from the page seed and ROI index.
- Torch SDPA only; set `UNIHIR_SDPA_BACKENDS=efficient,math` to avoid installing or importing the external `flash_attn` package and to keep PyTorch's math backend available.
- Editable alpha is formed from the cached boxes with a 2 px expansion and 6 px feather. Pixels with zero alpha must remain bit-identical to the internal-domain source image.

## Run cached annotations

```bash
cd /root/Workspace/UniHIR
UNIHIR_SDPA_BACKENDS=efficient,math UNIHIR_SDPA_QUERY_CHUNK=128 UNIHIR_TIMING=1 \
  .venv/bin/python infer.py \
  --img_path examples/FS_12_159_2.jpg \
  --annotations-file examples/FS_12_159_2.txt \
  --model_path UniHIR --residency expert \
  --ar-mode auto --roi-size 512 --num_timesteps 50 \
  --seed 42 --save-debug --save_path results/local_ar_512
```

Use `--ar-mode auto` (default) to compare local Flow tokens plus a provisional 1,024-token-equivalent per ROI call against the actual transformed full-page token count plus one call. This coarse call-cost prior is deliberately explicit until enough 4090 profiles exist to fit the timing model. Use `--ar-mode full` for the same cached annotations through the shared full-page generator. Use `--ar-mode local` only when intentionally forcing ROI generation for a sparse-page experiment.

## Iterative local-HSR mode (no visual character hints)

```bash
UNIHIR_SDPA_BACKENDS=efficient,math UNIHIR_SDPA_QUERY_CHUNK=128 \
  .venv/bin/python infer.py \
  --img_path examples/FS_12_159_2_damaged_original.jpg \
  --model_path UniHIR --residency expert \
  --ref_count 6 --ar-in-hsr local --hsr-local-roi-size 512 \
  --no-stop-on-hsr-converged --num_timesteps 50 --seed 42 \
  --hsr-local-output-dir results/hsr_local_no_blue/rounds \
  --save_path results/hsr_local_no_blue
```

This experimental path performs a complete local redraw of every box after each HSR update. HSR sees the previous local result without blue boxes; local AR sees an unmarked ROI crop and receives target characters with ROI-pixel coordinates as text. Each round's `text_merge.txt`, `local_result.png`, `roi_plan.json`, unmarked condition crop, generation, and blended ROI are saved for audit. The earlier gray-tile six-round image is retained as a failed negative result only.

For a sparse cached annotation set, force local explicitly:

```bash
.venv/bin/python infer.py --img_path examples/FS_12_159_2.jpg \
  --annotations-file results/local_ar_p1_4090/sparse/annotations.txt \
  --model_path UniHIR --residency expert --ar-mode local --roi-size 512 \
  --num_timesteps 50 --seed 42 --save-debug --save_path results/sparse_local
```

## Paired single-character profile

```bash
UNIHIR_SDPA_BACKENDS=efficient,math UNIHIR_SDPA_QUERY_CHUNK=128 \
  .venv/bin/python -m benchmarks.bench_local_ar \
  --img-path examples/FS_12_159_2.jpg \
  --annotations-file examples/FS_12_159_2.txt \
  --model-path UniHIR --output-dir results/local_ar_p1 \
  --roi-sizes 512 768 --num-timesteps 50 --seed 42
```

The script reuses one annotation for both sizes and writes generated crops and `profile.csv`. Add `--include-full` to profile the 2048×1152 reference after the ROI runs. Compare AR-only elapsed time and peak allocated/reserved CUDA memory; do not compare these numbers with end-to-end DGL/HSR time. Full-page `auto` policy remains a provisional token/call-cost filter until broader paired 4090 profiles are collected.
