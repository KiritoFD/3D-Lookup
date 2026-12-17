# Text + background local repair

This adds non-text damage as an explicit repair-task branch. It does not alter the frozen HiR weights or claim that BAGEL is already validated for texture inpainting.

## Repair task manifest

`background_manifest.json` records source dimensions, a full-resolution text-protection mask, and per-region id/category/instruction/exact damage-mask path/reference bbox. Accepted region categories are `stain_noise`, `background_loss`, `crack`, `edge_break`, and `mixed`. A VLM survey writes `status: review_required`; edit it to `approved` only after inspecting each mask, caption, reference and page-edge decision. The loader fails on unapproved manifests, empty/out-of-bounds masks, duplicate IDs, or any damage-mask overlap with protected text.

The survey first proposes candidate boxes using the remote VLM, then clips the candidate segmentation using a conservative glyph-protection mask formed from local contrast connected components. White page margin is excluded by the prompt and page-edge damage is not auto-approved. False positive mask pixels are a stop condition: inspect `*_survey.png` previews before setting the manifest status to approved.

## Repair branches

- **Text ROI:** current BAGEL/HiR text prompt and character boxes.
- **Background ROI:** exact non-text mask + local damage caption/reference, using OpenCV Telea as the traditional baseline or BAGEL with fixed/caption instruction.
- **Mixed ROI:** `plan_joint_repairs()` groups nearby text/background tasks; `run_joint_repairs()` combines the rendered text hint and background mask into one BAGEL call, while only the corresponding edit alpha is pasted back.

Background masks that intersect protected text fail before generation. Mixed jobs permit the text branch to edit its annotated damaged character while still excluding all non-target text from the background alpha. Unmarked pixels are copied exactly from source.

## Controlled experiment

First create a 20-task synthetic damage set from intact stone texture. This gives exact GT and tests the evaluator without treating a model-generated image as truth:

```bash
.venv/bin/python -m benchmarks.make_synthetic_background_set \
  --image examples/FS_12_159_2.jpg \
  --output-dir results/background_synthetic_20 --count 20 --seed 42
```

Then run traditional, BAGEL-fixed, and BAGEL-caption on the same source, masks, protected-text mask, reference boxes, 50 steps and seed:

```bash
UNIHIR_SDPA_BACKENDS=efficient,math UNIHIR_SDPA_QUERY_CHUNK=128 \
  .venv/bin/python -m benchmarks.benchmark_background_repair \
  --image results/background_synthetic_20/corrupted.png \
  --manifest results/background_synthetic_20/background_manifest.json \
  --model UniHIR --output results/background_synthetic_20/ablation \
  --methods traditional bagel_fixed bagel_caption --num-timesteps 50 --seed 42
```

Metrics: masked PSNR/SSIM against synthetic GT, exact changed-pixel count on protected text, wall time, and peak allocated/reserved CUDA memory. Real VLM-proposed masks are a separate review set; do not score real uncertain restoration by invented ground truth. Full-page HiR vs local AR on the original damaged source is reported separately in `docs/validation/paired_original_20261216/report.md`.
