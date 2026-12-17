# Background repair branch: status and results

## 1. Current interfaces

- `survey_background.py`: remote VLM proposes non-text candidate boxes/captions; local contrast segmentation makes an initial pixel mask and text-protection mask. Proposed masks must be reviewed before a real-page manifest is marked `approved`.
- `background_repair.py`: loads per-region masks/captions/references; rejects unapproved manifests and any damage-mask overlap with protected text; executes traditional Telea, BAGEL fixed instruction, or BAGEL caption instruction.
- `repair_planner.py`: groups nearby character/background tasks into text, background, or mixed ROIs.
- `run_ar_conditioned_image(instruction=..., reference_image=...)`: passes repair caption and optional nearby intact-texture reference through BAGEL text/image context.
- `benchmarks/benchmark_background_repair.py`: exact-GT masked PSNR/SSIM, protected-text changed pixels, wall time and CUDA peak memory.

## 2. Synthetic first pass

`docs/validation/background_synthetic_4090/` contains 20 disjoint synthetic interior masks on the original rubbing, an exact intact-source GT, a text-protection mask, and the corrupted input. Masks are small interior shapes; outer page margin is excluded. The protection mask is based on adaptive local contrast connected components expanded by 3 px.

The first larger fill-mask set was discarded after review because it was a poor baseline for traditional texture repair. The current v5 set uses 20 smaller masks, 7,507 total masked pixels, and 20 intact reference regions.

## 3. Measured results so far

The 20-task CPU Telea baseline on v5 improved masked PSNR from 10.77 dB (corrupted input) to 10.98 dB; all protected pixels remained unchanged.

The RTX 4090 BAGEL-fixed arm completed (PyTorch 2.5.1+cu124, expert residency, 50 steps, seed 42):

| Method | Time | Masked PSNR | Masked SSIM | Protected changed pixels | Peak allocated |
|---|---:|---:|---:|---:|---:|
| Traditional Telea | 8.29 s | 10.975 dB | 0.2260 | 0 | 15.33 GiB |
| BAGEL fixed instruction | 1,119.35 s | 10.786 dB | 0.2170 | 0 | 17.95 GiB |
| BAGEL caption | not completed in the v5 run | — | — | — | — |

Additional remote synthetic experiments (`exp36h`, 6 cases: char/bg × small/medium/large) show the same ordering more strongly: Telea mean masked PSNR 12.078 dB vs Phase-B local 8.568 dB vs global-context 8.620 dB vs full-page 7.957 dB. Full-page masked compositing guarantees outside-mask pixels (0 changed) but keeps the full generation's interior PSNR; it costs ~715 s/case vs ~100 s for local ROI. Telea winning on these synthetic flat-fill damages is expected and must not be generalized to real character restoration. The 20-region v5 BAGEL-fixed result above remains the separate caption-protocol baseline.

The first BAGEL-caption attempt did not produce a summary row; treat it as incomplete, not a result. The synthetic protocol and artifacts are retained so the caption arm can be resumed independently without regenerating masks or rerunning the traditional/fixed arms.

## 4. Constraints before real-page use

- A VLM proposal is not an approved repair mask. Review the damage mask, character-protection mask, caption and reference on the actual source page.
- Keep outer-edge damage separate from interior background damage; white margin may be original boundary.
- The initial text-protection mask is conservative and still needs visual QA; nonzero protection coverage alone does not prove all strokes are protected.
- BAGEL background generation is an experiment. The small synthetic benchmark currently favors traditional inpainting on both time and masked PSNR/SSIM; do not route real pages to BAGEL-caption by default yet.
