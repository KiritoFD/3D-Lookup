# UniHIR repair experiments

Living index for the local-AR and background-repair work. Experiment state and claims are kept separate: “completed generation” does not imply “quality win.” Each comparison records the source image, annotation/ROI set, sampler steps, number of calls, and pixel-protection check.

## A. Local AR on cached final annotations

### A1. Full-page reference vs local ROIs

- Source: actual damaged `FS_12_159_2_damaged_original.jpg`, 1836×1033.
- Same frozen final HSR `text_merge`: 128 boxes; 50 Flow steps per generated image; seed 42.
- Full: 1 call, 50 aggregate Flow steps, 760.4 s, 19.91 GiB peak allocated.
- Local: 20 ROI calls, 1,000 aggregate ROI Flow steps, 1100.8 s, 18.56 GiB peak allocated.
- Local is slower on this dense page; `auto` routes it to full. This is not a matched aggregate sampling budget and has no exact restored-image GT.
- Evidence: [paired report](../validation/paired_original_20261216/report.md), [before/full/local montage](../validation/paired_original_20261216/comparison_before_full_local.png).

### A2. Hint-color ablation

- Four-arm 4094 run: blue fill, black outline, blue outline, unmarked crop; 20 identical ROIs, 50 steps each; GPUs 2/3.
- Same-fill RGB pair: blue fill vs black fill, identical geometry/opacity/white border/ROI/seed/steps; GPUs 2/3.
- All arms preserve pixels outside edit masks exactly. Black fill does not reduce time or peak memory. Visual local tiling artifacts remain, so no black/blue quality winner is established.
- Evidence and CSVs: [hint protocol and results](blue_vs_black.md), [`blue_fill` vs `black_fill` montage](../validation/blue_black_local_4094/black_fill_pair/side_by_side.png), [four-arm montage](../validation/blue_black_local_4094/results/hint_arm_full_pages_4arm.png), [four-arm summary CSV](../validation/blue_black_local_4094/results/summary_4arm.csv).

### A3. Six-round feedback experiments

- Gray standard-character hint fed back into HSR: completed and failed with large rectangular gray tiles.
- No-blue/no-standard-glyph input with text-only target coordinates: six rounds completed, but still produced rectangular tile artifacts. The intermediate HSR text/box set repeated unchanged at 105 boxes/15 ROIs; no mask color alone fixes the AR patch artifact.
- Evidence: [iteration status and failure analysis](iterative_local_hsr.md), [round 6 full page](../validation/hsr_local_noblue_v2/round_06.png), [unmarked ROI condition](../validation/hsr_local_noblue_v2/round_06_roi_000/annotated_condition.png).
- Decision: do not treat the iterative feedback path as a quality improvement. Any next local-quality iteration must change the generation/edit architecture, not merely the mask color.

### A4. Full-page box-color ablation, Phase A/B latent inpainting, P0 & P1 summary

- Full AR blue vs black fill (`FS_12_159_2.jpg`, 128 boxes, 50 steps): `full_blue` (764.73 s) removed all boxes naturally; `full_black_fill` (758.49 s) failed to erase black boxes and left 128 white-background boxes after inversion.
- Local AR Phase A (`roi_size=768, context=96`, trained prompt + tone alignment) + Phase B (`M_latent` MaxPool+1-token dilation + `M_pixel` composite): 1015.32 s, 18.39 GiB peak, 479,850 changed pixels, zero edge-box artifacts and zero outside-mask changes.
- P0 Caption sensitivity (4 arms, fixed image/mask/seed): `D_wrong_char` stayed visually identical to `A_original` (`MAE = 2.389`), confirming the frozen model does not follow text character overrides over the visual glyph hint.
- P1 2-GPU LoRA + `MaskAdapter` smoke (160 steps on `FS_12_138_2.jpg`, evaluated on held-out `FS_12_159_2.jpg` without blue boxes): `large_patch` (10,201 px) improved from `4.765 dB` to `10.927 dB` (vs Telea `8.825 dB`), `boundary_jump` dropped from `99.406` to `4.137`. P2 training is paused until multi-stele 3D paired data is sufficient.
- Pipeline & 3D-Lookup integration design: [local_and_3d_pipeline_design.md](local_and_3d_pipeline_design.md).
- 36-hour controlled validation plan (A/B/C/D/E1/E2 + routing curve): [36h_local_ar_plan.md](36h_local_ar_plan.md).
- Tiled AR controlled experiment (T0/T1/T2/T3, full-tile generation without mask paste-back): [tiled_ar_plan.md](tiled_ar_plan.md).
- 24-hour causal ablation (R1-R6, Global KV + Tiled Flow, $\hat{z}_0$ trajectory): [24h_causal_and_global_kv_plan.md](24h_causal_and_global_kv_plan.md).

## B. Background-repair branch

- Separate task manifest, full text-protection mask, reviewed damage mask, damage class, caption, and reference texture.
- Traditional Telea and BAGEL fixed/caption baselines are implemented; a small synthetic GT set exists.
- On synthetic set v5, traditional: 10.975 dB masked PSNR / 0.226 SSIM in 8.29 s; BAGEL fixed: 10.786 dB / 0.217 SSIM in 1119.35 s; both preserved protected pixels. Caption arm is explicitly incomplete.
- Evidence: [background branch report](background_branch.md), [protocol](../background_repair_protocol.md), [synthetic set](../validation/background_synthetic_4090/).

## C. 4094 multi-GPU execution

- `4094` passwordless SSH alias, four RTX 4090s; `/root/Data` read-only; `/root/Test` writable.
- Workspace migrated to `/root/Test/UniHIR`; model weights are under `/root/Test/UniHIR/UniHIR`.
- `benchmarks/multigpu_local_ar.py` uses one frozen single-GPU model copy per worker and balances independent ROI jobs across GPUs. It was verified on GPUs 2/3 with a 50-step two-ROI run.
- Environment, disk, commands, and smoke result: [4094 multi-GPU report](../4094_multigpu.md).

## D. Experiment rules

1. HSR rounds and Flow sampler steps are different budgets; always state both.
2. For N ROIs, “50 steps” means 50 steps per ROI, i.e. 50×N aggregate ROI Flow steps.
3. Only compare arms with identical damaged source, cached annotations, ROI plan, ROI seeds, CFG and sampler settings.
4. Verify saved-image pixels outside the union of edit masks, not only the in-memory composite.
5. Real damaged pages have no pixel-perfect restoration GT; report visual review separately from synthetic masked PSNR/SSIM.
6. Keep failed generations as negative controls; never present short-step shape-smoke output as a restoration result.
