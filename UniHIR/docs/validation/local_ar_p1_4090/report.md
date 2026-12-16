# Adaptive Local AR — RTX 4090 validation

Machine: NVIDIA RTX 4090 24 GB, PyTorch 2.5.1+cu124. External `flash_attn` package is absent. Inference used `UNIHIR_SDPA_BACKENDS=efficient,math`, `UNIHIR_SDPA_QUERY_CHUNK=128`, frozen `expert` residency, seed 42 and 50 Flow steps. Cached annotations came from `examples/FS_12_159_2.txt`; DGL/HSR were not rerun. The planner delegates normalized-coordinate parsing to the original `AnnotationRenderer.parse_stepref_annotations`, including its integer conversion, 2 px expansion and overlap adjustment. The complete local 50-step result uses that corrected planner, ROI-specific deterministic seeds, and neutralized generated chroma for monochrome source crops.

## Paired single-box AR profile

| Input | Flow tokens | AR seconds | Peak allocated | Peak reserved | Output |
|---|---:|---:|---:|---:|---|
| 512×512 ROI | 1,024 | 93.724 | 17.816 GiB | 18.236 GiB | `roi_512.png` |
| 768×768 ROI | 2,304 | 94.104 | 18.042 GiB | 19.309 GiB | `roi_768.png` |
| 2048×1152 full page | 9,216 | 709.559 | 19.922 GiB | 22.684 GiB | `roi_full.png` |

The benchmark selects one box from the final merged annotation section, and uses that same box, model, prompt, seed and sampling steps for each arm. It measures AR-only time, not a character-quality comparison. The full-page math SDPA path required query chunking to fit this 4090 run. These first-run timings are profiling observations, not a general speed guarantee.

## Whole-page local pipeline smoke

The 4090 input snapshot is `source_4090_1600x900.jpg`. Its official cached final merge parsed to 128 boxes and planned 11 ROIs: one 1024² group to preserve all its connected boxes, plus ten 512² groups; total 14,336 Flow tokens. The complete local pipeline ran across all ROIs at 50 timesteps and wrote each ROI's original, annotated condition, raw generation, palette-matched output where needed, edit mask and blended output plus the full composite. Corrected full-resolution output is `FS_12_159_2_local.png`; inspect individual ROI predictions under `pipeline_50step_match/`. The separate sparse 50-step run is `FS_12_159_2_sparse_local.png`.

Pixel-integrity check compared the 1600×900 composite and the saved lossless PNG (inverted back to the internal domain) against the source image. Both had an empty changed-pixel bounding box outside the union of edit masks (`outside_composite=None`, `outside_saved_png=None`). The 50-step paired single-ROI outputs above validate the locked sampler on 512² and 768²; the 11-ROI whole-page result uses the same 50-step setting.

## Interpretation

The local path is executable on the target GPU without external FlashAttention, preserves requested tensor/output sizes, neutralizes blue-mask chroma on monochrome sources, and returns only pixels inside edit masks; cached AR results are saved as PNG so JPEG recompression cannot alter protected pixels. One 512/768 ROI used less dynamic memory and less AR time than the 2048×1152 reference in this measurement. The official page's local token estimate exceeds full-page tokens, so `auto` selects full for this dense page; `auto` is now the CLI default. The whole-page local result demonstrates inference/compositing, not that local predictions improve character quality; use auto/full for this dense page and reserve forced local for sparse pages.
