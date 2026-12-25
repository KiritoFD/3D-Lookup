# Qwen4 on 3090 · 实测日志 / 2026-12-07

## Host

- SSH alias: `3090` (`10.176.54.42:10321`).
- RTX 3090, 24,576 MiB, compute capability sm_86, driver 595.84.
- 2 × Intel Xeon Silver 4210R, 20 physical cores, two NUMA nodes; GPU on NUMA node 1.
- Total RAM 251 GiB. Host filesystem 7.3 TiB with 4.5 TiB available at checkpoint download finish.
- Installed vLLM 0.34.0, PyTorch 2.14.0+cu130, Transformers 5.22.2; vLLM and CUDA imports succeed.

## Official ModelScope snapshot

- Repo `Qwen/Qwen4-35B-A3B` downloaded **directly by ModelScope CLI** with `--model`, `--local_dir`, `--max-workers 8`.
- Revision fixed as `04cbdb17f3178938b2528c7056c7115056fa285c`.
- `/root/Workspace/3D-Lookup/models/Qwen4-35B-A3B` has all 33 `.safetensors` shards, `config.json`, and `model.safetensors.index.json`; the CLI logged `Snapshot ready` and exited.
- Index reports total weight bytes `113646523896`; disk usage `106G` (decimal-vs-binary difference).
- Config: architecture `Qwen4MoeForConditionalGeneration`, model type `qwen4_moe`; 40 layers, 256 routed experts, top-8. Inspected layer-0 expert tensor shapes: `gate_up_proj [256,1024,2048]`, `down_proj [256,2048,512]`, BF16. MTP routed expert tensors exist in BF16.

## Runtime compatibility

- vLLM 0.34.0 wheel contains Qwen4Exp model kernels and BF16 PLE CPU-offload implementation, but not the `qwen4_moe` Transformers alias or `Qwen4MoeForConditionalGeneration` model alias expected by this official checkpoint.
- The no-Docker compatibility patch is written at `deploy/3090/patch-vllm-qwen4.py`. Its vLLM config conversion and vLLM model registry alias were tested; vLLM `get_config()` successfully returns `Qwen4ExpConfig` for the official local snapshot.
- **Not yet tested:** runtime construction, AutoProcessor, model weights loading, compressed-tensors WNA16/Marlin loading, real decode, PLE offload, tool parsing, or concurrency.
- A CPU-only alias was added to Transformers’ Qwen4Exp AutoConfig mapping in the current deployment patch and still needs a smoke test in the isolated environment.

## Quantization/deployment state

- Official source snapshot retained. No output W4A16 weights have been generated.
- A first draft quantizer exists at `deploy/3090/quantize_qwen4_w4a16.py`; it requires critical review and fake-checkpoint round-trip tests before touching the full 106 GiB source. In particular, core-only versus optional MTP expert masks, compressed-tensors scale/shape key contract, quantization target config, BF16 PLE hardlinks, accurate `metadata.total_size`, and actual vLLM expert loader key names must all match.
- No Docker installed or used. No model API started; no performance/concurrency claims measured.
- Current UI lint/build pass locally. Full Python CPU/remote tests and browser smoke remain to be run after the code bundle is synced.

Update this log when a command finishes and include exact command, exit code, hardware peak metrics, and path to its log. Do not mark ModelScope download complete as inference-ready.
