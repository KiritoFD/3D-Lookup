# 4094 multi-GPU workspace

## Host and storage

- SSH alias: `4094` (configured in `~/.ssh/config`; host `10.176.54.16:40301`, root, passwordless key).
- GPUs: 4 × NVIDIA GeForce RTX 4090 24 GB. At migration time GPU 0/1 were occupied by other workloads; GPU 2/3 were free.
- Container paths:
  - `/root/Data`: read-only shared data mount, 2.5 TB free on the underlying 3.5 TB NVMe filesystem.
  - `/root/Test`: writable work directory, same 2.5 TB free.
  - `/` overlay: 1.4 TB free.
- Workspace migrated to `/root/Test`; UniHIR code is `/root/Test/UniHIR`, model weights are `/root/Test/UniHIR/UniHIR` (28 GB copied from 4090).

## Runtime

- Python 3.12.3, PyTorch 2.11.0+cu130, torchvision.
- Installed with `--break-system-packages`: `transformers==4.49.0`, `tokenizers==0.21.4`, `huggingface-hub==0.36.2`, `accelerate==1.10.0`, `safetensors==0.4.5`, OpenCV headless, scikit-image, einops, timm, fonttools, sentencepiece, protobuf, pytest.
- Use system `python3`; no venv (container lacks `ensurepip`).
- Attention is PyTorch SDPA; external `flash_attn` is not installed.

## Multi-GPU strategy

UniHIR's `residency=expert` is a single-GPU resident model. For independent ROI/page work, use **data-parallel single-GPU workers**: one process per GPU, each with its own `CUDA_VISIBLE_DEVICES`, then merge results.

For a single page's local AR ROI set, use:

```bash
cd /root/Test/UniHIR
UNIHIR_SDPA_BACKENDS=efficient,math UNIHIR_SDPA_QUERY_CHUNK=128 \
python3 -m benchmarks.multigpu_local_ar \
  --image examples/FS_12_159_2.jpg \
  --annotations-file docs/validation/multigpu_smoke.txt \
  --model-path UniHIR \
  --output-dir /root/Test/results/multigpu_run \
  --gpus 2,3 --roi-size 512 --num-timesteps 50 --seed 42
```

`multigpu_local_ar.py` balances ROI costs across the specified GPU workers, loads one frozen model per GPU, generates each ROI in its own process, and merges with the same exclusive edit masks as the single-GPU path. Only list GPUs that are actually free; check with `nvidia-smi`.

## Verification

- `python3 -m pytest -q tests/test_local_ar.py tests/test_background_repair.py`: 29 passed on 4094.
- Model load smoke on GPU 2: expert residency loaded 15.33 GiB, no external `flash_attn`.
- Multi-GPU ROI smoke succeeded on GPU 2/3 with two distant ROIs, one worker per GPU, 1 step each; both workers loaded independently and the master merged them into `final.png` (worker generation ~61s / ~70s).
- Locked 50-step multi-GPU run also succeeded on GPU 2/3: two workers generated one 512² ROI each in 89.4s / 90.0s concurrently, then merged into `/root/Test/results/multigpu_50step/final.png`. The two GPUs therefore run in parallel rather than serially.
