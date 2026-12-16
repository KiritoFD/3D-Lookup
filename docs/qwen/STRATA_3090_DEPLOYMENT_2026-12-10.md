# Strata / Qwen4-35B-A3B on 3090 — deployment record

Date: 2026-12-10  
Host: SSH alias `3090`, Ubuntu 20.04.6, RTX 3090 24 GiB (sm_86), NVIDIA driver 595.84, CUDA 13.5 Python toolkit; 251 GiB RAM; 4.3 TiB free workspace disk.

## Outcome

Strata Terminal 0.2.29 is installed and its signed feed was accepted. The original UD-IQ4_XS model shards, PLE shard, and visual projector are present and were reused rather than downloaded again. Strata prepared the 40-layer trunk view, expert pack, 40x256 expert profile, and MTP runtime.

The actual model server did **not** start. Strata's Qwen4 CUDA shape-engine 0.1.77 requires `GLIBC_2.34`, but this host has Ubuntu 20.04's glibc 2.31. The server ports 8000 and 8080 are not listening. Do not report a working API, model output, or tokens/s measurement.

## Verified model assets and preparation

The original files live under `/root/Workspace/qwen4-freetoken-mtp/runtime/models/qwen4/UD-IQ4_XS`. Strata uses its own directory at `/root/Workspace/StrataDeploy/data/models/qwen4-35b-a3b`; the two 32.0 GB model shards there are hard links to the originals (the same inode and bytes), not another copy. Its PLE file is recognized by Strata as the shared `UD-Q4_K_XL` Q4_K XL lookup shard, which is expected. No source GGUF or existing model file was renamed, overwritten, or deleted.

Strata's read-only `strata scan --verify sha` reported `verified: yes` for both shards. SHA-256 matched the Strata-pinned values:

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (PLE) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3018405b7b808dc4b4` |

The original visual projector was a valid GGUF with different naming and a different digest, so the model workflow fetched the exact supported `mmproj-BF16.gguf` (902,822,144 bytes) into Strata's model directory. Its `.done` marker was created by Strata's download/check path.

Strata then prepared:

- `trunk40-UD-IQ4_XS.gguf`, 19,922,402,432 bytes;
- `packs/qwen4-35b-a3b-ud-iq4_xs/dense.bin`, 809,652,736 bytes plus the expert/index/tokenizer pack data;
- `models/qwen4-35b-a3b/expert-profile-40x256.bin`, 81,944 bytes;
- `models/qwen4-35b-a3b/mtp-rt/`, the Qwen4 MTP runtime (including an 855,638,016-byte experts bank and 69,106,688-byte dense block).

The entire setup/download/prepare chain returned exit status 0. This establishes model preparation only, not inference.

## Launch configuration and failure evidence

The approved `strata launch --plan` configuration was:

```text
family=qwen4-35b-a3b
model=UD-IQ4_XS
context=32768
parallel=1
vision=on
MTP=on
access=local
port=8080
```

API authentication uses a generated 256-bit key in `/root/Workspace/StrataDeploy/data/strata-api.key` (mode 0600), supplied to Strata via `--api-key-env STRATA_API_KEY`. The key was never printed, included in the repo, or sent to the browser.

Strata Terminal installation evidence:

- Host identification: Linux x86_64, NVIDIA GeForce RTX 3090.
- Terminal: `strata 0.2.29 (build 0.1.78; python 3.12.15)`.
- Official terminal archive SHA-256 checked against the official install manifest.
- Official update feed signature accepted as Ed25519 key ID `5d1bc23abbeffd0d`.
- Selected GPU package: CUDA 13, shape `q4_lite`, version 0.1.77, which declares sm_86 and NVIDIA driver minimum 580.65; host driver 595.84 satisfies the driver gate.

Strata initially lacked this Qwen4-specific shape engine. The official current signed feed listed:

```text
strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda13.tar.gz
size=717974995
sha256=d158125045a892f4e403f633b00c272c32ff5de99dbc5c36f4581b9a098c7c41
```

The same named file was present in the current official GitHub release (v0.2.29). It was downloaded, checked against that signed-feed SHA-256, staged at the relative path expected by the verified feed, and passed to Strata's component installer. The installer refused to activate it after test-start failed:

```text
/lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.34' not found
```

Host libc is `Ubuntu GLIBC 2.31-0ubuntu9.9`. This is a real OS/runtime ABI incompatibility, not a missing pip package or an API-key error. The engine was not activated. No global libc, system packages, driver, or CUDA installation was changed.

## GPU/process state at stop

At the user's request, all work in this deployment attempt was stopped after checking the failure. No Strata/Qwen process remains. Neither TCP port 8000 nor 8080 is listening. GPU state after stopping:

```text
RTX 3090: 2411 MiB used, 21716 MiB free, 0% utilization
PID 514885: pre-existing DiT serving job, 2388 MiB
```

The DiT process predated this attempt and was deliberately left untouched. The remaining ~23 MiB driver/runtime usage is not an active Qwen allocation.

## Retained remote files

The following are intentionally preserved for diagnosis/retry:

- `/root/Workspace/StrataDeploy/feed/` — official signed terminal feed, signature, manifest, terminal archive and CUDA13 q4_lite engine archive;
- `/root/Workspace/StrataDeploy/data/` — private Strata runtime data, local API key, Qwen4 model links, projector, MTP runtime, prepared trunk and expert pack;
- `/root/.local/share/strata/terminal/0.1.78/` and `/root/.local/bin/strata` — verified Strata Terminal installation;
- `/root/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.json` and its runner script — generated launch profile;
- `/root/Workspace/qwen4-freetoken-mtp/runtime/models/qwen4/UD-IQ4_XS/` — original model shards, unchanged.

The failed engine was **not installed** under `/root/.local/share/strata/components`; the component query reported zero installed Qwen engines. `/root/Workspace/StrataBuild/src` was only a git clone attempt, contains no completed checkout/build, and no build process remains.

## Safe next step

Do not launch the current binary again on Ubuntu 20.04: it is known to fail on `GLIBC_2.34`. A compatible next attempt must use either:

1. an official Strata q4_lite CUDA13 build linked against glibc <= 2.31; or
2. a Strata source build made on this host with CUDA architecture 86 and the installed CUDA 13 toolkit, followed by the documented local-build registration/install flow.

The official source guide lists the direct build shape as:

```bash
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target strata -j8
```

This was **not** completed. The source clone was still blocked by GitHub network transfer; no CUDA shape-engine was compiled on this run. The user's stop request superseded further build/download attempts. After a compatible engine exists, install it with Strata's documented component mechanism, then run the same 32K/Vision/MTP profile and require: `strata components engines` reports it installed, Strata's generation-readiness check succeeds, authenticated `GET http://127.0.0.1:8080/v1/models` returns the expected Qwen4 model ID, and an authenticated small text completion succeeds before changing the project API client.

Do not claim the RTX 5080 article's 150–177 tok/s for this 3090; no inference throughput was measured.
