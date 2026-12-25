"""Production Serving Engine for Stele Stage3-v3 + Qwen-Image 256² BF16 NoViT.

Two-GPU Low-VRAM Layout (leaves GPU 2/3 & existing GPU 0/1 jobs completely untouched):
  - GPU 1 (resident frontend, ~3.2 GB new VRAM):
      * Reuses resident AutoHDR det_model TCP daemon (127.0.0.1:12348, 0 MB new VRAM)
      * Resident AutoHDR reg_model subprocess pinned to GPU 1 (~1.44 GB)
      * Resident YD-Net V7.1 P5 final_refine (61 MB) + Renderer R1s
      * Resident RegionUNetV2 V2_D_full (6.4 MB) + CharDmgV2 C4_convnext_t_y_yd (107 MB)
  - GPU 0 (per-page CPU Pinned-RAM swap, peak ~15.8 GB < 18.7 GB free, 0 MB when idle):
      * Qwen3-VL-NoViT BF16 (15.1 GB) <-> Qwen-Image 256² BF16 DiT (merged LoRA, 14.0 GB) + VAE (0.65 GB)
  - CPU (~35 GB RAM out of 209 GB free):
      * Full Taisho T01-T32 4-gram index (1,674 sutras) + Top-5 prob-weighted Banded SW + Taisho x YD gap recovery
      * Pinned CPU storage for NoViT & DiT+VAE between swaps
  - Remote 3090 VLM (optional, http://127.0.0.1:18148/v1/chat/completions):
      * Constrained Gate 1 (confidence-gated B8 on unaligned cells where p1 < 0.55)
      * Constrained Gate 2 (swap-invariant closed-choice conflict arbiter where taisho not in top-3 & p1 >= 0.30)
      * Gracefully degrades to 0-VLM fast mode if unreachable.

Endpoints (default http://127.0.0.1:18256):
  GET  /health  -> live VRAM, loaded models, uptime, VLM reachability
  POST /restore -> {"image_path": "...", "mode": "v3b"|"v3a"|"fast", "out_dir": "...", "return_base64": false}
"""
from __future__ import annotations

import argparse
import atexit
import base64
import gc
import io
import json
import math
import os
import pickle
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Ensure correct import precedence (hsr50_bf16_1224/code has write_qwen_inputs)
for p in (
    "/root/bagel_exp/stele_v71/release",
    "/root/bagel_exp/ggl_exp/region_exp",
    "/root/bagel_exp/ggl_exp/region_exp/v2_exp",
    "/root/bagel_exp/ggl_exp/char_fullres_exp",
    "/root/bagel_exp/ggl_exp/char_fullres_exp/v2",
    "/root/bagel_exp/cbeta_taisho_full",
    "/root/bagel_exp/AutoHDR",
    "/root/bagel_exp",
    "/root/Test",
    "/root/bagel_exp/qimg21-pkgs",
    "/root/bagel_exp/hsr50_bf16_1224/code",
):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import (
    AutoencoderKLQwenImage21,
    FlowMatchEulerDiscreteScheduler,
    QwenImage21Transformer2DModel,
)
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_train_v3 import load_turbo_sigmas
from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import composite_outputs
from benchmarks.stele_joint_eval.repair_boxes import apply_image_policy
from benchmarks.stele_joint_eval.run_hirbench_stage3 import (
    _trad_eq,
    fuse_det_and_dgl_boxes,
    write_qwen_inputs,
)
import build_and_bench_full_taisho as bt
import precompute_yd as pyd
import train_char_dmg_fullres as cf
import train_char_dmg_v2 as cfv2
import train_region_v2 as rv2

# Locked zero-leak Stage3-v3 hyperparameters
W_V2D = 0.10
THR_DET = 0.505
GATE1_P1 = 0.55
GATE2_P1 = 0.30
GATE2_CONF = 0.85


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def _iou(a: list[int] | list[float], b: list[int] | list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _pool_map(prob_map: np.ndarray, bbox: list[int], orig_hw: tuple[int, int]) -> tuple[float, float]:
    if prob_map.ndim == 3:
        prob_map = prob_map[0]
    H, W = orig_hw
    mh, mw = prob_map.shape
    x1 = max(0, min(mw - 1, int(round(bbox[0] * mw / W))))
    y1 = max(0, min(mh - 1, int(round(bbox[1] * mh / H))))
    x2 = max(x1 + 1, min(mw, int(round(bbox[2] * mw / W))))
    y2 = max(y1 + 1, min(mh, int(round(bbox[3] * mh / H))))
    sub = prob_map[y1:y2, x1:x2]
    return float(sub.mean()), float(sub.max())


def _merge_lora_bf16(transformer: torch.nn.Module, lora_path: Path, alpha: float = 32.0) -> int:
    sd = load_file(str(lora_path), device="cpu")
    applied = 0
    for k in sorted(sd.keys()):
        if k.endswith(".lora_A.weight"):
            pref = k[: -len(".lora_A.weight")]
            bk = f"{pref}.lora_B.weight"
        elif k.endswith(".lora_A"):
            pref = k[: -len(".lora_A")]
            bk = f"{pref}.lora_B"
        else:
            continue
        mod = transformer.get_submodule(pref)
        A = sd[k].float()
        B = sd[bk].float()
        rank = A.shape[0]
        delta = (B @ A) * (float(alpha) / float(rank))
        w = mod.weight.data
        mod.weight.data = (w.float() + delta.to(device=w.device, dtype=torch.float32)).to(dtype=w.dtype)
        applied += 1
    if applied <= 0:
        raise RuntimeError(f"Zero LoRA layers merged from {lora_path}")
    return applied


def _clone_pkv(base: DynamicCache, bs: int) -> DynamicCache:
    c = DynamicCache()
    for li, lay in enumerate(base.layers):
        c.update(
            lay.keys.expand(bs, -1, -1, -1).contiguous(),
            lay.values.expand(bs, -1, -1, -1).contiguous(),
            li,
        )
    return c


def _query_gpu_vram() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 5:
                rows.append({
                    "gpu": int(parts[0]),
                    "used_mib": int(parts[1]),
                    "free_mib": int(parts[2]),
                    "total_mib": int(parts[3]),
                    "util_pct": int(parts[4]),
                })
        return rows
    except Exception:
        return []


# ---------------------------------------------------------------------------
# AutoHDR Wrappers (GPU 1 safe — zero cross-device CUDA IPC!)
# ---------------------------------------------------------------------------
def _letterbox(img: np.ndarray, new_shape: int = 2048, stride: int = 2048):
    shape = img.shape[:2]
    r = min(new_shape / shape[0], new_shape / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = (new_shape - new_unpad[0]) % stride / 2.0, (new_shape - new_unpad[1]) % stride / 2.0
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, (dw, dh)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.2) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ai = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        ao = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        order = order[1:][inter / (ai + ao - inter + 1e-9) <= iou_thr]
    return keep


def call_autohdr_det_tcp(
    raw_rgb: np.ndarray, port: int = 12348, img_size: int = 2048, conf: float = 0.45, iou_thr: float = 0.2
) -> list[dict[str, Any]]:
    """Call resident AutoHDR det_model TCP server (127.0.0.1:12348 on GPU 1) using CPU tensors (zero IPC issues)."""
    inv = 255 - raw_rgb
    gray3 = np.asarray(Image.fromarray(inv).convert("L").convert("RGB"))
    img0 = gray3[:, :, ::-1].copy()
    h0, w0 = img0.shape[:2]
    padded, r, (dw, dh) = _letterbox(img0, img_size, stride=2048)
    x = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
    # Send CPU half tensor + device="cuda" so det_model moves it onto its own GPU cleanly
    t = (torch.from_numpy(x).unsqueeze(0).float() / 255.0).half()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(120)
    sock.connect(("127.0.0.1", port))
    try:
        def _send(obj):
            b = pickle.dumps(obj)
            sock.sendall(len(b).to_bytes(4, "big") + b)

        def _recv():
            hdr = b""
            while len(hdr) < 4:
                chunk = sock.recv(4 - len(hdr))
                if not chunk:
                    raise EOFError("det_model closed connection")
                hdr += chunk
            n = int.from_bytes(hdr, "big")
            buf = bytearray()
            while len(buf) < n:
                chunk = sock.recv(min(65536, n - len(buf)))
                if not chunk:
                    raise EOFError("det_model truncated response")
                buf.extend(chunk)
            return pickle.loads(bytes(buf))

        _send({"x": torch.device("cuda:0"), "mode": 1})
        _ = _recv()
        _send({"x": t, "mode": 2})
        out_t = _recv()["tensor"]
    finally:
        sock.close()

    out = out_t[0].float().cpu().numpy()
    if out.ndim == 1:
        out = out[None, :]
    scores = out[:, 4].copy()
    keep_c = scores >= conf
    out = out[keep_c]
    scores = scores[keep_c]
    if len(out) == 0:
        return []
    cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - dw) / r, 0, w0)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - dh) / r, 0, h0)
    keep = _nms_xyxy(boxes, scores, iou_thr=iou_thr)
    return [{"bbox": [float(v) for v in boxes[i]], "score": float(scores[i])} for i in keep]


class ResidentRegModel:
    """AutoHDR reg_model subprocess strictly pinned to a single physical GPU (e.g. GPU 1), crash-safe."""

    def __init__(self, executable_path: str, vocab_path: str, gpu_index: int = 1):
        self.executable_path = executable_path
        self.vocab = Path(vocab_path).read_text(encoding="utf-8").splitlines()
        self.gpu_index = gpu_index
        self.process: subprocess.Popen | None = None
        self._lock = threading.Lock()
        atexit.register(self.cleanup)

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_index)
        self.process = subprocess.Popen(
            [self.executable_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        threading.Thread(target=self._drain_stderr, args=(self.process.stderr,), daemon=True).start()
        print(f"[GPU {self.gpu_index}] Started resident AutoHDR reg_model (PID={self.process.pid})", flush=True)

    @staticmethod
    def _drain_stderr(pipe) -> None:
        try:
            for _ in pipe:
                pass
        except Exception:
            pass

    def _infer_tensor(self, x_cpu: torch.Tensor) -> torch.Tensor:
        if self.process is None or self.process.poll() is not None:
            self.start()
        assert self.process and self.process.stdin and self.process.stdout
        data = pickle.dumps({"tensor": x_cpu, "device": "cuda"})
        self.process.stdin.write(len(data).to_bytes(4, "big"))
        self.process.stdin.write(data)
        self.process.stdin.flush()
        hdr = self.process.stdout.read(4)
        if not hdr or len(hdr) < 4:
            self.cleanup()
            raise EOFError("reg_model exited unexpectedly")
        n = int.from_bytes(hdr, "big")
        out_b = self.process.stdout.read(n)
        return pickle.loads(out_b)["tensor"].cpu()

    def recognize_crops(self, char_ims: list[np.ndarray], bs: int = 32) -> tuple[list[list[str]], list[list[float]]]:
        if not char_ims:
            return [], []
        imgs_crop = []
        for im in char_ims:
            if im.ndim == 3:
                im = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
            h, w = im.shape[:2]
            if h <= 0 or w <= 0:
                imgs_crop.append(np.full((96, 96), 127, dtype=np.uint8))
                continue
            if h > w:
                nh, nw = 96, max(1, round(w * 96 / h))
            else:
                nh, nw = max(1, round(h * 96 / w)), 96
            rs = cv2.resize(im, (nw, nh))
            x0, y0 = round((96 - nw) / 2), round((96 - nh) / 2)
            crop = cv2.copyMakeBorder(rs, y0, 96 - nh - y0, x0, 96 - nw - x0, cv2.BORDER_CONSTANT, value=127)
            imgs_crop.append(crop)
        arr = np.asarray(imgs_crop, dtype=np.float32) / 255.0
        pred_chars, pred_probs = [], []
        with self._lock:
            for st in range(0, len(arr), bs):
                x = torch.from_numpy(arr[st : st + bs][:, None, :, :])
                try:
                    logits = self._infer_tensor(x)
                except Exception:
                    self.start()
                    logits = self._infer_tensor(x)
                sm = F.softmax(logits.float(), dim=1)
                vals, idxs = torch.topk(sm, 10, dim=1)
                for v, ix in zip(vals, idxs):
                    pred_chars.append([self.vocab[int(k)] for k in ix])
                    pred_probs.append([float(z) for z in v])
        return pred_chars, pred_probs

    def cleanup(self) -> None:
        if self.process is not None:
            try:
                self.process.terminate()
                self.process.wait(timeout=3)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass
            self.process = None


# ---------------------------------------------------------------------------
# Stage 3 Top-5 Prob-Weighted DP + Taisho x YD Gap Recovery + Constrained VLM
# ---------------------------------------------------------------------------
def _banded_sw_top5(cell_obs: list[dict], text: str, band: int = 70):
    n, m = len(cell_obs), len(text)
    if n == 0 or m == 0:
        return 0.0, []
    pos: dict[str, list[int]] = {}
    for j, ch in enumerate(text):
        pos.setdefault(ch, []).append(j)
    votes: Counter = Counter()
    for i, ob in enumerate(cell_obs):
        c1 = ob["top1"]
        if c1 and c1 in pos:
            w = 2 if ob["p1"] >= 0.4 else 1
            for j in pos[c1]:
                votes[(j - i) // 8] += w
    center_d = votes.most_common(1)[0][0] * 8 if votes else 0
    j_lo = [max(1, i + center_d - band) for i in range(n + 1)]
    j_hi = [min(m, i + center_d + band) for i in range(n + 1)]
    score: list[dict[int, float]] = [{} for _ in range(n + 1)]
    back: list[dict[int, int]] = [{} for _ in range(n + 1)]
    best_val, best_i, best_j = 0.0, 0, 0
    for i in range(1, n + 1):
        ob = cell_obs[i - 1]
        t5, p1, dmg = ob["t5_map"], ob["p1"], ob["c4_prob"]
        if dmg >= 0.80 or p1 < 0.15:
            mis_pen, gap_c = -0.35, -1.6
        elif p1 >= 0.70 and dmg < 0.40:
            mis_pen, gap_c = -3.4, -2.4
        else:
            mis_pen, gap_c = -1.8, -2.1
        gap_t = -2.2
        prow, srow, brow = score[i - 1], score[i], back[i]
        for j in range(j_lo[i], j_hi[i] + 1):
            tj = text[j - 1]
            pr = t5.get(tj, 0.0)
            if pr > 0.0:
                d_sc = (3.4 if p1 >= 0.50 else 2.8) if tj == ob["top1"] else (1.2 + 2.2 * pr)
            else:
                d_sc = mis_pen
            d_v = prow.get(j - 1, 0.0) + d_sc
            u_v = prow.get(j, 0.0) + gap_c
            l_v = srow.get(j - 1, 0.0) + gap_t
            val, dr = d_v, 1
            if u_v > val:
                val, dr = u_v, 2
            if l_v > val:
                val, dr = l_v, 3
            if val > 0.0:
                srow[j] = val
                brow[j] = dr
                if val > best_val:
                    best_val, best_i, best_j = val, i, j
    pairs = []
    i, j = best_i, best_j
    while i > 0 and j > 0:
        dr = back[i].get(j, 0)
        if dr == 0:
            break
        if dr == 1:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dr == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return best_val, pairs


def _make_normal_rgb(d_half: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    d = np.clip(d_half.astype(np.float32), -0.5, 3.5)
    ds = cv2.GaussianBlur(d, (0, 0), 0.9)
    gy, gx = np.gradient(-ds * 5.0)
    nx, ny = -gx, -gy
    inv = 1.0 / (np.sqrt(nx * nx + ny * ny + 1.0) + 1e-8)
    nrgb = np.stack([nx * inv, ny * inv, inv], axis=-1)
    u8 = np.clip((nrgb * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return cv2.resize(u8, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)


def _encode_jpeg_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_strip_panel(
    raw_rgb: np.ndarray, norm_rgb: np.ndarray, bbox: list[int],
    ref_a: np.ndarray | None = None, ref_b: np.ndarray | None = None,
) -> str:
    H, W = raw_rgb.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    bw, bh = max(12, x2 - x1), max(12, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    sw, sh = int(round(bw * 1.9)), int(round(bh * 3.4))
    gx1, gy1 = max(0, int(round(cx - sw / 2))), max(0, int(round(cy - sh / 2)))
    gx2, gy2 = min(W, int(round(cx + sw / 2))), min(H, int(round(cy + sh / 2)))
    th = 256
    tw = max(96, int(round((gx2 - gx1) * th / max(1, gy2 - gy1))))
    raw_im = Image.fromarray(raw_rgb[gy1:gy2, gx1:gx2]).resize((tw, th), Image.Resampling.BILINEAR)
    nrm_im = Image.fromarray(norm_rgb[gy1:gy2, gx1:gx2]).resize((tw, th), Image.Resampling.BILINEAR)
    rx1 = int(round((x1 - gx1) * tw / max(1, gx2 - gx1)))
    ry1 = int(round((y1 - gy1) * th / max(1, gy2 - gy1)))
    rx2 = int(round((x2 - gx1) * tw / max(1, gx2 - gx1)))
    ry2 = int(round((y2 - gy1) * th / max(1, gy2 - gy1)))
    for im in (raw_im, nrm_im):
        ImageDraw.Draw(im).rectangle([rx1, ry1, rx2, ry2], outline=(255, 60, 60), width=2)
    panels = [raw_im, nrm_im]
    if ref_a is not None or ref_b is not None:
        rw = 112
        col_im = Image.new("RGB", (rw, th), (24, 24, 24))
        dr = ImageDraw.Draw(col_im)
        for idx_r, (ref, lbl) in enumerate(((ref_a, "A"), (ref_b, "B"))):
            y0 = 10 + idx_r * 124
            if ref is not None:
                col_im.paste(Image.fromarray(ref).resize((96, 96), Image.Resampling.BILINEAR), (8, y0 + 14))
            dr.text((8, y0), f"Ref {lbl}" + ("" if ref is not None else " (none)"), fill=(255, 220, 80))
        panels.append(col_im)
    canvas = Image.new("RGB", (sum(im.width for im in panels) + 8 * (len(panels) - 1), th), (16, 16, 16))
    xc = 0
    for im in panels:
        canvas.paste(im, (xc, 0))
        xc += im.width + 8
    return _encode_jpeg_b64(canvas)


# ---------------------------------------------------------------------------
# Zero-Copy Read-Only Pinned CPU <-> GPU Swapper
# ---------------------------------------------------------------------------
class PinnedReadOnlySwapper:
    """Keep frozen BF16 weights pinned in CPU RAM:
      - swap_in():  async PCIe DMA CPU -> GPU (~1.0-1.5s for 15 GB)
      - swap_out(): zero-copy instant pointer restore back to CPU (~0.02s, frees 100% GPU VRAM!)
    """

    def __init__(self, module: torch.nn.Module, device: torch.device):
        self.module = module
        self.device = device
        self._cpu_params = {k: p.data.detach().cpu().contiguous().pin_memory() for k, p in module.named_parameters()}
        self._cpu_bufs = {k: b.data.detach().cpu().contiguous().pin_memory() for k, b in module.named_buffers()}
        self._point_to_cpu()

    def _point_to_cpu(self) -> None:
        for k, p in self.module.named_parameters():
            p.data = self._cpu_params[k]
        for k, b in self.module.named_buffers():
            b.data = self._cpu_bufs[k]

    def swap_in(self) -> None:
        for k, p in self.module.named_parameters():
            p.data = self._cpu_params[k].to(self.device, non_blocking=True)
        for k, b in self.module.named_buffers():
            b.data = self._cpu_bufs[k].to(self.device, non_blocking=True)
        torch.cuda.synchronize(self.device)

    def swap_out(self) -> None:
        self._point_to_cpu()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Main Two-GPU Serving Engine
# ---------------------------------------------------------------------------
class SteleV3ServeEngine:
    def __init__(
        self,
        gpu_gen: int = 0,
        gpu_front: int = 1,
        det_port: int = 12348,
        vlm_url: str = "http://127.0.0.1:18148/v1/chat/completions",
        vlm_model: str = "qwen3.8-27b",
        dit_bs: int = 16,
        model_dir: str = "/root/models/Qwen-Image-2.1-Turbo",
        te_dir: str = "/root/models/Qwen3-VL-NoViT",
        lora_path: str = "/root/bagel_exp/qwen21_compress/run_256_128k_bf16_r32/lora_epoch_04.safetensors",
        yd_ckpt: str = "/root/bagel_exp/stele_v71/release/runs/yd_ds_v71_64h/yd/final_refine/best_ood.pt",
        yd_identity: str = "/root/bagel_exp/stele_v71/release/runs/yd_ds_v71_64h/yd/C-joint/identity.json",
        v2d_ckpt: str = "/root/bagel_exp/ggl_exp/region_exp/v2_exp/models/V2_D_full.pt",
        c4_ckpt: str = "/root/bagel_exp/ggl_exp/char_fullres_exp/v2/models/C4_convnext_t_y_yd.pt",
        taisho_pkl: str = "/root/bagel_exp/cbeta_taisho_full/taisho_t01_t32_index.pkl",
        taisho_xml: str = "/root/bagel_exp/cbeta_taisho_full/xml-p5",
    ):
        self.gpu_gen = gpu_gen
        self.gpu_front = gpu_front
        self.dev_gen = torch.device(f"cuda:{gpu_gen}")
        self.dev_front = torch.device(f"cuda:{gpu_front}")
        self.det_port = det_port
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.dit_bs = dit_bs
        self.started_at = time.time()
        self.requests_served = 0
        self._req_lock = threading.Lock()
        self._trad_cache: dict[str, str] = {}

        t0 = time.perf_counter()
        print(f"=== Booting SteleV3ServeEngine (gen=GPU{gpu_gen} swap, front=GPU{gpu_front} resident) ===", flush=True)

        # 1. Frontend permanent residents on GPU 1
        self.reg = ResidentRegModel(
            "/root/bagel_exp/AutoHDR/dist/reg_model",
            "/root/bagel_exp/AutoHDR/ckpt/dic_31524.txt",
            gpu_index=gpu_front,
        )
        self.reg.start()

        cr = json.loads(Path(yd_identity).read_text())["cr"]
        self.yd_model = pyd.YDNet(
            channels=(48, 96, 192, 384, 512), attention=True, use_grid=True, grid_amp=0.12, grid_size=8,
            eta_defaults={"fixed_tau": cr["tau"], "fixed_temp": cr["temp"], "fixed_psf": cr["psf"], "fixed_gamma": cr["gamma"]},
        ).to(self.dev_front).eval()
        ck_yd = torch.load(yd_ckpt, map_location="cpu", weights_only=False)
        self.yd_model.load_state_dict(ck_yd["ema"], strict=True)
        del ck_yd
        self.renderer = pyd.Renderer(mode="R1s", fast=True, eps=0.08, drop=0.75).to(self.dev_front).eval()

        self.v2d_model = rv2.RegionUNetV2(y_ch=2, yd_ch=7, base=32, mod_drop=0.0).to(self.dev_front).eval()
        self.v2d_model.load_state_dict(torch.load(v2d_ckpt, map_location="cpu", weights_only=True))

        self.c4_model = cfv2.CharDmgV2("convnext_tiny", in_ch=7).to(self.dev_front).eval()
        self.c4_model.load_state_dict(torch.load(c4_ckpt, map_location="cpu", weights_only=True))
        print(f"[GPU {gpu_front}] Loaded YD-Net P5 + V2_D_full + C4 + AutoHDR reg_model ({time.perf_counter()-t0:.1f}s)", flush=True)

        # 2. Full Taisho T01-T32 index on CPU RAM
        t1 = time.perf_counter()
        with open(taisho_pkl, "rb") as fh:
            self.taisho_idx = pickle.load(fh)
        self.xml_map = {p.stem: p for p in Path(taisho_xml).rglob("*.xml")}
        print(f"[CPU] Loaded Taisho T01-T32 ({len(self.taisho_idx['docs'])} sutras) in {time.perf_counter()-t1:.1f}s", flush=True)

        # 3. CPU-resident NoViT + DiT(merged LoRA) + VAE for fast per-page GPU 0 swap
        t2 = time.perf_counter()
        te_p = Path(te_dir)
        meta_te = json.loads((te_p / "config_novit.json").read_text(encoding="utf-8"))
        tcfg = Qwen3VLTextConfig(**meta_te["text_config"])
        with torch.device("meta"):
            self.lm = Qwen3VLTextModel(tcfg)
        self.lm.load_state_dict(load_file(str(te_p / "model_novit.safetensors"), device="cpu"), strict=True, assign=True)
        self.lm.rotary_emb = type(self.lm.rotary_emb)(config=self.lm.config)
        self.lm.eval()

        self.tok = AutoTokenizer.from_pretrained(str(te_p))
        self.pad_id = int(self.tok.pad_token_id or 151643)
        self.img_tok_id = int(meta_te["image_token_id"])
        sys_str = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
        self.drop_idx = len(self.tok.encode(sys_str, add_special_tokens=False))
        head_ids = self.tok.encode(f"{sys_str}<|im_start|>user\n<image1>", add_special_tokens=False)
        self.tail_str = "<|im_end|>\n<|im_start|>assistant\n"
        img_span = [int(meta_te["vision_start_token_id"])] + [self.img_tok_id] * 64 + [int(meta_te["vision_end_token_id"])]
        self.shared_prefix_ids = head_ids + img_span
        self.pref_len = len(self.shared_prefix_ids)
        self.ipm_prefix = torch.tensor([t == self.img_tok_id for t in self.shared_prefix_ids[self.drop_idx :]], dtype=torch.bool)

        # Precompute shared prefix KV ONCE on GPU 0 using pinned zero-copy swapper
        self.lm_swap = PinnedReadOnlySwapper(self.lm, self.dev_gen)
        self.lm_swap.swap_in()
        with torch.no_grad():
            pref_t = torch.tensor([self.shared_prefix_ids], dtype=torch.long, device=self.dev_gen)
            pref_emb = self.lm.embed_tokens(pref_t).masked_fill((pref_t == self.img_tok_id).unsqueeze(-1), 0.0)
            hd = self.lm.norm.register_forward_hook(lambda _m, a, _o: a[0])
            p_out = self.lm(inputs_embeds=pref_emb, attention_mask=torch.ones_like(pref_t), use_cache=True, output_hidden_states=True)
            hd.remove()
            self.prefix_hs = p_out.hidden_states[-1][0, self.drop_idx :].cpu().to(torch.bfloat16).contiguous()
            self.base_pkv_cpu = [
                (lay.keys.cpu().contiguous(), lay.values.cpu().contiguous())
                for lay in p_out.past_key_values.layers
            ]
        del p_out
        self.lm_swap.swap_out()
        print(f"[CPU<->GPU {gpu_gen}] Pinned Qwen3-VL-NoViT BF16 + cached prefix KV in {time.perf_counter()-t2:.1f}s", flush=True)

        t3 = time.perf_counter()
        self.vae = AutoencoderKLQwenImage21.from_pretrained(model_dir, subfolder="vae", dtype=torch.bfloat16).eval()
        self.vae_swap = PinnedReadOnlySwapper(self.vae, self.dev_gen)
        self.vae_mean_cpu = torch.tensor(self.vae.config.latents_mean, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
        self.vae_std_cpu = torch.tensor(self.vae.config.latents_std, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)

        self.dit = QwenImage21Transformer2DModel.from_pretrained(model_dir, subfolder="transformer", dtype=torch.bfloat16).eval()
        n_m = _merge_lora_bf16(self.dit, Path(lora_path), alpha=32.0)
        self.dit_swap = PinnedReadOnlySwapper(self.dit, self.dev_gen)
        self.sigmas = load_turbo_sigmas(model_dir)
        self.sched = FlowMatchEulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[CPU<->GPU {gpu_gen}] Pinned DiT BF16 (+{n_m} merged LoRA) + VAE in {time.perf_counter()-t3:.1f}s", flush=True)
        print(f"=== SteleV3ServeEngine READY in {time.perf_counter()-t0:.1f}s ===", flush=True)

    def _get_trad(self, doc_id: str, expected_simp: str) -> str:
        if doc_id not in self._trad_cache:
            root = bt.ET.parse(self.xml_map[doc_id]).getroot()
            body = next(el for el in root.iter() if bt._localname(el.tag) == "body")
            parts = []
            bt._extract_cjk(body, parts)
            comp = bt.compact(bt.CJK_RE.sub("", "".join(parts)))
            if len(comp) == len(expected_simp):
                self._trad_cache[doc_id] = comp
            else:
                out = []
                for ch in comp:
                    s = bt.to_simplified(ch)
                    out.extend([ch] * max(1, len(s)))
                self._trad_cache[doc_id] = "".join(out[: len(expected_simp)])
        return self._trad_cache[doc_id]

    def _vlm_reachable(self) -> bool:
        try:
            url = self.vlm_url.rsplit("/v1/", 1)[0] + "/health"
            with urllib.request.urlopen(url, timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def _call_vlm_json(self, b64_img: str, prompt: str, max_tokens: int = 96) -> dict[str, Any]:
        body = {
            "model": self.vlm_model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    {"type": "text", "text": prompt},
                ],
            }],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            self.vlm_url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
        m = re.search(r"\{.*?\}", txt, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        return {"raw": txt}

    @torch.no_grad()
    def _run_frontend_gpu1(self, raw_rgb: np.ndarray, gray: np.ndarray, mode: str) -> dict[str, Any]:
        timings: dict[str, float] = {}
        H, W = gray.shape
        h2, w2 = max(1, H // 2), max(1, W // 2)

        # 1) AutoHDR det_model (:12348 on GPU 1) -> build cells (zero DGL!)
        t0 = time.perf_counter()
        dets = call_autohdr_det_tcp(raw_rgb, port=self.det_port)
        cells, _meta_grid = fuse_det_and_dgl_boxes(dets, np.zeros((H, W), dtype=np.uint8), (W, H))
        timings["det_and_grid_s"] = round(time.perf_counter() - t0, 3)

        # 2) Resident AutoHDR reg_model (GPU 1)
        t0 = time.perf_counter()
        crops_inv = []
        for c in cells:
            x1, y1, x2, y2 = [int(round(v)) for v in c["bbox_px"]]
            crops_inv.append(255 - gray[max(0, y1) : min(H, y2), max(0, x1) : min(W, x2)])
        top10_c, top10_p = self.reg.recognize_crops(crops_inv, bs=32)
        for c, tc, tp in zip(cells, top10_c, top10_p, strict=True):
            c["top10_chars"] = tc
            c["top10_probs"] = tp
            c["visual_char"] = tc[0] if (tc and tp[0] >= 0.25) else ""
        timings["reg_ocr_s"] = round(time.perf_counter() - t0, 3)

        # 3) Resident YD-Net P5 + V2_D_full + C4 4xTTA on GPU 1 (bs=4 tiled to stay < 1.5 GB!)
        t0 = time.perf_counter()
        depth, dr_wide, preserve, resid = pyd.infer_page(
            self.yd_model, self.renderer, gray, self.dev_front, roi=512, halo=48, stride=384, bs=4
        )
        y_half = cv2.resize(gray, (w2, h2), interpolation=cv2.INTER_AREA)
        d_half = cv2.resize(depth, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32)
        drw_half = np.clip(cv2.resize(dr_wide, (w2, h2), interpolation=cv2.INTER_AREA) * 255.0, 0, 255).astype(np.uint8)
        prv_half = np.clip(cv2.resize(preserve, (w2, h2), interpolation=cv2.INTER_AREA) * 255.0, 0, 255).astype(np.uint8)
        r_half = np.clip(cv2.resize(resid, (w2, h2), interpolation=cv2.INTER_AREA) * 255.0, 0, 255).astype(np.uint8)
        timings["yd_s"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        # V2_D_full page-level Y + Gated YD
        xy, xyd = rv2.build_features({
            "y_half": y_half, "d_half": d_half, "drw_half": drw_half, "prv_half": prv_half, "r_half": r_half,
        }, use_yd=True)
        xy_p, h_p, w_p = rv2.pad32(xy)
        xyd_p, _, _ = rv2.pad32(xyd)
        xy_t = torch.from_numpy(xy_p[None]).to(self.dev_front)
        xyd_t = torch.from_numpy(xyd_p[None]).to(self.dev_front)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v2_logits = self.v2d_model(xy_t, xyd_t)
        v2_prob = torch.sigmoid(v2_logits[0, 0, :h_p, :w_p].float()).cpu().numpy()

        # C4 4xTTA on GPU 1
        y_f = gray.astype(np.float32)
        y_hp = np.clip((y_f - cv2.GaussianBlur(y_f, (0, 0), 28.0)) + 128.0, 0, 255).astype(np.uint8)
        ds = cv2.GaussianBlur(np.clip(d_half, -0.5, 3.5), (0, 0), 0.9)
        gy, gx = np.gradient(-ds * 5.0)
        nx, ny = -gx, -gy
        inv_n = 1.0 / (np.sqrt(nx * nx + ny * ny + 1.0) + 1e-8)
        nx_u8 = np.clip((nx * inv_n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        ny_u8 = np.clip((ny * inv_n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        page_entry = {
            "stem": "req", "y": gray, "y_hp": y_hp, "hw": (H, W),
            "yd": np.stack([nx_u8, ny_u8, drw_half, r_half], axis=0), "yd_hw": (h2, w2),
        }

        def _score_c4_bboxes(bboxes: list[list[int]]) -> np.ndarray:
            if not bboxes:
                return np.zeros((0,), dtype=np.float32)
            samples = [(0, int(b[0]), int(b[1]), int(b[2]), int(b[3]), 0) for b in bboxes]
            ds_c = cf.CharCropDataset([page_entry], samples, crop_size=128, use_yd=True, train=False)
            xs = [ds_c[i][0] for i in range(len(ds_c))]
            out_p = []
            for st in range(0, len(xs), 64):
                x = torch.stack(xs[st : st + 64], dim=0).to(self.dev_front, dtype=torch.float32)
                pa = 0.0
                for fh, fv in ((False, False), (True, False), (False, True), (True, True)):
                    xf = cfv2.apply_flip_with_normals(x, fh, fv, has_yd=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lc, lo = self.c4_model(xf)
                    pa = pa + 0.5 * ((1.0 - torch.softmax(lc.float(), dim=1)[:, 0]) + torch.sigmoid(lo.float()[:, 0]))
                out_p.append((pa / 4.0).cpu().numpy())
            return np.concatenate(out_p, axis=0)

        c4_probs = _score_c4_bboxes([c["bbox_px"] for c in cells])
        c4_map: dict[str, float] = {}
        fused_map: dict[str, float] = {}
        for c, pc4 in zip(cells, c4_probs):
            cid = c["cell_id"]
            c4_map[cid] = float(pc4)
            v2m, v2x = _pool_map(v2_prob, c["bbox_px"], (H, W))
            fused_map[cid] = (1.0 - W_V2D) * float(pc4) + W_V2D * (0.5 * v2m + 0.5 * v2x)
        torch.cuda.empty_cache()
        timings["dmg_c4_v2d_s"] = round(time.perf_counter() - t0, 3)

        # 4) Full Taisho T01-T32 Top-5 Prob-Weighted DP (CPU)
        t0 = time.perf_counter()
        postings, win_meta, docs = self.taisho_idx["postings"], self.taisho_idx["win_meta"], self.taisho_idx["docs"]
        cell_obs, q_chars = [], []
        for c in cells:
            t5_map: dict[str, float] = {}
            top1_n, p1 = None, 0.0
            for rk, (ch, pr) in enumerate(zip(c["top10_chars"][:5], c["top10_probs"][:5])):
                nc = bt.norm_strict(ch)
                if len(nc) == 1:
                    if rk == 0:
                        top1_n, p1 = nc, float(pr)
                    t5_map[nc] = max(t5_map.get(nc, 0.0), float(pr))
            cell_obs.append({"top1": top1_n, "p1": p1, "t5_map": t5_map, "c4_prob": c4_map.get(c["cell_id"], 0.0)})
            q_chars.append(top1_n if (top1_n and p1 >= 0.15) else " ")

        win_votes: Counter = Counter()
        q_str = "".join(q_chars)
        seen_q = set()
        for k in range(len(q_str) - 3):
            g = q_str[k : k + 4]
            if " " in g or g in seen_q:
                continue
            seen_q.add(g)
            arr = postings.get(g)
            if arr is not None:
                w = 3 if len(arr) <= 5 else (2 if len(arr) <= 30 else 1)
                for wid in arr:
                    win_votes[wid] += w

        cands, used_sp = [], []
        for wid, v in win_votes.most_common(40):
            di, st = win_meta[wid]
            if any(udi == di and abs(ust - st) < 600 for udi, ust in used_sp):
                continue
            used_sp.append((di, st))
            cands.append((di, st, v))
            if len(cands) >= 4:
                break

        best_sc, best_pairs, best_di, best_off = 0.0, [], -1, 0
        for di, st, _ in cands:
            dtxt = docs[di][1]
            w0, w1 = max(0, st - 650), min(len(dtxt), st + 512 + 650)
            sc, pairs = _banded_sw_top5(cell_obs, dtxt[w0:w1], band=70)
            if sc > best_sc:
                best_sc, best_pairs, best_di, best_off = sc, pairs, di, w0

        doc_id = None
        tmap: dict[str, str] = {}
        abs_pairs: list[tuple[int, int]] = []
        t_trad = ""
        if best_di >= 0 and len(best_pairs) >= 100 and best_sc >= 50.0:
            doc_id, dtxt = docs[best_di]
            t_trad = self._get_trad(doc_id, dtxt)
            abs_pairs = [(ci, best_off + tj) for ci, tj in best_pairs if 0 <= best_off + tj < len(t_trad)]
            tmap = {cells[ci]["cell_id"]: t_trad[tj] for ci, tj in abs_pairs}
            cols_all = sorted({c.get("column") for c in cells})
            col_sizes = Counter(c.get("column") for c in cells)
            pairs_s = sorted(abs_pairs)
            # Backward & forward weak extension
            for direction in (-1, 1):
                i_edge, j_edge = pairs_s[0] if direction == -1 else pairs_s[-1]
                rng = range(i_edge - 1, -1, -1) if direction == -1 else range(i_edge + 1, len(cells))
                by_col: dict[int, list[tuple[int, int]]] = {}
                for ci in rng:
                    tj = j_edge + (ci - i_edge)
                    if not (0 <= tj < len(dtxt)):
                        break
                    by_col.setdefault(cells[ci].get("column"), []).append((ci, tj))
                for col in sorted(by_col.keys(), reverse=(direction == -1)):
                    if col_sizes[col] > 30:
                        continue
                    if direction == -1 and col == cols_all[0]:
                        continue
                    items = by_col[col]
                    hits = sum(1 for ci, tj in items if bt.norm_strict(dtxt[tj]) in cell_obs[ci]["t5_map"])
                    n_vis = sum(1 for ci, _ in items if cell_obs[ci]["top1"])
                    if direction == 1 and col == cols_all[-1] and not (n_vis >= 4 and hits / n_vis >= 0.45):
                        continue
                    if hits >= 2 or (n_vis >= 3 and hits / n_vis >= 0.20):
                        for ci, tj in items:
                            tmap.setdefault(cells[ci]["cell_id"], t_trad[tj])
                            abs_pairs.append((ci, tj))
                    elif n_vis >= 6:
                        break
            abs_pairs = sorted(set(abs_pairs))
        timings["taisho_dp_s"] = round(time.perf_counter() - t0, 3)

        # 5) Taisho x YD Co-Verified Missing-Box Recovery
        gap_slots: list[dict[str, Any]] = []
        if abs_pairs and len(cells) >= 20:
            ws = [c["bbox_px"][2] - c["bbox_px"][0] for c in cells]
            hs = [c["bbox_px"][3] - c["bbox_px"][1] for c in cells]
            med_w, med_h = float(np.median(ws)), float(np.median(hs))
            by_col_g: dict[int, list[dict]] = {}
            for c in cells:
                by_col_g.setdefault(c["column"], []).append(c)
            dys = []
            col_w_map: dict[int, float] = {}
            for col, cl in by_col_g.items():
                cl.sort(key=lambda c: 0.5 * (c["bbox_px"][1] + c["bbox_px"][3]))
                col_w_map[col] = float(np.median([c["bbox_px"][2] - c["bbox_px"][0] for c in cl]))
                for a, b in zip(cl, cl[1:]):
                    dy = 0.5 * (b["bbox_px"][1] + b["bbox_px"][3]) - 0.5 * (a["bbox_px"][1] + a["bbox_px"][3])
                    if 0.65 * med_h <= dy <= 1.65 * med_h:
                        dys.append(dy)
            med_dy = float(np.median(dys)) if dys else med_h * 1.12
            ex_bbs = [c["bbox_px"] for c in cells]
            cand_gaps = []
            for (ci_a, tj_a), (ci_b, tj_b) in zip(abs_pairs, abs_pairs[1:]):
                if ci_b != ci_a + 1:
                    continue
                k_txt = tj_b - tj_a - 1
                if not (1 <= k_txt <= 5):
                    continue
                ca, cb = cells[ci_a], cells[ci_b]
                if ca["column"] != cb["column"]:
                    continue
                ba, bb = ca["bbox_px"], cb["bbox_px"]
                cya, cyb = 0.5 * (ba[1] + ba[3]), 0.5 * (bb[1] + bb[3])
                gap = cyb - cya
                if gap >= (k_txt + 0.55) * med_dy * 0.85:
                    cxa, cxb = 0.5 * (ba[0] + ba[2]), 0.5 * (bb[0] + bb[2])
                    wm = col_w_map[ca["column"]]
                    for m in range(1, k_txt + 1):
                        frac = m / (k_txt + 1)
                        cx, cy = cxa * (1 - frac) + cxb * frac, cya + gap * frac
                        box = [
                            max(0, int(round(cx - 0.5 * wm))),
                            max(0, int(round(cy - 0.5 * med_h))),
                            min(W, int(round(cx + 0.5 * wm))),
                            min(H, int(round(cy + 0.5 * med_h))),
                        ]
                        if box[2] - box[0] < 0.5 * med_w or box[3] - box[1] < 0.5 * med_h:
                            continue
                        if any(_iou(box, eb) >= 0.30 for eb in ex_bbs):
                            continue
                        pm_v, _ = _pool_map(v2_prob, box, (H, W))
                        if pm_v >= 0.35:
                            cand_gaps.append({"bbox_px": box, "char": t_trad[tj_a + m], "v2d_mean": pm_v})
            if cand_gaps:
                gps = _score_c4_bboxes([g["bbox_px"] for g in cand_gaps])
                for k_g, (g, cp) in enumerate(zip(cand_gaps, gps)):
                    if float(cp) >= 0.55:
                        gap_slots.append({
                            "cell_id": f"YDREC_{k_g:02d}", "bbox": g["bbox_px"], "glyph_bbox": g["bbox_px"],
                            "recovered_character": g["char"], "disposition": "submit",
                            "evidence_type": "taisho_yd_gap_rec", "c4_prob": round(float(cp), 4),
                        })

        # 6) Constrained VLM Gates 1 & 2 (only in v3a/v3b when 3090 VLM is reachable)
        use_vlm = mode in ("v3a", "v3b") and self._vlm_reachable()
        vlm_stats = {"gate1_calls": 0, "gate2_calls": 0, "gate2_overrides": 0, "vlm_used": use_vlm}
        t_vlm = time.perf_counter()
        norm_rgb = _make_normal_rgb(d_half, (H, W)) if use_vlm else None
        intact_bank: dict[str, tuple[float, np.ndarray]] = {}
        if use_vlm:
            for c in cells:
                cid = c["cell_id"]
                if c4_map.get(cid, 0.0) < 0.25 and c["top10_probs"] and c["top10_probs"][0] >= 0.75:
                    k = bt.norm_strict(c["top10_chars"][0])
                    if k and (k not in intact_bank or c["top10_probs"][0] > intact_bank[k][0]):
                        x1, y1, x2, y2 = [int(round(v)) for v in c["bbox_px"]]
                        intact_bank[k] = (
                            float(c["top10_probs"][0]),
                            raw_rgb[max(0, y1 - 4) : min(H, y2 + 4), max(0, x1 - 4) : min(W, x2 + 4)].copy(),
                        )

        g1_tasks, g2_tasks = [], []
        for i_c, c in enumerate(cells):
            cid = c["cell_id"]
            if fused_map.get(cid, 0.0) < THR_DET:
                continue
            o1 = c["top10_chars"][0] if c["top10_chars"] else "待"
            p1 = float(c["top10_probs"][0]) if c["top10_probs"] else 0.0
            tch = (tmap.get(cid) or "").strip()
            if not use_vlm:
                continue

            def _ctx(idx_n: int) -> str:
                if not (0 <= idx_n < len(cells)):
                    return ""
                nc = cells[idx_n]
                v = tmap.get(nc["cell_id"], "")
                return v if len(v) == 1 else (nc["top10_chars"][0] if nc["top10_chars"] else "□")

            lctx = "".join(_ctx(k) for k in range(i_c - 8, i_c))
            rctx = "".join(_ctx(k) for k in range(i_c + 1, i_c + 9))
            if len(tch) == 1:
                # Gate 2 trigger: taisho not in top-3 & p1 >= 0.30
                if p1 >= GATE2_P1 and bt.norm_strict(tch) != bt.norm_strict(o1):
                    if not any(bt.norm_strict(tch) == bt.norm_strict(x) for x in c["top10_chars"][:3]):
                        g2_tasks.append((cid, c["bbox_px"], tch, o1, lctx, rctx))
            elif p1 < GATE1_P1:
                # Gate 1 trigger: unaligned cell with uncertain OCR (p1 < 0.55)
                g1_tasks.append((cid, c["bbox_px"], c["top10_chars"][:5], lctx, rctx))

        g1_res: dict[str, str] = {}
        g2_res: dict[str, str] = {}
        if use_vlm and (g1_tasks or g2_tasks):
            assert norm_rgb is not None

            def _run_g1(tk):
                cid, bb, t5, lc, rc = tk
                b64 = _build_strip_panel(raw_rgb, norm_rgb, bb)
                prompt = (
                    f"碑刻残字取证。左图原拓片竖排3字（红框目标字），右图1:1对齐YD法线图。\n"
                    f"上下文：{lc}【？】{rc}\nOCR候选：{'、'.join(t5)}\n"
                    '还原该句并给出红框繁體单字，仅输出单行JSON：{"clause":"...","char":"单字","conf":0.0到1.0}'
                )
                j = self._call_vlm_json(b64, prompt, max_tokens=96)
                ch = str(j.get("char", "")).strip()
                return cid, (ch if len(ch) == 1 else "")

            def _run_g2(tk):
                cid, bb, tch, o1, lc, rc = tk
                ra = intact_bank.get(bt.norm_strict(tch), (0.0, None))[1]
                rb = intact_bank.get(bt.norm_strict(o1), (0.0, None))[1]
                b_ab = _build_strip_panel(raw_rgb, norm_rgb, bb, ra, rb)
                b_ba = _build_strip_panel(raw_rgb, norm_rgb, bb, rb, ra)
                def _ask(b64, a, b):
                    p = (
                        f"碑刻残字二选一仲裁。上下文：{lc}【？】{rc}\n候选A：「{a}」\n候选B：「{b}」\n"
                        '仅输出单行JSON：{"choice":"A"或"B","conf":0.0到1.0}'
                    )
                    j = self._call_vlm_json(b64, p, max_tokens=64)
                    return str(j.get("choice", "")).strip().upper(), float(j.get("conf", 0.5))
                c1, f1 = _ask(b_ab, tch, o1)
                c2, f2 = _ask(b_ba, o1, tch)
                if c1 == "B" and c2 == "A" and min(f1, f2) >= GATE2_CONF:
                    return cid, o1
                return cid, ""

            with ThreadPoolExecutor(max_workers=4) as ex:
                futs_1 = [ex.submit(_run_g1, t) for t in g1_tasks]
                futs_2 = [ex.submit(_run_g2, t) for t in g2_tasks]
                for f in as_completed(futs_1):
                    try:
                        cid, ch = f.result()
                        if ch:
                            g1_res[cid] = ch
                    except Exception:
                        pass
                for f in as_completed(futs_2):
                    try:
                        cid, ch = f.result()
                        if ch:
                            g2_res[cid] = ch
                    except Exception:
                        pass
            vlm_stats["gate1_calls"] = len(g1_tasks)
            vlm_stats["gate2_calls"] = len(g2_tasks)
            vlm_stats["gate2_overrides"] = len(g2_res)
        timings["vlm_s"] = round(time.perf_counter() - t_vlm, 3)

        # Assemble final submit slots
        cells_all = [{"cell_id": c["cell_id"], "bbox_px": [int(round(v)) for v in c["bbox_px"]]} for c in cells]
        slots: list[dict[str, Any]] = []
        for c in cells:
            cid = c["cell_id"]
            pf = fused_map.get(cid, 0.0)
            if pf < THR_DET:
                continue
            o1 = c["top10_chars"][0] if c["top10_chars"] else "待"
            tch = (tmap.get(cid) or "").strip()
            if len(tch) == 1:
                if cid in g2_res:
                    ch, ev = g2_res[cid], "gate2_arbiter_ocr"
                else:
                    ch, ev = tch, "taisho_top5_dp"
            elif cid in g1_res:
                ch, ev = g1_res[cid], "gate1_b8_called"
            else:
                ch, ev = o1, "gate1_keep_autohdr"
            bb = [max(0, int(round(c["bbox_px"][0]))), max(0, int(round(c["bbox_px"][1]))),
                  min(W, int(round(c["bbox_px"][2]))), min(H, int(round(c["bbox_px"][3])))]
            if bb[0] >= bb[2] or bb[1] >= bb[3]:
                continue
            slots.append({
                "cell_id": cid, "bbox": bb, "glyph_bbox": bb,
                "recovered_character": ch, "disposition": "submit",
                "evidence_type": ev, "c4_prob": round(pf, 4),
            })
        for gs in gap_slots:
            cells_all.append({"cell_id": gs["cell_id"], "bbox_px": gs["bbox"]})
            slots.append(gs)

        return {
            "cells_all": cells_all, "slots": slots, "doc_id": doc_id,
            "vlm_stats": vlm_stats, "timings": timings, "n_cells": len(cells),
        }

    @torch.no_grad()
    def _run_generator_gpu0_swap(
        self, raw_gray: np.ndarray, slots: list[dict], crop_paths: list[Path],
        crops_info: list[tuple], prompts: list[str], mode: str,
    ) -> tuple[list[Image.Image], dict[str, Any]]:
        timings: dict[str, Any] = {}
        N = len(prompts)
        if N == 0:
            return [], {"swap_novit_s": 0.0, "novit_enc_s": 0.0, "swap_dit_s": 0.0, "dit_s": 0.0, "retry_s": 0.0}

        # --- Phase A: Swap NoViT CPU -> GPU 0 (async DMA), encode all prompts, zero-copy swap out ---
        t0 = time.perf_counter()
        self.lm_swap.swap_in()
        base_pkv = DynamicCache()
        for li, (k_c, v_c) in enumerate(self.base_pkv_cpu):
            base_pkv.update(k_c.to(self.dev_gen, non_blocking=True), v_c.to(self.dev_gen, non_blocking=True), li)
        torch.cuda.synchronize(self.dev_gen)
        timings["swap_novit_in_s"] = round(time.perf_counter() - t0, 3)

        try:
            t1 = time.perf_counter()
            sufs = [self.tok.encode(p + self.tail_str, add_special_tokens=False) for p in prompts]
            order = sorted(range(N), key=lambda i: len(sufs[i]))
            suf_hs_list: list[torch.Tensor] = [None] * N  # type: ignore
            for st in range(0, N, 16):
                idxs = order[st : st + 16]
                B = len(idxs)
                sub_s = [sufs[i] for i in idxs]
                max_sl = max(len(x) for x in sub_s)
                suf_t = torch.full((B, max_sl), self.pad_id, dtype=torch.long, device=self.dev_gen)
                fm = torch.zeros((B, self.pref_len + max_sl), dtype=torch.long, device=self.dev_gen)
                fm[:, : self.pref_len] = 1
                for k, s in enumerate(sub_s):
                    suf_t[k, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.dev_gen)
                    fm[k, self.pref_len : self.pref_len + len(s)] = 1
                pos_ids = torch.arange(self.pref_len, self.pref_len + max_sl, device=self.dev_gen).unsqueeze(0).expand(B, -1)
                hd = self.lm.norm.register_forward_hook(lambda _m, a, _o: a[0])
                hs_s = self.lm(
                    input_ids=suf_t, attention_mask=fm, position_ids=pos_ids,
                    cache=_clone_pkv(base_pkv, B), use_cache=False, output_hidden_states=True,
                ).hidden_states[-1].cpu().to(torch.bfloat16)
                hd.remove()
                for k, orig_i in enumerate(idxs):
                    suf_hs_list[orig_i] = hs_s[k, : len(sub_s[k])].contiguous()
            torch.cuda.synchronize(self.dev_gen)
            timings["novit_enc_s"] = round(time.perf_counter() - t1, 3)
        finally:
            t_out = time.perf_counter()
            del base_pkv
            self.lm_swap.swap_out()
            timings["swap_novit_out_s"] = round(time.perf_counter() - t_out, 3)

        # --- Phase B1: VAE Encode ALONE on GPU 0 (peak ~2.2 GB, zero overlap with DiT!) ---
        tv0 = time.perf_counter()
        self.vae_swap.swap_in()
        mean = self.vae_mean_cpu.to(self.dev_gen)
        std = self.vae_std_cpu.to(self.dev_gen)
        cond_chunks = []
        lh = lw = 16
        try:
            for st in range(0, N, 16):
                arrs = []
                for p in crop_paths[st : st + 16]:
                    im = Image.open(p).convert("L").convert("RGBA")
                    if im.size != (256, 256):
                        im = im.resize((256, 256), Image.Resampling.BILINEAR)
                    arrs.append(np.asarray(im, dtype=np.uint8))
                t = (torch.from_numpy(np.stack(arrs, axis=0)).to(self.dev_gen, dtype=torch.bfloat16) / 127.5 - 1.0).permute(0, 3, 1, 2).unsqueeze(2)
                lat = (self.vae.encode(t).latent_dist.mode() - mean) / std
                B, C, _T, lh, lw = lat.shape
                cond_chunks.append(lat.squeeze(2).view(B, C, lh * lw).transpose(1, 2).contiguous().cpu().to(torch.bfloat16))
            cond_all = torch.cat(cond_chunks, dim=0)
            torch.cuda.synchronize(self.dev_gen)
        finally:
            self.vae_swap.swap_out()
        timings["vae_enc_s"] = round(time.perf_counter() - tv0, 3)

        # --- Phase B2: DiT Denoise ALONE on GPU 0 (peak ~15.8 GB < 18.7 GB), then VAE decode separately ---
        t2 = time.perf_counter()
        self.dit_swap.swap_in()
        prefix_d = self.prefix_hs.to(self.dev_gen)
        ipm_pref_d = self.ipm_prefix.to(self.dev_gen)
        timings["swap_dit_in_s"] = round(time.perf_counter() - t2, 3)

        def _denoise_latents(indices: list[int], seed: int) -> torch.Tensor:
            M = len(indices)
            n_tok, c_dim = cond_all.shape[1], cond_all.shape[2]
            img_tok_c = n_tok // 4
            lp, dim = prefix_d.shape
            base_noise = torch.randn((1, n_tok, c_dim), generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.bfloat16)
            ord_sub = sorted(range(M), key=lambda k: suf_hs_list[indices[k]].shape[0])
            out_lat = torch.empty((M, n_tok, c_dim), dtype=torch.bfloat16)
            for st in range(0, M, self.dit_bs):
                loc = ord_sub[st : st + self.dit_bs]
                B = len(loc)
                orig_idxs = [indices[k] for k in loc]
                in_lat = cond_all[orig_idxs].to(self.dev_gen, dtype=torch.bfloat16, non_blocking=True)
                latents = base_noise.expand(B, -1, -1).clone().to(self.dev_gen, dtype=torch.bfloat16)
                max_ls = max(suf_hs_list[i].shape[0] for i in orig_idxs)
                total_l = lp + max_ls
                pe = torch.zeros((B, total_l, dim), dtype=torch.bfloat16, device=self.dev_gen)
                pem = torch.zeros((B, total_l), dtype=torch.bool, device=self.dev_gen)
                pe[:, :lp] = prefix_d.unsqueeze(0)
                pem[:, :lp] = True
                for k_b, oi in enumerate(orig_idxs):
                    s = suf_hs_list[oi]
                    pe[k_b, lp : lp + s.shape[0]] = s.to(self.dev_gen, dtype=torch.bfloat16, non_blocking=True)
                    pem[k_b, lp : lp + s.shape[0]] = True
                ipm = torch.zeros((B, total_l), dtype=torch.bool, device=self.dev_gen)
                ipm[:, :lp] = ipm_pref_d.unsqueeze(0)
                img_mask = torch.cat([ipm, ipm.new_ones(B, img_tok_c)], dim=1)
                img_shapes = [[(1, lh, lw), (1, lh, lw)]] * B
                self.sched.set_timesteps(sigmas=self.sigmas, device=self.dev_gen)
                for t in self.sched.timesteps:
                    ts = t.expand(B).to(latents.dtype) / 1000.0
                    np_out = self.dit(
                        hidden_states=torch.cat([in_lat, latents], dim=1),
                        timestep=ts, encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                        img_shapes=img_shapes, img_mask=img_mask, return_dict=False,
                    )[0][:, -n_tok:]
                    latents = self.sched.step(np_out, t, latents, return_dict=False)[0]
                out_c = latents.cpu().to(torch.bfloat16)
                for k_b, k_loc in enumerate(loc):
                    out_lat[k_loc] = out_c[k_b]
            return out_lat

        def _vae_decode_latents(out_lat: torch.Tensor) -> list[Image.Image]:
            self.vae_swap.swap_in()
            try:
                M, _nt, c_dim = out_lat.shape
                imgs = []
                for st in range(0, M, 16):
                    sub = out_lat[st : st + 16].to(self.dev_gen, dtype=torch.bfloat16)
                    B = sub.shape[0]
                    lat_5d = sub.transpose(1, 2).contiguous().view(B, c_dim, 1, lh, lw) * std + mean
                    dec = self.vae.decode(lat_5d, return_dict=False)[0][:, :, 0]
                    rgb = (dec[:, :3].float().clamp(-1.0, 1.0) * 0.5 + 0.5).permute(0, 2, 3, 1).cpu().numpy()
                    for j in range(B):
                        imgs.append(Image.fromarray((rgb[j] * 255.0).round().astype(np.uint8), mode="RGB").convert("L"))
                torch.cuda.synchronize(self.dev_gen)
                return imgs
            finally:
                self.vae_swap.swap_out()

        try:
            torch.cuda.reset_peak_memory_stats(self.dev_gen)
            td0 = time.perf_counter()
            out_lat_init = _denoise_latents(list(range(N)), seed=42)
            torch.cuda.synchronize(self.dev_gen)
            timings["dit_s"] = round(time.perf_counter() - td0, 3)
            timings["gpu0_peak_gb"] = round(torch.cuda.max_memory_allocated(self.dev_gen) / 1e9, 2)
        finally:
            t_off = time.perf_counter()
            self.dit_swap.swap_out()
            timings["swap_dit_out_s"] = round(time.perf_counter() - t_off, 3)

        tdec0 = time.perf_counter()
        restored = _vae_decode_latents(out_lat_init)
        timings["vae_dec_s"] = round(time.perf_counter() - tdec0, 3)

        # Gate 3: Zero-Leak Closed-Loop Self-Check Multi-Seed Retry
        timings["retry_n"] = 0
        timings["retry_upgraded"] = 0
        timings["retry_s"] = 0.0
        if mode == "v3b":
            tr0 = time.perf_counter()
            hi_idxs = [i for i, s in enumerate(slots) if s["damage_bin"] == "severe" or s["c4_prob"] >= 0.90]
            if hi_idxs:
                def _crop_target(idx_s: int, rim: Image.Image) -> np.ndarray:
                    gx1, gy1, gx2, gy2, side = crops_info[idx_s]
                    bx1, by1, bx2, by2 = [int(round(v)) for v in slots[idx_s]["target_bbox"]]
                    patch = np.asarray(rim.convert("L").resize((side, side), Image.Resampling.BILINEAR), dtype=np.uint8)
                    return 255 - patch[max(0, by1 - gy1) : min(side, by2 - gy1), max(0, bx1 - gx1) : min(side, bx2 - gx1)]

                c_init, p_init = self.reg.recognize_crops([_crop_target(i, restored[i]) for i in hi_idxs], bs=32)
                failed_idxs, orig_ptgt = [], []
                for i, ct, pt in zip(hi_idxs, c_init, p_init):
                    tgt = slots[i]["char"]
                    if not _trad_eq(ct[0], tgt):
                        p_t = max((p for ch, p in zip(ct, pt) if _trad_eq(ch, tgt)), default=0.0)
                        failed_idxs.append(i)
                        orig_ptgt.append(p_t)
                timings["retry_n"] = len(failed_idxs)
                if failed_idxs:
                    self.dit_swap.swap_in()
                    try:
                        lat101 = _denoise_latents(failed_idxs, seed=101)
                        lat202 = _denoise_latents(failed_idxs, seed=202)
                        torch.cuda.synchronize(self.dev_gen)
                        timings["gpu0_peak_gb"] = max(
                            timings["gpu0_peak_gb"], round(torch.cuda.max_memory_allocated(self.dev_gen) / 1e9, 2)
                        )
                    finally:
                        self.dit_swap.swap_out()
                    r101 = _vae_decode_latents(lat101)
                    r202 = _vae_decode_latents(lat202)
                    c101, p101 = self.reg.recognize_crops([_crop_target(i, im) for i, im in zip(failed_idxs, r101)], bs=32)
                    c202, p202 = self.reg.recognize_crops([_crop_target(i, im) for i, im in zip(failed_idxs, r202)], bs=32)
                    upg = 0
                    for k_f, orig_i in enumerate(failed_idxs):
                        tgt = slots[orig_i]["char"]
                        best_sc = (0, orig_ptgt[k_f])
                        best_im = None
                        for im_c, ct, pt in ((r101[k_f], c101[k_f], p101[k_f]), (r202[k_f], c202[k_f], p202[k_f])):
                            is_t1 = int(_trad_eq(ct[0], tgt))
                            p_t = max((p for ch, p in zip(ct, pt) if _trad_eq(ch, tgt)), default=0.0)
                            if (is_t1, p_t) > best_sc and (is_t1 == 1 or p_t >= orig_ptgt[k_f] + 0.10):
                                best_sc = (is_t1, p_t)
                                best_im = im_c
                        if best_im is not None:
                            restored[orig_i] = best_im
                            upg += 1
                    timings["retry_upgraded"] = upg
            timings["retry_s"] = round(time.perf_counter() - tr0, 3)

        return restored, timings

    def restore_page(
        self, image_path: Path, mode: str = "v3b", out_dir: Path | None = None, return_base64: bool = False
    ) -> dict[str, Any]:
        with self._req_lock:
            t_all = time.perf_counter()
            raw_pil = Image.open(image_path).convert("RGB")
            raw_rgb = np.asarray(raw_pil, dtype=np.uint8)
            gray = np.asarray(raw_pil.convert("L"), dtype=np.uint8)

            work_dir = out_dir or Path(tempfile.mkdtemp(prefix="stele_v3_"))
            work_dir.mkdir(parents=True, exist_ok=True)

            # Stage 1-3 on GPU 1 + CPU (+ optional constrained 3090 VLM)
            fe = self._run_frontend_gpu1(raw_rgb, gray, mode=mode)

            # Pack Qwen 256² crops & prompts
            tp0 = time.perf_counter()
            led = {"page_id": image_path.stem, "cells": fe["cells_all"], "slots": fe["slots"]}
            apply_image_policy(led, gray)
            conds = write_qwen_inputs(work_dir, image_path, gray, led)
            cinfo_list = json.loads((work_dir / "qwen_input/crops_info.json").read_text(encoding="utf-8"))
            ev_by_id = {s["cell_id"]: (s["evidence_type"], s["c4_prob"]) for s in fe["slots"]}
            b_slots, crop_paths, crops_info, prompts = [], [], [], []
            for c, ci in zip(conds, cinfo_list, strict=True):
                ev_t, c4_p = ev_by_id[c["cell_id"]]
                b_slots.append({
                    "cell_id": c["cell_id"], "target_bbox": c["glyph_bbox"], "edit_bbox": c["edit_bbox"],
                    "damage_bin": c["damage_bin"], "char": c["char"],
                    "evidence_type": ev_t, "c4_prob": c4_p,
                })
                crop_paths.append(work_dir / "qwen_input" / c["crop_rel"])
                crops_info.append((ci["gx1"], ci["gy1"], ci["gx2"], ci["gy2"], ci["side"]))
                prompts.append(c["prompt"])
            pack_s = round(time.perf_counter() - tp0, 3)

            # Stage 4 on GPU 0 (NoViT <-> DiT+VAE swap + optional Gate 3 retry)
            restored_crops, gen_t = self._run_generator_gpu0_swap(gray, b_slots, crop_paths, crops_info, prompts, mode=mode)

            # Composite & save outputs
            tc0 = time.perf_counter()
            if b_slots:
                out_box, out_nb = composite_outputs(gray, b_slots, crops_info, restored_crops, box_pad=4, box_feather=6.0)
            else:
                out_box, out_nb = gray.copy(), gray.copy()
            nb_path = work_dir / "restored_nb_blend.png"
            box_path = work_dir / "restored_boxes_only.png"
            led_path = work_dir / "stage3_v3_ledger.json"
            Image.fromarray(out_nb, mode="L").convert("RGB").save(nb_path)
            Image.fromarray(out_box, mode="L").convert("RGB").save(box_path)
            comp_s = round(time.perf_counter() - tc0, 3)

            wall_s = round(time.perf_counter() - t_all, 2)
            self.requests_served += 1
            res: dict[str, Any] = {
                "ok": True,
                "mode": mode,
                "page_id": image_path.stem,
                "doc_id": fe["doc_id"],
                "n_cells": fe["n_cells"],
                "n_slots": len(b_slots),
                "vlm_stats": fe["vlm_stats"],
                "restored_path": str(nb_path),
                "boxes_only_path": str(box_path),
                "ledger_path": str(led_path),
                "wall_s": wall_s,
                "timings": {**fe["timings"], "pack_s": pack_s, **gen_t, "comp_s": comp_s},
                "gpus": _query_gpu_vram(),
            }
            led_path.write_text(json.dumps({"meta": res, "slots": b_slots}, ensure_ascii=False, indent=2), encoding="utf-8")
            if return_base64:
                buf = io.BytesIO()
                Image.fromarray(out_nb, mode="L").convert("RGB").save(buf, format="PNG")
                res["restored_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            return res

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "gpu_gen": self.gpu_gen,
            "gpu_front": self.gpu_front,
            "det_port": self.det_port,
            "taisho_docs": len(self.taisho_idx["docs"]),
            "vlm_reachable": self._vlm_reachable(),
            "requests_served": self.requests_served,
            "uptime_s": round(time.time() - self.started_at, 1),
            "gpus": _query_gpu_vram(),
        }

    def shutdown(self) -> None:
        self.reg.cleanup()


def run_http_server(engine: SteleV3ServeEngine, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args) -> None:
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def do_GET(self) -> None:
            if self.path in ("/health", "/"):
                self._send_json(200, engine.health())
            else:
                self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/restore":
                self._send_json(404, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                mode = str(body.get("mode", "v3b"))
                if mode not in ("fast", "v3a", "v3b"):
                    self._send_json(400, {"ok": False, "error": f"invalid mode: {mode}"})
                    return
                out_dir = Path(body["out_dir"]) if body.get("out_dir") else None
                ret_b64 = bool(body.get("return_base64", False))
                tmp_in = None
                if body.get("image_path"):
                    img_p = Path(body["image_path"])
                    if not img_p.exists():
                        self._send_json(400, {"ok": False, "error": f"image not found: {img_p}"})
                        return
                elif body.get("image_base64"):
                    raw_b = base64.b64decode(body["image_base64"].split(",", 1)[-1])
                    td = out_dir or Path(tempfile.mkdtemp(prefix="stele_v3_"))
                    td.mkdir(parents=True, exist_ok=True)
                    img_p = td / "input.png"
                    img_p.write_bytes(raw_b)
                    out_dir = td
                else:
                    self._send_json(400, {"ok": False, "error": "provide image_path or image_base64"})
                    return
                res = engine.restore_page(img_p, mode=mode, out_dir=out_dir, return_base64=ret_b64)
                self._send_json(200, res)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send_json(500, {"ok": False, "error": str(e)})

    srv = ThreadingHTTPServer((host, port), Handler)

    def _sig_handler(signum, _frame):
        print(f"Received signal {signum}, shutting down cleanly...", flush=True)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)
    print(f"=== HTTP Server listening on http://{host}:{port} (/health, /restore) ===", flush=True)
    try:
        srv.serve_forever()
    finally:
        engine.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description="Stele Stage3-v3 + Qwen-Image 256² BF16 NoViT 2-GPU Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18256)
    ap.add_argument("--gpu-gen", type=int, default=0)
    ap.add_argument("--gpu-front", type=int, default=1)
    ap.add_argument("--det-port", type=int, default=12348)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18148/v1/chat/completions")
    ap.add_argument("--dit-bs", type=int, default=16)
    ap.add_argument("--oneshot", default="", help="Optional single image path for CLI mode instead of HTTP server")
    ap.add_argument("--mode", choices=["fast", "v3a", "v3b"], default="v3b")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    engine = SteleV3ServeEngine(
        gpu_gen=args.gpu_gen, gpu_front=args.gpu_front,
        det_port=args.det_port, vlm_url=args.vlm_url, dit_bs=args.dit_bs,
    )
    if args.oneshot:
        try:
            res = engine.restore_page(Path(args.oneshot), mode=args.mode, out_dir=Path(args.out_dir) if args.out_dir else None)
            print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        finally:
            engine.shutdown()
    else:
        run_http_server(engine, args.host, args.port)


if __name__ == "__main__":
    main()
