"""Condition-Injected KiritiFD UNet2DModel trainer for Stele Restoration.

Loads pretrained KiritiFD/AutoHDR pixel-space UNet2DModel (in_channels=8, out_channels=3)
and injects damage-form / severity / optional 3D-depth conditions via:
  1) Zero-initialized global condition MLP added to timestep embedding `temb` (modulates all
     Down/Mid/Up ResNet blocks).
  2) Zero-initialized per-block FiLM (scale, shift) on MidBlock and all UpBlocks.

At step 0, output is bit-for-bit identical to the pretrained KiritiFD UNet2DModel.

Input channels (inverted white-bg / black-ink polarity matching AutoHDR KiritiFD):
  ch 0..2: noisy target clean_inv (RGB, [-1, 1])
  ch 3..5: damaged_inv (RGB, [-1, 1], CFG dropout -> +1.0)
  ch 6   : content_image (generic TTF black-on-white prior in target_bbox_xyxy_cond,
           dropout -> +1.0)
  ch 7   : damage_mask_2d_cond (0=intact/-1, 255=damaged/+1, dropout -> -1.0)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

import huggingface_hub
if not hasattr(huggingface_hub, "cached_download"):
    huggingface_hub.cached_download = huggingface_hub.hf_hub_download

AUTOHDR_ROOT = "/root/bagel_exp/AutoHDR"
if AUTOHDR_ROOT not in sys.path:
    sys.path.insert(0, AUTOHDR_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset

from src.diffusers import DDIMScheduler, DDPMScheduler, UNet2DModel  # noqa: E402

APPEARANCE_VOCAB = ["block", "granular", "linear", "faded"]
PHYS_VOCAB = ["rubbing_artifact", "erosion", "spalling", "crack", "granular_decay"]
TIER_VOCAB = ["none", "light", "medium", "severe"]  # intact, ~10%, ~30%, ~60%
DEPTH_VOCAB = ["unknown", "D0", "D1", "D2", "D3", "D4"]
COND_DIM = len(APPEARANCE_VOCAB) + len(PHYS_VOCAB) + len(TIER_VOCAB) + 1 + len(DEPTH_VOCAB) + 1  # 21

# Generic structural-prior fonts (prefer fonts not used in val/test splits)
GENERIC_FONTS = [
    "/root/Test/UniHIR/font/KaiXinSongA.ttf",
    "/root/Test/UniHIR/font/KaiXinSongB.ttf",
    "/root/Test/UniHIR/font/TH-Tshyn-P0.ttf",
    "/root/Test/UniHIR/font/TH-Tshyn-P1.ttf",
    "/root/Test/UniHIR/font/TH-Tshyn-P2.ttf",
]


def _load_cmaps():
    from fontTools.ttLib import TTFont
    cmaps = []
    for fp in GENERIC_FONTS:
        if Path(fp).exists():
            f = TTFont(fp, fontNumber=0, lazy=True)
            cmaps.append((fp, frozenset(f.getBestCmap().keys())))
            f.close()
    return cmaps


_FONT_CMAPS = None


@lru_cache(maxsize=2048)
def _render_generic_char(char: str, box_w: int, box_h: int) -> np.ndarray:
    """Render black-on-white generic TTF glyph cropped tightly and resized to (box_w, box_h)."""
    global _FONT_CMAPS
    if _FONT_CMAPS is None:
        _FONT_CMAPS = _load_cmaps()
    box_w = max(2, int(box_w))
    box_h = max(2, int(box_h))
    fp = None
    cp = ord(char) if char else -1
    for cand_fp, cmap in _FONT_CMAPS:
        if cp in cmap:
            fp = cand_fp
            break
    if fp is None:
        return np.full((box_h, box_w), 255, dtype=np.uint8)
    base = 128
    font = ImageFont.truetype(fp, int(base * 0.80))
    im = Image.new("L", (base, base), 255)
    dr = ImageDraw.Draw(im)
    bbox = dr.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    dr.text(((base - w) // 2 - bbox[0], (base - h) // 2 - bbox[1]), char, fill=0, font=font)
    arr = np.asarray(im, dtype=np.uint8)
    ys, xs = np.where(arr < 245)
    if len(xs) == 0:
        return np.full((box_h, box_w), 255, dtype=np.uint8)
    crop = Image.fromarray(arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1], mode="L")
    # uniform preserve-aspect paste onto white canvas
    cw, ch = crop.size
    sc = min(box_w / max(1, cw), box_h / max(1, ch))
    nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
    crop = crop.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (box_w, box_h), 255)
    canvas.paste(crop, ((box_w - nw) // 2, (box_h - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def encode_condition(meta: dict, rng: random.Random | None = None,
                     is_train: bool = False,
                     override: dict | None = None) -> np.ndarray:
    """Build 21-dim damage condition vector with inference-aligned dropout.

    Layout:
      [0:4]   appearance_types multi-hot (block, granular, linear, faded)
      [4:9]   physical_damage_types multi-hot (50% drop in train -> 2D-only robustness)
      [9:13]  severity_tier one-hot (none, light~10%, medium~30%, severe~60%)
      [13:14] effective_stroke_loss_ratio in [0, 1]
      [14:20] depth_level one-hot (unknown, D0..D4) (35% drop in train -> 2D-only robustness)
      [20:21] residual_depth in [0, 1]
    """
    v = np.zeros(COND_DIM, dtype=np.float32)
    app = list(meta.get("appearance_types_cond", meta.get("appearance_types", [])))
    phys = list(meta.get("physical_damage_types", meta.get("damage_types", [])))
    tier = meta.get("damage_bin", "none")
    ratio = float(meta.get("severity", {}).get("effective_stroke_loss_ratio",
                  meta.get("severity", {}).get("affected_stroke_ratio", 0.0)))
    depth_lvl = meta.get("geometry", {}).get("depth_level", "unknown")
    r_d = float(meta.get("geometry", {}).get("residual_depth_ratio", 1.0))

    if override:
        if "appearance_types" in override:
            app = list(override["appearance_types"])
        if "physical_damage_types" in override:
            phys = list(override["physical_damage_types"])
        if "damage_bin" in override:
            tier = override["damage_bin"]
        if "ratio" in override:
            ratio = float(override["ratio"])
        if "depth_level" in override:
            depth_lvl = override["depth_level"]
        if "residual_depth" in override:
            r_d = float(override["residual_depth"])

    drop_app = is_train and rng is not None and rng.random() < 0.10
    drop_phys = is_train and rng is not None and rng.random() < 0.50
    drop_tier = is_train and rng is not None and rng.random() < 0.10
    drop_ratio = is_train and rng is not None and rng.random() < 0.15
    drop_depth = is_train and rng is not None and rng.random() < 0.35

    if not drop_app:
        for a in app:
            if a in APPEARANCE_VOCAB:
                v[APPEARANCE_VOCAB.index(a)] = 1.0
    if not drop_phys:
        for p in phys:
            if p in PHYS_VOCAB:
                v[4 + PHYS_VOCAB.index(p)] = 1.0
    if not drop_tier and tier in TIER_VOCAB:
        v[9 + TIER_VOCAB.index(tier)] = 1.0
    if not drop_ratio:
        v[13] = float(np.clip(ratio, 0.0, 1.0))
    if drop_depth or depth_lvl not in DEPTH_VOCAB:
        v[14 + DEPTH_VOCAB.index("unknown")] = 1.0
        v[20] = 0.0
    else:
        v[14 + DEPTH_VOCAB.index(depth_lvl)] = 1.0
        v[20] = float(np.clip(r_d, 0.0, 1.0))
    return v


def _build_content_image(meta: dict, target_size: int, rng: random.Random | None,
                         is_train: bool) -> np.ndarray:
    """Black-on-white generic TTF character placed inside target_bbox_xyxy_cond."""
    canvas = np.full((target_size, target_size), 255, dtype=np.uint8)
    if is_train and rng is not None and rng.random() < 0.15:
        return canvas  # dropout for CFG / OCR-missing robustness
    ch = meta.get("character", "")
    if not ch:
        return canvas
    orig_res = float(meta.get("resolution", target_size))
    sc = target_size / max(1.0, orig_res)
    layout = meta.get("layout", {})
    bbox = layout.get("target_bbox_xyxy_cond") or layout.get("target_bbox_xyxy")
    if not bbox or len(bbox) != 4:
        return canvas
    x0, y0, x1, y1 = [int(round(float(val) * sc)) for val in bbox]
    if is_train and rng is not None and rng.random() < 0.30:
        x0 += rng.randint(-2, 2); y0 += rng.randint(-2, 2)
        x1 += rng.randint(-2, 2); y1 += rng.randint(-2, 2)
    bw, bh = max(4, x1 - x0), max(4, y1 - y0)
    glyph = _render_generic_char(ch, bw, bh)
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(target_size, x0 + bw), min(target_size, y0 + bh)
    if xb > xa and yb > ya:
        canvas[ya:yb, xa:xb] = glyph[ya - y0:yb - y0, xa - x0:xb - x0]
    return canvas


class SteleDataset(Dataset):
    def __init__(self, data_root: Path, split: str, image_size: int = 128,
                 limit: int = 0, use_content: bool = True, seed: int = 42):
        self.root = Path(data_root)
        self.split = split
        self.image_size = int(image_size)
        self.is_train = split == "train"
        self.use_content = use_content
        idx_path = self.root / f"index_{split}.jsonl"
        rows = [json.loads(line) for line in open(idx_path, encoding="utf-8") if line.strip()]
        if limit and limit > 0:
            rows = rows[:limit]
        self.rows = rows
        self.base_seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def _load_gray(self, path: Path) -> np.ndarray:
        im = Image.open(path).convert("L")
        if im.size != (self.image_size, self.image_size):
            im = im.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32) / 255.0

    def __getitem__(self, idx: int) -> dict:
        meta = self.rows[idx]
        d = self.root / "samples" / meta["split"] / meta["sample_id"]
        rng = random.Random(self.base_seed + idx * 10007 + (random.randint(0, 10**6) if self.is_train else 0))

        # Invert rubbing polarity to white-bg / black-ink (matches pretrained KiritiFD UNet!)
        clean_inv = 1.0 - self._load_gray(d / "clean.png")
        dam_inv = 1.0 - self._load_gray(d / "damaged.png")
        mask_gt = self._load_gray(d / "damage_mask_2d.png")
        cond_mask_path = d / "damage_mask_2d_cond.png"
        mask_cond = self._load_gray(cond_mask_path if cond_mask_path.exists() else d / "damage_mask_2d.png")

        if self.use_content:
            content = _build_content_image(meta, self.image_size, rng, self.is_train).astype(np.float32) / 255.0
        else:
            content = np.ones((self.image_size, self.image_size), dtype=np.float32)

        # Normalize to [-1, 1]
        clean_t = torch.from_numpy(clean_inv * 2.0 - 1.0).unsqueeze(0).repeat(3, 1, 1)
        dam_t = torch.from_numpy(dam_inv * 2.0 - 1.0).unsqueeze(0).repeat(3, 1, 1)
        content_t = torch.from_numpy(content * 2.0 - 1.0).unsqueeze(0)
        mask_cond_t = torch.from_numpy(mask_cond * 2.0 - 1.0).unsqueeze(0)
        mask_gt_t = torch.from_numpy(mask_gt).unsqueeze(0)

        # CFG-style dropout in training
        if self.is_train:
            if rng.random() < 0.08:
                dam_t = torch.ones_like(dam_t)
            if rng.random() < 0.10:
                mask_cond_t = -torch.ones_like(mask_cond_t)

        cond_vec = torch.from_numpy(encode_condition(meta, rng=rng, is_train=self.is_train))
        return {
            "clean": clean_t,
            "damaged": dam_t,
            "content": content_t,
            "mask_cond": mask_cond_t,
            "mask_gt": mask_gt_t,
            "cond": cond_vec,
            "sample_id": meta["sample_id"],
            "meta_tag": f"{meta.get('character','')}|{meta.get('damage_bin','')}|{'/'.join(meta.get('appearance_types',[]))}|{meta.get('geometry',{}).get('depth_level','')}",
        }


class ZeroInitFiLM(nn.Module):
    """Lightweight FiLM modulation (scale, shift) initialized strictly to identity (0, 0)."""
    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        ss = self.proj(cond_emb).to(dtype=h.dtype)
        scale, shift = ss.chunk(2, dim=1)
        return h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class SteleCondUNet(nn.Module):
    """Pretrained KiritiFD UNet2DModel with dual zero-initialized damage-condition injection:
      1) `cond_mlp(cond)` added to `temb` (modulates every Down/Mid/Up ResNet block).
      2) Per-block FiLM on `mid_block` and all `up_blocks` (controls repair strength per scale).
    """
    def __init__(self, pretrained_path: str, cond_dim: int = COND_DIM):
        super().__init__()
        self.unet = UNet2DModel.from_pretrained(pretrained_path)
        temb_dim = self.unet.time_embedding.linear_2.out_features  # 512
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, temb_dim),
        )
        # Zero-init last layer so step 0 == exact pretrained KiritiFD UNet
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)

        block_ch = list(self.unet.config.block_out_channels)
        self.mid_film = ZeroInitFiLM(temb_dim, block_ch[-1])
        self.up_films = nn.ModuleList([ZeroInitFiLM(temb_dim, ch) for ch in reversed(block_ch)])

    @property
    def config(self):
        return self.unet.config

    @property
    def dtype(self):
        return self.unet.dtype

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor | int | float,
                cond: torch.Tensor | None = None) -> torch.Tensor:
        u = self.unet
        if u.config.center_input_sample:
            sample = 2 * sample - 1.0

        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif timesteps.ndim == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])

        t_emb = u.time_proj(timesteps).to(dtype=u.dtype)
        emb = u.time_embedding(t_emb)

        cond_emb = None
        if cond is not None:
            cond_emb = self.cond_mlp(cond.to(dtype=self.cond_mlp[0].weight.dtype))
            emb = emb + cond_emb.to(dtype=emb.dtype)

        skip_sample = sample
        sample = u.conv_in(sample)

        down_res = (sample,)
        for down_block in u.down_blocks:
            if hasattr(down_block, "skip_conv"):
                sample, res, skip_sample = down_block(hidden_states=sample, temb=emb, skip_sample=skip_sample)
            else:
                sample, res = down_block(hidden_states=sample, temb=emb)
            down_res += res

        sample = u.mid_block(sample, emb)
        if cond_emb is not None:
            sample = self.mid_film(sample, cond_emb)

        skip_sample = None
        for up_block, film in zip(u.up_blocks, self.up_films):
            res = down_res[-len(up_block.resnets):]
            down_res = down_res[:-len(up_block.resnets)]
            if hasattr(up_block, "skip_conv"):
                sample, skip_sample = up_block(sample, res, emb, skip_sample)
            else:
                sample = up_block(sample, res, emb)
            if cond_emb is not None:
                sample = film(sample, cond_emb)

        sample = u.conv_norm_out(sample)
        sample = u.conv_act(sample)
        sample = u.conv_out(sample)
        return sample


@torch.no_grad()
def ddim_sample(model: SteleCondUNet, scheduler: DDIMScheduler, damaged: torch.Tensor,
                content: torch.Tensor, mask_cond: torch.Tensor, cond: torch.Tensor,
                steps: int = 25, seed: int = 1234) -> torch.Tensor:
    """Deterministic DDIM sampling; returns restored image in [-1, 1] (inverted polarity)."""
    device = damaged.device
    B, _, H, W = damaged.shape
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((B, 3, H, W), generator=gen, device=device, dtype=damaged.dtype)
    scheduler.set_timesteps(steps, device=device)
    for t in scheduler.timesteps:
        inp = torch.cat([x, damaged, content, mask_cond], dim=1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            eps = model(inp, t, cond=cond)
        step_out = scheduler.step(eps.float(), t, x.float())
        x = step_out.prev_sample.to(dtype=damaged.dtype)
    return x.clamp(-1.0, 1.0)


def _psnr(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        m = mask > 0.35
        if m.sum() < 8:
            return float("nan")
        mse = float(np.mean((pred[m] - gt[m]) ** 2))
    else:
        mse = float(np.mean((pred - gt) ** 2))
    if mse <= 1e-8:
        return 45.0
    return 10.0 * math.log10(1.0 / mse)


@torch.no_grad()
def evaluate_and_visualize(model: SteleCondUNet, val_ds: SteleDataset, device: torch.device,
                           out_dir: Path, step: int, n_vis: int = 8, ddim_steps: int = 20) -> dict:
    model.eval()
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear",
                          beta_start=0.0001, beta_end=0.02, prediction_type="sample",
                          clip_sample=True)
    # Pick diverse fixed indices across splits/damage levels
    stride = max(1, len(val_ds) // n_vis)
    idxs = [i * stride for i in range(min(n_vis, len(val_ds)))]
    items = [val_ds[i] for i in idxs]
    damaged = torch.stack([it["damaged"] for it in items]).to(device, dtype=torch.bfloat16)
    content = torch.stack([it["content"] for it in items]).to(device, dtype=torch.bfloat16)
    mask_cond = torch.stack([it["mask_cond"] for it in items]).to(device, dtype=torch.bfloat16)
    cond = torch.stack([it["cond"] for it in items]).to(device, dtype=torch.bfloat16)

    pred_inv = ddim_sample(model, sched, damaged, content, mask_cond, cond, steps=ddim_steps, seed=42)
    # Un-invert back to white-on-black stele rubbing polarity in [0, 1]
    def to_rub(t):
        return (1.0 - ((t.float().cpu().numpy() * 0.5 + 0.5).clip(0, 1))).mean(axis=1)

    pred_rub = to_rub(pred_inv)
    dam_rub = to_rub(damaged)
    gt_rub = to_rub(torch.stack([it["clean"] for it in items]))
    cnt_np = (content.float().cpu().numpy()[:, 0] * 0.5 + 0.5).clip(0, 1)
    msk_np = (mask_cond.float().cpu().numpy()[:, 0] * 0.5 + 0.5).clip(0, 1)
    msk_gt = torch.stack([it["mask_gt"] for it in items]).numpy()[:, 0]

    psnrs_all, psnrs_dmg, maes_all, maes_dmg = [], [], [], []
    sz = val_ds.image_size
    sheet = Image.new("RGB", (sz * 5, (sz + 18) * len(items)), (18, 18, 18))
    dr = ImageDraw.Draw(sheet)
    for i, it in enumerate(items):
        psnrs_all.append(_psnr(pred_rub[i], gt_rub[i]))
        p_d = _psnr(pred_rub[i], gt_rub[i], msk_gt[i])
        if not math.isnan(p_d):
            psnrs_dmg.append(p_d)
        maes_all.append(float(np.mean(np.abs(pred_rub[i] - gt_rub[i]))))
        if (msk_gt[i] > 0.35).sum() >= 8:
            maes_dmg.append(float(np.mean(np.abs(pred_rub[i][msk_gt[i] > 0.35] - gt_rub[i][msk_gt[i] > 0.35]))))
        row_imgs = [dam_rub[i], 1.0 - cnt_np[i], msk_np[i], pred_rub[i], gt_rub[i]]
        y = i * (sz + 18)
        for ci, arr in enumerate(row_imgs):
            im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode="L").convert("RGB")
            sheet.paste(im, (ci * sz, y))
        dr.text((4, y + sz + 2), f"{it['sample_id']} tier={it['meta_tag'].split('|',1)[-1]} psnr={psnrs_all[-1]:.1f}", fill=(255, 240, 180))

    sheet_path = out_dir / "eval_samples" / f"step_{step:06d}.jpg"
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path, quality=92)

    # Condition sensitivity probe on first damaged sample (light/D0 vs severe/D3 vs uncond)
    d_idx = next((k for k, it in enumerate(items) if it["mask_gt"].sum() > 20), 0)
    meta_d = val_ds.rows[idxs[d_idx]]
    c_light = torch.from_numpy(encode_condition(meta_d, override={"damage_bin": "light", "ratio": 0.10, "depth_level": "D0", "residual_depth": 1.0}))
    c_sev = torch.from_numpy(encode_condition(meta_d, override={"damage_bin": "severe", "ratio": 0.60, "depth_level": "D3", "residual_depth": 0.10}))
    c_zero = torch.zeros(COND_DIM, dtype=torch.float32)
    c_batch = torch.stack([c_light, c_sev, c_zero]).to(device, dtype=torch.bfloat16)
    cf = ddim_sample(model, sched,
                     damaged[d_idx:d_idx + 1].repeat(3, 1, 1, 1),
                     content[d_idx:d_idx + 1].repeat(3, 1, 1, 1),
                     mask_cond[d_idx:d_idx + 1].repeat(3, 1, 1, 1),
                     c_batch, steps=ddim_steps, seed=42)
    cf_rub = to_rub(cf)
    cond_l1_ls = float(np.mean(np.abs(cf_rub[0] - cf_rub[1])))
    cond_l1_lu = float(np.mean(np.abs(cf_rub[0] - cf_rub[2])))

    model.train()
    return {
        "step": step,
        "psnr_all": round(float(np.mean(psnrs_all)), 3),
        "psnr_dmg": round(float(np.mean(psnrs_dmg)), 3) if psnrs_dmg else None,
        "mae_all": round(float(np.mean(maes_all)), 4),
        "mae_dmg": round(float(np.mean(maes_dmg)), 4) if maes_dmg else None,
        "cond_sensitivity_light_vs_severe_l1": round(cond_l1_ls, 5),
        "cond_sensitivity_light_vs_uncond_l1": round(cond_l1_lu, 5),
        "sheet": str(sheet_path),
    }


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999):
    with torch.no_grad():
        for ep, mp in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--pretrained-unet", default="/root/Downloads/1099604651778_KiritiFD/unet")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--lr-cond", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--mask-weight", type=float, default=2.0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--ddim-steps", type=int, default=25)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    print(f"Loading SteleCondUNet from {args.pretrained_unet} on {device}...", flush=True)
    model = SteleCondUNet(args.pretrained_unet, cond_dim=COND_DIM).to(device)
    backbone_params = list(model.unet.parameters())
    cond_params = list(model.cond_mlp.parameters()) + list(model.mid_film.parameters()) + list(model.up_films.parameters())
    print(f"Params: backbone={sum(p.numel() for p in backbone_params)/1e6:.2f}M  "
          f"cond={sum(p.numel() for p in cond_params)/1e6:.2f}M  cond_dim={COND_DIM}", flush=True)

    # Verify zero-init equivalence vs base UNet on first call
    with torch.no_grad():
        x_chk = torch.randn(1, 8, args.image_size, args.image_size, device=device)
        t_chk = torch.tensor([500], device=device)
        c_chk = torch.ones(1, COND_DIM, device=device)
        y_base = model.unet(x_chk, t_chk).sample
        y_cond = model(x_chk, t_chk, cond=c_chk)
        diff0 = float((y_base - y_cond).abs().max().item())
        print(f"Zero-init identity check max|y_cond - y_base| = {diff0:.2e}", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    noise_sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear",
                                beta_start=0.0001, beta_end=0.02, prediction_type="sample")

    train_ds = SteleDataset(Path(args.data_root), "train", image_size=args.image_size,
                            limit=args.limit_train, seed=args.seed)
    val_ds = SteleDataset(Path(args.data_root), "val", image_size=args.image_size,
                          limit=args.limit_val, seed=args.seed + 1)
    print(f"Dataset: train={len(train_ds)} val={len(val_ds)} img_size={args.image_size}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True,
                              persistent_workers=args.num_workers > 0)

    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 1e-2},
        {"params": cond_params, "lr": args.lr_cond, "weight_decay": 1e-2},
    ], betas=(0.9, 0.999))

    def lr_mult(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=[lr_mult, lr_mult])

    log_f = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    step = 0
    t0 = time.time()
    loss_acc = 0.0
    mse_acc = 0.0
    n_acc = 0
    model.train()
    opt.zero_grad(set_to_none=True)

    data_iter = iter(train_loader)
    micro = 0
    while step < args.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        clean = batch["clean"].to(device, dtype=torch.bfloat16, non_blocking=True)
        damaged = batch["damaged"].to(device, dtype=torch.bfloat16, non_blocking=True)
        content = batch["content"].to(device, dtype=torch.bfloat16, non_blocking=True)
        mask_cond = batch["mask_cond"].to(device, dtype=torch.bfloat16, non_blocking=True)
        mask_gt = batch["mask_gt"].to(device, dtype=torch.bfloat16, non_blocking=True)
        cond = batch["cond"].to(device, dtype=torch.bfloat16, non_blocking=True)

        noise = torch.randn_like(clean)
        ts = torch.randint(0, noise_sched.config.num_train_timesteps, (clean.shape[0],), device=device).long()
        noisy = noise_sched.add_noise(clean.float(), noise.float(), ts).to(dtype=torch.bfloat16)
        unet_inp = torch.cat([noisy, damaged, content, mask_cond], dim=1)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(unet_inp, ts, cond=cond)
            # KiritiFD/AutoHDR is pretrained with prediction_type="sample" (predicts clean x_0 directly!)
            err = (pred.float() - clean.float()) ** 2
            w = 1.0 + args.mask_weight * mask_gt.float()
            loss = (err * w).mean() / args.grad_accum
            raw_mse = err.mean().detach()

        loss.backward()
        loss_acc += float(loss.item() * args.grad_accum)
        mse_acc += float(raw_mse.item())
        n_acc += 1
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            lr_sched.step()
            opt.zero_grad(set_to_none=True)
            update_ema(ema_model, model, decay=min(args.ema_decay, (1 + step) / (10 + step)))
            step += 1

            if step % args.log_every == 0 or step == 1:
                el = time.time() - t0
                avg_l = loss_acc / max(1, n_acc)
                avg_mse = mse_acc / max(1, n_acc)
                mem = torch.cuda.max_memory_allocated(device) / 1e6
                rec = {
                    "step": step, "loss": round(avg_l, 5), "raw_mse": round(avg_mse, 5),
                    "lr_bb": round(opt.param_groups[0]["lr"], 7),
                    "lr_cond": round(opt.param_groups[1]["lr"], 7),
                    "steps_per_s": round(step / max(1e-6, el), 2),
                    "peak_mem_mb": round(mem, 0),
                }
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                loss_acc = 0.0
                mse_acc = 0.0
                n_acc = 0

            if step % args.eval_every == 0 or step == args.max_steps:
                ev = evaluate_and_visualize(ema_model, val_ds, device, out_dir, step,
                                            n_vis=8, ddim_steps=args.ddim_steps)
                print("EVAL", json.dumps(ev), flush=True)
                log_f.write(json.dumps({"eval": ev}) + "\n")
                log_f.flush()

            if step % args.save_every == 0 or step == args.max_steps:
                ckpt_dir = out_dir / "checkpoints" / f"step_{step:06d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "step": step,
                    "cond_dim": COND_DIM,
                    "model_state": model.state_dict(),
                    "ema_state": ema_model.state_dict(),
                    "args": vars(args),
                }, ckpt_dir / "model.pt")
                print(f"SAVED {ckpt_dir / 'model.pt'}", flush=True)

    log_f.close()
    print("TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()
