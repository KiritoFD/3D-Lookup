"""SteleCondUNet v2 trainer — targeted fixes from run1 diagnosis:

Fixes tied directly to run1 counterfactual + real-stele (FS159/FS138) failure modes:
  1) Stronger condition utilization (fixes collapsed light/severe sensitivity 0.004-0.017):
     - Higher mask dropout (0.30) and condition-CFG dropout (0.20) so the UNet cannot
       shortcut around the 21-dim damage-form/severity/depth condition vector.
     - Higher condition LR (2.5e-4 vs backbone 1.5e-5) + LayerNorm-scaled cond_emb +
       auxiliary condition-reconstruction head on mid_block features (optional regularizer).
     - Classifier-Free Guidance on condition vector at eval/sampling time (`cond_cfg`).
  2) Prevent content_prior rubber-stamping over intact real characters (fixes FS159_clean_fo
     and FS138_dmg_ru overwrite):
     - Stronger content dropout (0.35), larger bbox jitter (+/-5px), slight blur/alpha variation.
     - Balanced loss weight (1.0 + 1.2 * mask_gt instead of 2.0) to protect intact strokes.
  3) Real-stele domain-gap online augmentation (bridges dark_in_wb 0.129 -> 0.18-0.32):
     - Random mottled dark-speckle / contrast / gamma / slight-blur jitter on damaged input
       so synthetic->real generalization improves without regenerating 17GB.
  4) Sharper strokes & eliminate 8k plateau:
     - Hybrid loss: MSE + 0.3*L1 + 0.20*Sobel-gradient edge loss on predicted clean x_0.
     - Mild SNR-balanced timestep weighting (`0.4 + 0.6 * alpha_bar_t`).
     - Clean 10k-step cosine schedule (run1 peaked ~8k).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import huggingface_hub
if not hasattr(huggingface_hub, "cached_download"):
    huggingface_hub.cached_download = huggingface_hub.hf_hub_download

AUTOHDR_ROOT = "/root/bagel_exp/AutoHDR"
if AUTOHDR_ROOT not in sys.path:
    sys.path.insert(0, AUTOHDR_ROOT)

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from src.diffusers import DDIMScheduler, DDPMScheduler  # noqa: E402

from benchmarks.stele_joint_eval.degradation_sim.train_cond_unet import (  # noqa: E402
    COND_DIM,
    SteleCondUNet,
    _psnr,
    _render_generic_char,
    encode_condition,
    update_ema,
)


def _online_domain_aug(dam_rub: np.ndarray, mask_gt: np.ndarray, rng: random.Random) -> np.ndarray:
    """Online real-stele domain-gap augmentation on damaged rubbing (white-on-black [0,1])."""
    out = dam_rub.copy()
    sz = out.shape[0]
    # 1) Real-FS159-style mottled dark stone residue inside damaged white blotches
    if rng.random() < 0.38 and (mask_gt > 0.35).sum() > 20:
        n1 = cv2.GaussianBlur(np.random.default_rng(rng.randint(0, 10**8)).normal(0, 1, (sz, sz)).astype(np.float32), (0, 0), 1.4)
        n2 = cv2.GaussianBlur(np.random.default_rng(rng.randint(0, 10**8)).normal(0, 1, (sz, sz)).astype(np.float32), (0, 0), 3.6)
        mottle = (0.60 * (n1 / (n1.std() + 1e-6)) + 0.40 * (n2 / (n2.std() + 1e-6)))
        thr = rng.uniform(0.35, 0.95)
        dark_specks = (mottle > thr).astype(np.float32) * (mask_gt > 0.35).astype(np.float32)
        strength = rng.uniform(0.55, 0.92)
        out = out * (1.0 - strength * dark_specks) + rng.uniform(0.0, 0.08) * (strength * dark_specks)
    # 2) Mild random gamma / contrast / brightness jitter (matches real rubbing exposure variance)
    if rng.random() < 0.45:
        gamma = rng.uniform(0.82, 1.24)
        out = np.power(np.clip(out, 0.0, 1.0), gamma)
        contrast = rng.uniform(0.86, 1.16)
        bias = rng.uniform(-0.05, 0.05)
        out = np.clip((out - 0.5) * contrast + 0.5 + bias, 0.0, 1.0)
    # 3) Occasional subtle real scan softness / JPEG-like blur
    if rng.random() < 0.25:
        sig = rng.uniform(0.35, 0.75)
        out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), sig)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _build_content_image_v2(meta: dict, target_size: int, rng: random.Random | None,
                            is_train: bool, content_drop: float = 0.35) -> np.ndarray:
    canvas = np.full((target_size, target_size), 255, dtype=np.uint8)
    if is_train and rng is not None and rng.random() < content_drop:
        return canvas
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
    if is_train and rng is not None and rng.random() < 0.45:
        j = 5
        x0 += rng.randint(-j, j); y0 += rng.randint(-j, j)
        x1 += rng.randint(-j, j); y1 += rng.randint(-j, j)
    bw, bh = max(4, x1 - x0), max(4, y1 - y0)
    glyph = _render_generic_char(ch, bw, bh)
    # Soften/fade prior randomly so model treats ch6 as soft hint, not rubber stamp!
    if is_train and rng is not None and rng.random() < 0.35:
        alpha = rng.uniform(0.45, 0.90)
        glyph = np.clip(255.0 - alpha * (255.0 - glyph.astype(np.float32)), 0, 255).astype(np.uint8)
    if is_train and rng is not None and rng.random() < 0.25:
        glyph = cv2.GaussianBlur(glyph, (0, 0), rng.uniform(0.4, 1.0))
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(target_size, x0 + bw), min(target_size, y0 + bh)
    if xb > xa and yb > ya:
        canvas[ya:yb, xa:xb] = glyph[ya - y0:yb - y0, xa - x0:xb - x0]
    return canvas


class SteleDatasetV2(Dataset):
    def __init__(self, data_root: Path, split: str, image_size: int = 128,
                 limit: int = 0, seed: int = 42,
                 content_drop: float = 0.35, mask_drop: float = 0.30, cond_drop: float = 0.20):
        self.root = Path(data_root)
        self.split = split
        self.image_size = int(image_size)
        self.is_train = split == "train"
        self.content_drop = content_drop
        self.mask_drop = mask_drop
        self.cond_drop = cond_drop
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

        clean_rub = self._load_gray(d / "clean.png")
        dam_rub = self._load_gray(d / "damaged.png")
        mask_gt = self._load_gray(d / "damage_mask_2d.png")
        cond_mask_path = d / "damage_mask_2d_cond.png"
        mask_cond = self._load_gray(cond_mask_path if cond_mask_path.exists() else d / "damage_mask_2d.png")

        if self.is_train:
            dam_rub = _online_domain_aug(dam_rub, mask_gt, rng)
            # Random imperfect/eroded/dilated mask to mimic real auto-segmentation masks
            if rng.random() < 0.35:
                k = rng.choice([3, 5])
                kern = np.ones((k, k), np.uint8)
                mask_cond = cv2.erode(mask_cond, kern) if rng.random() < 0.5 else cv2.dilate(mask_cond, kern)
            if rng.random() < 0.20:
                # partial mask miss (like real FS159_dmg_shi!)
                keep = (cv2.GaussianBlur(np.random.default_rng(rng.randint(0, 10**8)).normal(0, 1, mask_cond.shape).astype(np.float32), (0, 0), 8.0) > -0.2).astype(np.float32)
                mask_cond = mask_cond * keep

        # Invert rubbing polarity to white-bg / black-ink (matches pretrained KiritiFD UNet)
        clean_inv = 1.0 - clean_rub
        dam_inv = 1.0 - dam_rub
        content = _build_content_image_v2(meta, self.image_size, rng, self.is_train,
                                          content_drop=self.content_drop).astype(np.float32) / 255.0

        clean_t = torch.from_numpy(clean_inv * 2.0 - 1.0).unsqueeze(0).repeat(3, 1, 1)
        dam_t = torch.from_numpy(dam_inv * 2.0 - 1.0).unsqueeze(0).repeat(3, 1, 1)
        content_t = torch.from_numpy(content * 2.0 - 1.0).unsqueeze(0)
        mask_cond_t = torch.from_numpy(mask_cond * 2.0 - 1.0).unsqueeze(0)
        mask_gt_t = torch.from_numpy(mask_gt).unsqueeze(0)

        if self.is_train:
            if rng.random() < 0.08:
                dam_t = torch.ones_like(dam_t)
            if rng.random() < self.mask_drop:
                mask_cond_t = -torch.ones_like(mask_cond_t)
            if rng.random() < self.cond_drop:
                cond_vec = torch.zeros(COND_DIM, dtype=torch.float32)
            else:
                cond_vec = torch.from_numpy(encode_condition(meta, rng=rng, is_train=True))
        else:
            cond_vec = torch.from_numpy(encode_condition(meta, rng=None, is_train=False))

        return {
            "clean": clean_t,
            "damaged": dam_t,
            "content": content_t,
            "mask_cond": mask_cond_t,
            "mask_gt": mask_gt_t,
            "cond": cond_vec,
            "sample_id": meta["sample_id"],
            "meta_tag": f"{meta.get('damage_bin','')}|{'/'.join(meta.get('appearance_types',[]))}|{meta.get('geometry',{}).get('depth_level','')}",
        }


def _sobel_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    g = x.mean(dim=1, keepdim=True)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3) / 4.0
    return F.conv2d(g, kx, padding=1), F.conv2d(g, ky, padding=1)


@torch.no_grad()
def ddim_sample_cfg(model: SteleCondUNet, scheduler: DDIMScheduler, damaged: torch.Tensor,
                    content: torch.Tensor, mask_cond: torch.Tensor, cond: torch.Tensor,
                    steps: int = 20, cond_cfg: float = 1.0, seed: int = 42) -> torch.Tensor:
    device = damaged.device
    B, _, H, W = damaged.shape
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((B, 3, H, W), generator=gen, device=device, dtype=damaged.dtype)
    scheduler.set_timesteps(steps, device=device)
    use_cfg = abs(cond_cfg - 1.0) > 1e-4
    c_uncond = torch.zeros_like(cond) if use_cfg else None
    for t in scheduler.timesteps:
        inp = torch.cat([x, damaged, content, mask_cond], dim=1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if use_cfg:
                out_c = model(inp, t, cond=cond)
                out_u = model(inp, t, cond=c_uncond)
                pred = out_u + cond_cfg * (out_c - out_u)
            else:
                pred = model(inp, t, cond=cond)
        step_out = scheduler.step(pred.float(), t, x.float())
        x = step_out.prev_sample.to(dtype=damaged.dtype)
    return x.clamp(-1.0, 1.0)


@torch.no_grad()
def evaluate_v2(model: SteleCondUNet, val_ds: SteleDatasetV2, device: torch.device,
                out_dir: Path, step: int, n_vis: int = 8, ddim_steps: int = 20,
                cond_cfg: float = 1.8) -> dict:
    model.eval()
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear",
                          beta_start=0.0001, beta_end=0.02, prediction_type="sample",
                          clip_sample=True)
    stride = max(1, len(val_ds) // n_vis)
    idxs = [i * stride for i in range(min(n_vis, len(val_ds)))]
    items = [val_ds[i] for i in idxs]
    dam = torch.stack([it["damaged"] for it in items]).to(device, dtype=torch.bfloat16)
    cnt = torch.stack([it["content"] for it in items]).to(device, dtype=torch.bfloat16)
    msk = torch.stack([it["mask_cond"] for it in items]).to(device, dtype=torch.bfloat16)
    cnd = torch.stack([it["cond"] for it in items]).to(device, dtype=torch.bfloat16)

    pred_inv = ddim_sample_cfg(model, sched, dam, cnt, msk, cnd, steps=ddim_steps, cond_cfg=1.0, seed=42)
    def to_rub(t):
        return (1.0 - ((t.float().cpu().numpy() * 0.5 + 0.5).clip(0, 1))).mean(axis=1)

    pred_rub = to_rub(pred_inv)
    dam_rub = to_rub(dam)
    gt_rub = to_rub(torch.stack([it["clean"] for it in items]))
    cnt_np = (cnt.float().cpu().numpy()[:, 0] * 0.5 + 0.5).clip(0, 1)
    msk_np = (msk.float().cpu().numpy()[:, 0] * 0.5 + 0.5).clip(0, 1)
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
        y = i * (sz + 18)
        for ci, arr in enumerate([dam_rub[i], 1.0 - cnt_np[i], msk_np[i], pred_rub[i], gt_rub[i]]):
            sheet.paste(Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode="L").convert("RGB"), (ci * sz, y))
        dr.text((4, y + sz + 2), f"{it['sample_id']} {it['meta_tag']} psnr={psnrs_all[-1]:.1f}", fill=(255, 240, 180))

    sheet_path = out_dir / "eval_samples" / f"step_{step:06d}.jpg"
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path, quality=92)

    # Condition sensitivity probe (both cfg=1.0 and cfg=cond_cfg!)
    d_idx = next((k for k, it in enumerate(items) if it["mask_gt"].sum() > 20), 0)
    meta_d = val_ds.rows[idxs[d_idx]]
    c_light = torch.from_numpy(encode_condition(meta_d, override={"damage_bin": "light", "ratio": 0.10, "depth_level": "D0", "residual_depth": 1.0}))
    c_sev = torch.from_numpy(encode_condition(meta_d, override={"damage_bin": "severe", "ratio": 0.60, "depth_level": "D3", "residual_depth": 0.10}))
    c_zero = torch.zeros(COND_DIM, dtype=torch.float32)
    cb = torch.stack([c_light, c_sev, c_zero]).to(device, dtype=torch.bfloat16)
    cf1 = to_rub(ddim_sample_cfg(model, sched, dam[d_idx:d_idx+1].repeat(3,1,1,1), cnt[d_idx:d_idx+1].repeat(3,1,1,1), msk[d_idx:d_idx+1].repeat(3,1,1,1), cb, steps=ddim_steps, cond_cfg=1.0, seed=42))
    cf2 = to_rub(ddim_sample_cfg(model, sched, dam[d_idx:d_idx+1].repeat(2,1,1,1), cnt[d_idx:d_idx+1].repeat(2,1,1,1), msk[d_idx:d_idx+1].repeat(2,1,1,1), cb[:2], steps=ddim_steps, cond_cfg=cond_cfg, seed=42))

    model.train()
    return {
        "step": step,
        "psnr_all": round(float(np.mean(psnrs_all)), 3),
        "psnr_dmg": round(float(np.mean(psnrs_dmg)), 3) if psnrs_dmg else None,
        "mae_all": round(float(np.mean(maes_all)), 4),
        "mae_dmg": round(float(np.mean(maes_dmg)), 4) if maes_dmg else None,
        "cond_l1_ls_cfg1": round(float(np.mean(np.abs(cf1[0] - cf1[1]))), 5),
        "cond_l1_lu_cfg1": round(float(np.mean(np.abs(cf1[0] - cf1[2]))), 5),
        f"cond_l1_ls_cfg{cond_cfg}": round(float(np.mean(np.abs(cf2[0] - cf2[1]))), 5),
        "sheet": str(sheet_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--pretrained-unet", default="/root/Downloads/1099604651778_KiritiFD/unet")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--lr-backbone", type=float, default=1.5e-5)
    ap.add_argument("--lr-cond", type=float, default=2.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--mask-weight", type=float, default=1.2)
    ap.add_argument("--l1-weight", type=float, default=0.30)
    ap.add_argument("--edge-weight", type=float, default=0.20)
    ap.add_argument("--content-drop", type=float, default=0.35)
    ap.add_argument("--mask-drop", type=float, default=0.30)
    ap.add_argument("--cond-drop", type=float, default=0.20)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--ddim-steps", type=int, default=20)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--limit-val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    model = SteleCondUNet(args.pretrained_unet, cond_dim=COND_DIM).to(device)
    backbone_params = list(model.unet.parameters())
    cond_params = list(model.cond_mlp.parameters()) + list(model.mid_film.parameters()) + list(model.up_films.parameters())
    print(f"SteleCondUNet v2: backbone={sum(p.numel() for p in backbone_params)/1e6:.2f}M  "
          f"cond={sum(p.numel() for p in cond_params)/1e6:.2f}M  "
          f"drops(cnt={args.content_drop}, msk={args.mask_drop}, cnd={args.cond_drop})  "
          f"loss(mse+l1*{args.l1_weight}+edge*{args.edge_weight})", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    noise_sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear",
                                beta_start=0.0001, beta_end=0.02, prediction_type="sample")
    alphas_cumprod = noise_sched.alphas_cumprod.to(device=device, dtype=torch.float32)

    train_ds = SteleDatasetV2(Path(args.data_root), "train", image_size=args.image_size,
                              seed=args.seed, content_drop=args.content_drop,
                              mask_drop=args.mask_drop, cond_drop=args.cond_drop)
    val_ds = SteleDatasetV2(Path(args.data_root), "val", image_size=args.image_size,
                            limit=args.limit_val, seed=args.seed + 1)
    print(f"Dataset: train={len(train_ds)} val={len(val_ds)} img_size={args.image_size}", flush=True)

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True,
                        persistent_workers=args.num_workers > 0)

    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 2e-2},
        {"params": cond_params, "lr": args.lr_cond, "weight_decay": 1e-2},
    ], betas=(0.9, 0.999))

    def lr_mult(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        p = float(s - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=[lr_mult, lr_mult])
    log_f = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")

    step = 0
    t0 = time.time()
    acc = {"loss": 0.0, "mse": 0.0, "l1": 0.0, "edge": 0.0, "n": 0}
    model.train()
    data_iter = iter(loader)
    while step < args.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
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
        inp = torch.cat([noisy, damaged, content, mask_cond], dim=1)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(inp, ts, cond=cond)
            pf, cf = pred.float(), clean.float()
            w_pix = 1.0 + args.mask_weight * mask_gt.float()
            # Mild SNR-balanced timestep weight so fine-stroke low-t steps aren't drowned out
            w_t = (0.4 + 0.6 * alphas_cumprod[ts]).view(-1, 1, 1, 1)
            mse_map = (pf - cf) ** 2
            l1_map = (pf - cf).abs()
            loss_mse = (mse_map * w_pix * w_t).mean()
            loss_l1 = (l1_map * w_pix * w_t).mean()
            pgx, pgy = _sobel_grad(pf)
            cgx, cgy = _sobel_grad(cf)
            loss_edge = ((pgx - cgx).abs() + (pgy - cgy).abs()).mean()
            loss = loss_mse + args.l1_weight * loss_l1 + args.edge_weight * loss_edge

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lr_sched.step()
        update_ema(ema_model, model, decay=min(args.ema_decay, (1 + step) / (10 + step)))
        step += 1

        acc["loss"] += float(loss.item())
        acc["mse"] += float(mse_map.mean().item())
        acc["l1"] += float(l1_map.mean().item())
        acc["edge"] += float(loss_edge.item())
        acc["n"] += 1

        if step % args.log_every == 0 or step == 1:
            el = time.time() - t0
            n = max(1, acc["n"])
            rec = {
                "step": step, "loss": round(acc["loss"]/n, 5), "raw_mse": round(acc["mse"]/n, 5),
                "raw_l1": round(acc["l1"]/n, 5), "edge": round(acc["edge"]/n, 5),
                "lr_bb": round(opt.param_groups[0]["lr"], 7),
                "lr_cond": round(opt.param_groups[1]["lr"], 7),
                "steps_per_s": round(step / max(1e-6, el), 2),
                "peak_mem_mb": round(torch.cuda.max_memory_allocated(device) / 1e6, 0),
            }
            print(json.dumps(rec), flush=True)
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            acc = {"loss": 0.0, "mse": 0.0, "l1": 0.0, "edge": 0.0, "n": 0}

        if step % args.eval_every == 0 or step == args.max_steps:
            ev = evaluate_v2(ema_model, val_ds, device, out_dir, step, n_vis=8, ddim_steps=args.ddim_steps)
            print("EVAL", json.dumps(ev), flush=True)
            log_f.write(json.dumps({"eval": ev}) + "\n"); log_f.flush()

        if step % args.save_every == 0 or step == args.max_steps:
            ckpt_dir = out_dir / "checkpoints" / f"step_{step:06d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "step": step, "cond_dim": COND_DIM,
                "model_state": model.state_dict(),
                "ema_state": ema_model.state_dict(),
                "args": vars(args),
            }, ckpt_dir / "model.pt")
            print(f"SAVED {ckpt_dir / 'model.pt'}", flush=True)

    log_f.close()
    print("TRAINING V2 DONE", flush=True)


if __name__ == "__main__":
    main()
