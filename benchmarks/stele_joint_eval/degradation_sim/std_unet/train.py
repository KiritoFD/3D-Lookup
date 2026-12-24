"""Trainer for S0 (blind), S1 (+STD 1-step), and S2 (+STD Flow Matching) Pixel U-Net.

Directly comparable against B0 (`InternVL-U` 13K LoRA) using the exact same 6 fixed
validation glyphs (`val_000002, val_000004, val_000012, val_000008, val_000013, val_000000`)
plus a balanced 64-sample val split (seen vs unseen chars).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/Test")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from benchmarks.stele_joint_eval.degradation_sim.std_unet.dataset import SteleStdDataset
from benchmarks.stele_joint_eval.degradation_sim.std_unet.model import build_std_unet

POSTER_IDS = ["val_000002", "val_000004", "val_000012", "val_000008", "val_000013", "val_000000"]


def gradient_l1_loss(pred: torch.Tensor, tgt: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = tgt[:, :, :, 1:] - tgt[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = tgt[:, :, 1:, :] - tgt[:, :, :-1, :]
    if weight is not None:
        return 0.5 * (((dx_p - dx_t).abs() * weight).mean() + ((dy_p - dy_t).abs() * weight).mean())
    return 0.5 * ((dx_p - dx_t).abs().mean() + (dy_p - dy_t).abs().mean())


def sample_shifted_t(B: int, device: torch.device, flow_shift: float = 3.0) -> torch.Tensor:
    u = torch.sigmoid(torch.randn(B, device=device))
    t = (flow_shift * u) / (1.0 + (flow_shift - 1.0) * u)
    return t.clamp(min=0.01, max=0.999)


@torch.no_grad()
def predict_batch(
    model: torch.nn.Module,
    mode: str,
    dam: torch.Tensor,
    std: torch.Tensor,
    bmask: torch.Tensor,
    fm_steps: int = 16,
    flow_shift: float = 3.0,
    seed: int = 42,
) -> torch.Tensor:
    """Return predicted clean image in [0, 1] shape [B, 1, H, W]."""
    if mode == "s0":
        inp = torch.cat([dam, bmask], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            delta = model(inp)
        return (dam + delta.float()).clamp(0.0, 1.0)
    if mode == "s1":
        inp = torch.cat([dam, std, bmask], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            delta = model(inp)
        return (dam + delta.float()).clamp(0.0, 1.0)
    if mode == "s2":
        B = dam.shape[0]
        gen = torch.Generator(device=dam.device).manual_seed(seed)
        # Shifted Euler schedule t: 1 -> 0
        us = torch.linspace(1.0, 0.0, fm_steps + 1, device=dam.device)
        ts = (flow_shift * us) / (1.0 + (flow_shift - 1.0) * us)
        # Start from pure noise in [-1, 1] space
        x = torch.randn(dam.shape, generator=gen, device=dam.device, dtype=torch.float32)
        dam_n = dam * 2.0 - 1.0
        std_n = std * 2.0 - 1.0
        for i in range(fm_steps):
            t_cur = ts[i]
            t_nxt = ts[i + 1]
            dt = t_nxt - t_cur  # negative
            t_vec = t_cur.expand(B)
            inp = torch.cat([x, dam_n, std_n, bmask], dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = model(inp, t_vec).float()
            x = x + dt * v
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)
    raise ValueError(mode)


def psnr_l1(pred: torch.Tensor, tgt: torch.Tensor) -> tuple[float, float]:
    l1 = float((pred - tgt).abs().mean().item())
    mse = float(((pred - tgt) ** 2).mean().item())
    psnr = 99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))
    return l1, psnr


def save_contact_sheet(
    out_path: Path,
    dam: torch.Tensor,
    std: torch.Tensor,
    pred: torch.Tensor,
    cln: torch.Tensor,
    metas: list[dict],
    mode: str,
    step: int,
):
    sz = 224
    cols = 4  # damaged | STD | pred | clean
    sheet = Image.new("RGB", (cols * sz, len(metas) * (sz + 22) + 28), (14, 17, 23))
    dr = ImageDraw.Draw(sheet)
    for ci, lbl in enumerate(("damaged", "STD (canon center)", f"{mode.upper()} step={step}", "clean GT")):
        dr.text((ci * sz + 8, 6), lbl, fill=(245, 195, 95))
    for i, m in enumerate(metas):
        y = 28 + i * (sz + 22)
        for ci, ten in enumerate((dam[i, 0], std[i, 0], pred[i, 0], cln[i, 0])):
            arr = (ten.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            im = Image.fromarray(arr, mode="L").convert("RGB").resize((sz - 2, sz - 2), Image.Resampling.BILINEAR)
            sheet.paste(im, (ci * sz + 1, y))
        dr.text(
            (6, y + sz),
            f"{m['sample_id']} {m['damage_bin']} seen={m['seen']} {m['psnr']:.2f}dB L1={m['l1']:.4f}",
            fill=(220, 225, 235),
        )
    sheet.save(out_path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["s0", "s1", "s2"], required=True)
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--base-channels", type=int, default=64)
    ap.add_argument("--channel-mult", default="1,2,4,8", help="e.g. 1,2,4,8 (~50M) or 1,2,4,4 (~23M)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--total-steps", type=int, default=10000, help="Cosine LR horizon (10K lets 4K extend cleanly!)")
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--grad-l1-weight", type=float, default=0.2)
    ap.add_argument("--s2-x0-l1-weight", type=float, default=0.15)
    ap.add_argument("--s2-x0-grad-weight", type=float, default=0.05)
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--fm-infer-steps", type=int, default=16)
    ap.add_argument("--val-samples", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)

    cmult = tuple(int(x) for x in args.channel_mult.split(","))
    model = build_std_unet(args.mode, base_channels=args.base_channels, channel_mult=cmult).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.mode.upper()}] StdPixelUNet base={args.base_channels} mult={cmult} params={n_params:.2f}M", flush=True)

    train_ds = SteleStdDataset(args.data_root, split="train", size=args.size, is_train=True, std_jitter=True)
    val_ds = SteleStdDataset(args.data_root, split="val", size=args.size, is_train=False, max_samples=args.val_samples, seed=42)
    poster_ds = SteleStdDataset(args.data_root, split="val", size=args.size, is_train=False, sample_ids=POSTER_IDS)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(val_ds, batch_size=min(8, args.val_samples), shuffle=False, num_workers=4, pin_memory=True)
    poster_loader = DataLoader(poster_ds, batch_size=len(POSTER_IDS), shuffle=False, num_workers=2)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=True)
    sched_steps = max(args.max_steps, args.total_steps)

    def lr_mult(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        p = float(s - args.warmup_steps) / float(max(1, sched_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)
    log_f = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")

    @torch.no_grad()
    def run_eval(step: int):
        model.eval()
        seen_p, unseen_p, all_p, all_l = [], [], [], []
        for batch in val_loader:
            dam = batch["damaged"].to(device)
            cln = batch["clean"].to(device)
            std = batch["std"].to(device)
            bm = batch["bbox_mask"].to(device)
            pred = predict_batch(model, args.mode, dam, std, bm, fm_steps=args.fm_infer_steps, flow_shift=args.flow_shift)
            for i in range(dam.shape[0]):
                l1, ps = psnr_l1(pred[i : i + 1], cln[i : i + 1])
                all_p.append(ps)
                all_l.append(l1)
                (seen_p if batch["seen"][i] else unseen_p).append(ps)

        # Poster 6 fixed glyphs (same as B0 InternVL-U 13K!)
        pb = next(iter(poster_loader))
        pdam = pb["damaged"].to(device)
        pcln = pb["clean"].to(device)
        pstd = pb["std"].to(device)
        pbm = pb["bbox_mask"].to(device)
        ppred = predict_batch(model, args.mode, pdam, pstd, pbm, fm_steps=args.fm_infer_steps, flow_shift=args.flow_shift, seed=42)
        pmetas = []
        poster_psnrs, poster_l1s = [], []
        ev_dir = out_dir / f"eval_{step:05d}"
        ev_dir.mkdir(parents=True, exist_ok=True)
        for i in range(pdam.shape[0]):
            l1, ps = psnr_l1(ppred[i : i + 1], pcln[i : i + 1])
            poster_psnrs.append(round(ps, 2))
            poster_l1s.append(round(l1, 4))
            sid = pb["sample_id"][i]
            arr = (ppred[i, 0].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            Image.fromarray(arr, mode="L").save(ev_dir / f"{sid}.png")
            if step == 0:
                for tag, ten in (("damaged", pdam), ("std", pstd), ("clean", pcln)):
                    a0 = (ten[i, 0].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
                    Image.fromarray(a0, mode="L").save(ev_dir / f"{sid}_{tag}.png")
            pmetas.append({
                "sample_id": sid, "character": pb["character"][i],
                "damage_bin": pb["damage_bin"][i], "seen": int(pb["seen"][i]),
                "psnr": round(ps, 2), "l1": round(l1, 4),
                "std_font": pb["std_font"][i],
            })
        save_contact_sheet(ev_dir / "contact.jpg", pdam, pstd, ppred, pcln, pmetas, args.mode, step)

        rec = {
            "eval_step": step,
            "val_psnr": round(float(np.mean(all_p)), 2),
            "val_l1": round(float(np.mean(all_l)), 4),
            "val_seen_psnr": round(float(np.mean(seen_p)), 2) if seen_p else 0.0,
            "val_unseen_psnr": round(float(np.mean(unseen_p)), 2) if unseen_p else 0.0,
            "poster_psnr": round(float(np.mean(poster_psnrs)), 2),
            "poster_l1": round(float(np.mean(poster_l1s)), 4),
            "poster_per_sample": pmetas,
        }
        (ev_dir / "metrics.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"EVAL [{args.mode.upper()}] step={step} val={rec['val_psnr']:.2f}dB "
            f"(seen={rec['val_seen_psnr']:.2f} unseen={rec['val_unseen_psnr']:.2f}) "
            f"poster={rec['poster_psnr']:.2f}dB L1={rec['poster_l1']:.4f}",
            flush=True,
        )
        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()
        model.train()

    run_eval(0)
    model.train()
    opt.zero_grad(set_to_none=True)
    it = iter(train_loader)
    step = micro = 0
    loss_acc = main_acc = grad_acc = 0.0
    t_start = time.time()

    while step < args.max_steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)

        dam = batch["damaged"].to(device, non_blocking=True)
        cln = batch["clean"].to(device, non_blocking=True)
        std = batch["std"].to(device, non_blocking=True)
        bm = batch["bbox_mask"].to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.mode in ("s0", "s1"):
                inp = torch.cat([dam, bm], dim=1) if args.mode == "s0" else torch.cat([dam, std, bm], dim=1)
                delta = model(inp)
                pred = dam + delta.float()
                l_main = (pred - cln).abs().mean()
                l_grad = gradient_l1_loss(pred, cln)
                loss_raw = l_main + args.grad_l1_weight * l_grad
            else:
                B = dam.shape[0]
                t = sample_shifted_t(B, device, flow_shift=args.flow_shift)
                t_bc = t.view(B, 1, 1, 1)
                x0 = cln * 2.0 - 1.0
                dam_n = dam * 2.0 - 1.0
                std_n = std * 2.0 - 1.0
                noise = torch.randn_like(x0)
                xt = (1.0 - t_bc) * x0 + t_bc * noise
                v_tgt = noise - x0
                inp = torch.cat([xt, dam_n, std_n, bm], dim=1)
                v_pred = model(inp, t).float()
                l_main = ((v_pred - v_tgt) ** 2).mean()
                x0_hat = ((xt - t_bc * v_pred) + 1.0) * 0.5
                w = (1.0 - t_bc).clamp(min=0.05)
                l_x0 = ((x0_hat - cln).abs() * w).mean()
                l_grad = gradient_l1_loss(x0_hat, cln, weight=w)
                loss_raw = l_main + args.s2_x0_l1_weight * l_x0 + args.s2_x0_grad_weight * l_grad
            loss = loss_raw / args.grad_accum

        loss.backward()
        loss_acc += float(loss_raw.item())
        main_acc += float(l_main.item())
        grad_acc += float(l_grad.item())
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            lr_sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0 or step == 1:
                el = time.time() - t_start
                denom = args.log_every * args.grad_accum if step > 1 else args.grad_accum
                sps = step / max(1e-6, el)
                eff_bs = args.batch_size * args.grad_accum
                eta_m = (args.max_steps - step) / max(1e-6, sps) / 60.0
                rec = {
                    "step": step,
                    "imgs": step * eff_bs,
                    "loss": round(loss_acc / denom, 5),
                    "main": round(main_acc / denom, 5),
                    "aux": round(grad_acc / denom, 5),
                    "lr": round(opt.param_groups[0]["lr"], 7),
                    "imgs_per_s": round(sps * eff_bs, 2),
                    "eta_min": round(eta_m, 1),
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
                }
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                loss_acc = main_acc = grad_acc = 0.0

            if step % args.eval_every == 0 or step == args.max_steps:
                run_eval(step)

            if step % args.save_every == 0 or step == args.max_steps:
                cp = out_dir / f"ckpt_step_{step:05d}.pt"
                torch.save({
                    "step": step, "mode": args.mode, "params_m": n_params,
                    "args": vars(args), "model": model.state_dict(), "opt": opt.state_dict(),
                }, cp)
                print(f"SAVED {cp}", flush=True)

    log_f.close()
    print(f"DONE [{args.mode.upper()}] {step} steps in {(time.time()-t_start)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
