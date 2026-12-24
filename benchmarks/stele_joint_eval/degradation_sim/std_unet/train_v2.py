"""Clean trainer for StdAlignUNet v2:
  - 100% pure untouched `stele_sim_v3_simkai_sw1_128k` (NO masks / NO extra noise!)
  - Fixed-center `simkai.ttf`, `sw=1` STD (zero offset/scale leakage!)
  - Cross-Attention spatial alignment (`StdEncoder` -> `CrossAttn2d` with 2D sin-cos PE)
  - Clean loss: `L1 + 0.2 * gradient_L1`
  - Causal STD monitor evaluated directly on unmodified `val` & `severe` subsets!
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
sys.path.insert(0, "/root/bagel_exp/qimg-pkgs")

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from benchmarks.stele_joint_eval.degradation_sim.std_unet.dataset_v2 import SteleStdPureDataset
from benchmarks.stele_joint_eval.degradation_sim.std_unet.model_v2 import StdAlignUNet

POSTER_IDS = ["val_000002", "val_000004", "val_000012", "val_000008", "val_000013", "val_000000"]


def gradient_l1_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = tgt[:, :, :, 1:] - tgt[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = tgt[:, :, 1:, :] - tgt[:, :, :-1, :]
    return 0.5 * ((dx_p - dx_t).abs().mean() + (dy_p - dy_t).abs().mean())


def psnr_l1(pred: torch.Tensor, tgt: torch.Tensor) -> tuple[float, float]:
    l1 = float((pred - tgt).abs().mean().item())
    mse = float(((pred - tgt) ** 2).mean().item())
    return l1, (99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse)))


def save_contact_sheet(out_path: Path, dam, std, pred_ok, pred_bad, cln, metas, step: int):
    sz = 192
    cols = 5  # damaged | STD (simkai sw=1) | pred(OK) | pred(WRONG) | clean GT
    sheet = Image.new("RGB", (cols * sz, len(metas) * (sz + 20) + 28), (14, 17, 23))
    dr = ImageDraw.Draw(sheet)
    for ci, lbl in enumerate(("damaged (pure)", "STD (simkai sw=1)", f"v2 OK (s={step})", "v2 WRONG STD", "clean GT")):
        dr.text((ci * sz + 6, 6), lbl, fill=(245, 200, 100))
    for i, m in enumerate(metas):
        y = 28 + i * (sz + 20)
        for ci, ten in enumerate((dam[i, 0], std[i, 0], pred_ok[i, 0], pred_bad[i, 0], cln[i, 0])):
            arr = (ten.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            im = Image.fromarray(arr, mode="L").convert("RGB").resize((sz - 2, sz - 2), Image.Resampling.NEAREST)
            sheet.paste(im, (ci * sz + 1, y))
        dr.text(
            (6, y + sz),
            f"{m['sample_id']} ok={m['ok_psnr']:.2f}dB bad={m['bad_psnr']:.2f}dB (d={m['delta']:+.2f}) seen={m['seen']}",
            fill=(220, 225, 235),
        )
    sheet.save(out_path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--base-channels", type=int, default=80)
    ap.add_argument("--std-base-channels", type=int, default=48)
    ap.add_argument("--channel-mult", default="1,2,4,4")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--max-steps", type=int, default=16000)
    ap.add_argument("--total-steps", type=int, default=16000)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--grad-l1-weight", type=float, default=0.2)
    ap.add_argument("--val-samples", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", default="")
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
    model = StdAlignUNet(
        in_channels=2, out_channels=1, base_channels=args.base_channels,
        channel_mult=cmult, std_base_channels=args.std_base_channels, xattn_levels=(2, 3),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[StdAlignUNet v2 PURE] base={args.base_channels} std_base={args.std_base_channels} mult={cmult} params={n_params:.2f}M", flush=True)

    train_ds = SteleStdPureDataset(args.data_root, split="train", size=args.size, std_stroke_w=1)
    val_ds = SteleStdPureDataset(args.data_root, split="val", size=args.size, max_samples=args.val_samples, seed=42, std_stroke_w=1)
    sev_val_ds = SteleStdPureDataset(args.data_root, split="val", size=args.size, max_samples=64, seed=42, std_stroke_w=1, damage_bins=("severe",))
    poster_ds = SteleStdPureDataset(args.data_root, split="val", size=args.size, sample_ids=POSTER_IDS, std_stroke_w=1)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    sev_val_loader = DataLoader(sev_val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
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

    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0))
        lr_sched.last_epoch = start_step
        print(f"RESUMED from {args.resume} at step={start_step}", flush=True)

    @torch.no_grad()
    def run_eval(step: int):
        model.eval()
        val_p, val_s, val_u = [], [], []
        for b in val_loader:
            dam, cln, std, bm = b["damaged"].to(device), b["clean"].to(device), b["std"].to(device), b["bbox_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = (dam + model(torch.cat([dam, bm], dim=1), std).float()).clamp(0, 1)
            for i in range(dam.shape[0]):
                _, ps = psnr_l1(pred[i : i + 1], cln[i : i + 1])
                val_p.append(ps)
                (val_s if b["seen"][i] else val_u).append(ps)

        # Causal STD check directly on unmodified `severe` validation samples!
        sv_ok, sv_bad, sv_zero, l1_diffs = [], [], [], []
        for b in sev_val_loader:
            dam, cln, std, bm = b["damaged"].to(device), b["clean"].to(device), b["std"].to(device), b["bbox_mask"].to(device)
            inp = torch.cat([dam, bm], dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p_ok = (dam + model(inp, std).float()).clamp(0, 1)
                p_bad = (dam + model(inp, std.roll(1, dims=0)).float()).clamp(0, 1)
                p_z = (dam + model(inp, torch.zeros_like(std)).float()).clamp(0, 1)
            l1_diffs.append(float((p_ok - p_bad).abs().mean().item()))
            for i in range(dam.shape[0]):
                _, pok = psnr_l1(p_ok[i : i + 1], cln[i : i + 1])
                _, pbd = psnr_l1(p_bad[i : i + 1], cln[i : i + 1])
                _, pz = psnr_l1(p_z[i : i + 1], cln[i : i + 1])
                sv_ok.append(pok); sv_bad.append(pbd); sv_zero.append(pz)

        pb = next(iter(poster_loader))
        pdam, pcln, pstd, pbm = pb["damaged"].to(device), pb["clean"].to(device), pb["std"].to(device), pb["bbox_mask"].to(device)
        pinp = torch.cat([pdam, pbm], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pp_ok = (pdam + model(pinp, pstd).float()).clamp(0, 1)
            pp_bad = (pdam + model(pinp, pstd.roll(1, dims=0)).float()).clamp(0, 1)
        pmetas, poks, pl1s = [], [], []
        ev_dir = out_dir / f"eval_{step:05d}"
        ev_dir.mkdir(parents=True, exist_ok=True)
        for i in range(pdam.shape[0]):
            lok, pok = psnr_l1(pp_ok[i : i + 1], pcln[i : i + 1])
            _, pbd = psnr_l1(pp_bad[i : i + 1], pcln[i : i + 1])
            poks.append(pok); pl1s.append(lok)
            sid = pb["sample_id"][i]
            arr = (pp_ok[i, 0].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            Image.fromarray(arr, mode="L").save(ev_dir / f"{sid}.png")
            pmetas.append({
                "sample_id": sid, "seen": int(pb["seen"][i]),
                "ok_psnr": round(pok, 2), "bad_psnr": round(pbd, 2), "delta": round(pok - pbd, 2),
            })
        save_contact_sheet(ev_dir / "contact.jpg", pdam, pstd, pp_ok, pp_bad, pcln, pmetas, step)

        rec = {
            "eval_step": step,
            "val_psnr": round(float(np.mean(val_p)), 2),
            "val_seen": round(float(np.mean(val_s)), 2),
            "val_unseen": round(float(np.mean(val_u)), 2),
            "poster_psnr": round(float(np.mean(poks)), 2),
            "poster_l1": round(float(np.mean(pl1s)), 4),
            "sev_ok_psnr": round(float(np.mean(sv_ok)), 2),
            "sev_bad_psnr": round(float(np.mean(sv_bad)), 2),
            "sev_zero_psnr": round(float(np.mean(sv_zero)), 2),
            "sev_delta_std_db": round(float(np.mean(sv_ok) - np.mean(sv_bad)), 2),
            "sev_l1_ok_vs_bad": round(float(np.mean(l1_diffs)), 5),
        }
        (ev_dir / "metrics.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(
            f"EVAL step={step:5d} | val={rec['val_psnr']:.2f}dB (S={rec['val_seen']:.2f}/U={rec['val_unseen']:.2f}) | "
            f"poster={rec['poster_psnr']:.2f}dB L1={rec['poster_l1']:.4f} | "
            f"SEV ok={rec['sev_ok_psnr']:.2f} bad={rec['sev_bad_psnr']:.2f} zero={rec['sev_zero_psnr']:.2f} "
            f"dSTD={rec['sev_delta_std_db']:+.2f}dB L1diff={rec['sev_l1_ok_vs_bad']:.5f}",
            flush=True,
        )
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        model.train()

    if start_step == 0:
        run_eval(0)
    model.train()
    opt.zero_grad(set_to_none=True)
    it = iter(train_loader)
    step = start_step
    micro = 0
    loss_acc = main_acc = grad_acc = 0.0
    t_start = time.time()

    while step < args.max_steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(train_loader)
            b = next(it)

        dam = b["damaged"].to(device, non_blocking=True)
        cln = b["clean"].to(device, non_blocking=True)
        std = b["std"].to(device, non_blocking=True)
        bm = b["bbox_mask"].to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            delta = model(torch.cat([dam, bm], dim=1), std)
            pred = dam + delta.float()
            l_main = (pred - cln).abs().mean()
            l_grad = gradient_l1_loss(pred, cln)
            loss_raw = l_main + args.grad_l1_weight * l_grad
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
                sps = (step - start_step) / max(1e-6, el)
                eff_bs = args.batch_size * args.grad_accum
                eta_m = (args.max_steps - step) / max(1e-6, sps) / 60.0
                rec = {
                    "step": step, "imgs": step * eff_bs,
                    "loss": round(loss_acc / denom, 5),
                    "main": round(main_acc / denom, 5),
                    "grad": round(grad_acc / denom, 5),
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
                    "step": step, "arch": "StdAlignUNet_v2_pure", "params_m": n_params,
                    "args": vars(args), "model": model.state_dict(), "opt": opt.state_dict(),
                }, cp)
                print(f"SAVED {cp}", flush=True)

    log_f.close()
    print(f"DONE [StdAlignUNet v2 PURE] {step} steps in {(time.time()-t_start)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
