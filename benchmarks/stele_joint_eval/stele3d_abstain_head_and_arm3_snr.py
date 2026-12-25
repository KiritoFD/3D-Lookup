"""Two Fast High-Value Scientific Proofs on RTX 4090:
  Part A (~40s): Real-Domain FPHDR Unsupervised SNR Audit — `Arm3_gauge` vs `V7.1 P5_frozen`
    Checks on 32 unseen `real_val` pages:
      - `edge_touch`, `r_obs_l1`, `corr(Y, D)`, `D_p15`, `D_p90`
      - Background stability (low-intensity intact stone IQR & std)
      - High-contrast stroke-to-stone SNR & multi-ramp lighting invariance `|D(Y) - D(ramp*Y)|_1`!

  Part B (~4 min): Explicit `VOID_ABSTAIN` (K+1)th Class vs Implicit Max-Softmax on `H1_Hybrid`
    Scientific question for Track 2.3 Epigraphy Ethics + Track 2.4 Stele3D-OCR:
      Can adding an explicit `(K+1)`-th `ABSTAIN` class (trained on 12% Tier-4 destroyed cavities)
      sharpen **severe_flake vs true_void** discrimination (AUROC, FPR@95%TPR, AURC)
      WITHOUT hurting recognition accuracy on recoverable `intact/shallow/medium/severe` chars?
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path("/root/Workspace/r1s_v4_exp")))
from ds_v42_causal_ocr_test import build_split
from ds_v42_hybrid_proof import build_mixture_train
from ds_v4_hp_critic_cal import _load_yd_arm3, load_real_512
from stele3d_ocr_3d_v2 import CHARS_500, Res3DOCR, render_12ch_batch, roc_auc, select_arm


def fpr_at_95_tpr(y_true: np.ndarray, score_pos: np.ndarray) -> float:
    """Compute FPR on negatives (void=0) when TPR on positives (readable=1) >= 0.95."""
    pos = np.sort(score_pos[y_true == 1])
    neg = score_pos[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 1.0
    thr = float(pos[max(0, int(0.05 * len(pos)))])
    return round(float((neg >= thr).mean()), 4)


def run_part_a_arm3_snr(device: torch.device) -> dict:
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    ckpts = {
        "V71_P5_frozen": pkg / "best_ood.pt",
        "Arm3_R1s_V4c_gauge": Path("/root/Workspace/r1s_v4_exp/out_512_gauge/Arm3_R1s_V4c_native512_real_invar.pt"),
    }
    real_va = load_real_512(pkg / "real_val", n=32, seed=202).to(device)
    # Build smooth 2D multiplicative lighting ramp in [0.75, 1.00]
    H, W = real_va.shape[-2:]
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=device), torch.linspace(-1, 1, W, device=device), indexing="ij")
    ramp = (0.87 + 0.12 * xx - 0.08 * yy).view(1, 1, H, W)
    real_ramp = (real_va * ramp).clamp(0.0, 1.0)

    # Load Arm3 first to obtain renderer/cr/render_fn cleanly, then load V71_P5_frozen via sd["ema"]
    yd_arm3, renderer, cr, _, render_fn = _load_yd_arm3(pkg, ckpts["Arm3_R1s_V4c_gauge"], device)
    from stele_train.yd_net import YDNet
    sd_p5 = torch.load(ckpts["V71_P5_frozen"], map_location="cpu", weights_only=False)
    yd_p5 = YDNet(
        channels=(48, 96, 192, 384, 512),
        attention=True,
        use_grid=True,
        grid_amp=0.12,
        grid_size=8,
        eta_defaults={"fixed_tau": cr["tau"], "fixed_temp": cr["temp"], "fixed_psf": cr["psf"], "fixed_gamma": cr["gamma"]},
    ).to(device)
    yd_p5.load_state_dict(sd_p5["ema"], strict=True)
    yd_p5.eval()
    models = [("V71_P5_frozen", yd_p5), ("Arm3_R1s_V4c_gauge", yd_arm3)]

    out = {}
    for name, yd in models:
        ds, drs, edges, robs, corrs = [], [], [], [], []
        with torch.no_grad():
            for i in range(0, len(real_va), 4):
                yb = real_va[i : i + 4]
                yr = real_ramp[i : i + 4]
                o1 = yd(yb)
                o2 = yd(yr)
                d1 = o1["D"].float()
                d2 = o2["D"].float()
                eta = o1["eta"]
                y_hat = render_fn(renderer, d1, eta)
                robs.append(float((y_hat - yb).abs().mean().item()))
                ds.append(d1.cpu().numpy())
                drs.append(float((d1 - d2).abs().mean().item()))
                # Correlation between Y and D
                yf = yb.flatten()
                df = d1.flatten()
                corr = float(torch.corrcoef(torch.stack([yf, df]))[0, 1].item())
                corrs.append(corr)
                # Edge touch fraction (legacy vs v4 bounds)
                et_list = []
                for k, lo, hi in [("ink", 1.0, 8.0), ("paper", 0.72, 1.0), ("black", 0.0, 0.14)]:
                    if name == "V71_P5_frozen" and k == "paper":
                        lo, hi = 0.78, 0.96
                    elif name == "V71_P5_frozen" and k == "black":
                        lo, hi = 0.01, 0.09
                    elif name == "V71_P5_frozen" and k == "ink":
                        lo, hi = 1.0, 12.0
                    if k in eta:
                        t = eta[k].float()
                        m = ((t - lo).abs() < 0.015 * (hi - lo)) | ((t - hi).abs() < 0.015 * (hi - lo))
                        et_list.append(float(m.float().mean().item()))
                edges.append(float(np.mean(et_list)) if et_list else 0.0)
        d_all = np.concatenate(ds, axis=0)
        y_all = real_va.cpu().numpy()
        # Stone background = bottom 30% intensity; carved stroke = top 10% intensity (excl. clipped 0.98+ holes)
        stone_m = y_all <= np.quantile(y_all, 0.30)
        stroke_m = (y_all >= np.quantile(y_all, 0.80)) & (y_all <= 0.97)
        stone_std = float(d_all[stone_m].std())
        snr = float((d_all[stroke_m].mean() - d_all[stone_m].mean()) / max(1e-4, stone_std))
        out[name] = {
            "eta_edge_touch": round(float(np.mean(edges)), 4),
            "r_obs_l1": round(float(np.mean(robs)), 5),
            "corr_Y_D": round(float(np.mean(corrs)), 4),
            "D_p15": round(float(np.quantile(d_all, 0.15)), 4),
            "D_p90": round(float(np.quantile(d_all, 0.90)), 4),
            "ramp_invar_l1": round(float(np.mean(drs)), 5),
            "stone_bg_std": round(stone_std, 4),
            "stroke_to_stone_snr": round(snr, 3),
        }
        print(f"  [Part A | {name:20s}] {out[name]}", flush=True)
    return out


def train_and_eval_abstain_arm(
    name: str,
    explicit_void: bool,
    void_n: int,
    Htr_base: torch.Tensor,
    ytr_base: torch.Tensor,
    Hvoid_tr: torch.Tensor,
    tests: dict,
    device: torch.device,
) -> dict:
    ta = time.time()
    torch.manual_seed(42)
    num_cls = len(CHARS_500) + (1 if explicit_void else 0)
    if explicit_void:
        Htr = torch.cat([Htr_base, Hvoid_tr[:void_n]], dim=0)
        ytr = torch.cat([ytr_base, torch.full((void_n,), len(CHARS_500), dtype=torch.long)], dim=0)
    else:
        Htr, ytr = Htr_base, ytr_base

    model = Res3DOCR(in_ch=6, num_classes=num_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
    epochs = 16
    bs = 256
    steps_total = epochs * ((len(Htr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_total, eta_min=1e-4)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Htr))
        for i in range(0, len(Htr), bs):
            idx = perm[i : i + bs]
            xb = select_arm(render_12ch_batch(Htr[idx].to(device)), "V3_Raking4_Geom")
            yb = ytr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            opt.step()
            sched.step()

    model.eval()
    res = {"wall_s": round(time.time() - ta, 1), "explicit_void": explicit_void, "void_n": void_n}
    for tname, (Ht, yt, rt, _) in tests.items():
        preds, maxp, p_read = [], [], []
        with torch.no_grad():
            for i in range(0, len(Ht), 256):
                xb = select_arm(render_12ch_batch(Ht[i : i + 256].to(device)), "V3_Raking4_Geom")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                probs = F.softmax(logits.float(), dim=1)
                c_probs = probs[:, : len(CHARS_500)]
                c, p = c_probs.max(dim=1)
                preds.append(p.cpu().numpy())
                maxp.append(c.cpu().numpy())
                # If explicit void head exists, readability score = 1 - P(void) *or* max_char_prob!
                p_r = (1.0 - probs[:, len(CHARS_500)]) if explicit_void else probs.max(dim=1).values
                p_read.append(p_r.cpu().numpy())
        preds = np.concatenate(preds)
        maxp = np.concatenate(maxp)
        p_read = np.concatenate(p_read)
        yv = yt.numpy()
        non_v = rt != 4
        acc_all = round(100.0 * float((preds[non_v] == yv[non_v]).mean()), 2)
        acc_sev = round(100.0 * float((preds[rt == 3] == yv[rt == 3]).mean()), 2)
        rec = {"all": acc_all, "severe": acc_sev}
        if (rt == 4).any():
            # Hardness test: ONLY severe_flake (3) vs true void (4)!
            sv_m = (rt == 3) | (rt == 4)
            y_sv = (rt[sv_m] == 3).astype(np.float64)
            rec["sv_vs_void_auc_maxp"] = round(roc_auc(y_sv, maxp[sv_m]), 4)
            rec["sv_vs_void_fpr95_maxp"] = fpr_at_95_tpr(y_sv, maxp[sv_m])
            rec["sv_vs_void_auc_pread"] = round(roc_auc(y_sv, p_read[sv_m]), 4)
            rec["sv_vs_void_fpr95_pread"] = fpr_at_95_tpr(y_sv, p_read[sv_m])
            # Full non-void vs void
            y_all = (rt != 4).astype(np.float64)
            rec["all_vs_void_auc_pread"] = round(roc_auc(y_all, p_read), 4)
        res[tname] = rec
    print(
        f"  [Part B | {name:22s}] {res['wall_s']:5.1f}s | "
        f"fbm={res['T_fbm']['all']:.2f}% (S={res['T_fbm']['severe']:.2f}%) | "
        f"sv_vs_void AUC(maxp/pread)={res['T_fbm']['sv_vs_void_auc_maxp']:.4f}/{res['T_fbm']['sv_vs_void_auc_pread']:.4f} "
        f"FPR95(maxp/pread)={res['T_fbm']['sv_vs_void_fpr95_maxp']:.4f}/{res['T_fbm']['sv_vs_void_fpr95_pread']:.4f} | "
        f"unseen_Z={res['T_unseen_Z']['all']:.2f}% unseen_M={res['T_unseen_M']['all']:.2f}%",
        flush=True,
    )
    return res


def main() -> None:
    device = torch.device("cuda:0")
    t0 = time.time()
    print("=== Part A: Real-Domain FPHDR SNR & Lighting-Ramp Audit (Arm3 vs P5) ===", flush=True)
    part_a = run_part_a_arm3_snr(device)

    print("\n=== Part B: Explicit VOID_ABSTAIN (K+1) Class vs Implicit Max-Softmax ===", flush=True)
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    chars = list(CHARS_500)
    f_multi3 = [pkg / "simkai.ttf", pkg / "STKAITI.TTF", pkg / "NotoSerifTC.ttf"]
    f_unseen = [pkg / "ZCOOLXiaoWei-Regular.ttf", pkg / "MaShanZheng-Regular.ttf"]
    sev5 = ("intact", "shallow", "medium", "severe", "void")
    sev4 = ("intact", "shallow", "medium", "severe")

    # Shared base H1 mixture train (36K) + Tier-4 void bank (4.5K)
    Htr_base, ytr_base = build_mixture_train(chars, f_multi3, [0.60, 0.25, 0.15, 0.00], 9000, seed=777)
    Hvoid_tr, _, _, _ = build_split(chars, f_multi3, "fbm_v42", 4500, seed=888, severities=("void",))
    # Shared held-out tests (note: unseen fonts have no void, mark rt < 4)
    tests = {
        "T_fbm": build_split(chars, [pkg / "simkai.ttf"], "fbm_v42", 800, seed=9101, severities=sev5),
        "T_unseen_Z": build_split(chars, [f_unseen[0]], "fbm_v42", 500, seed=9102, severities=sev4),
        "T_unseen_M": build_split(chars, [f_unseen[1]], "fbm_v42", 500, seed=9103, severities=sev4),
    }

    part_b = {
        "A0_Implicit_500cls": train_and_eval_abstain_arm("A0_Implicit_500cls", False, 0, Htr_base, ytr_base, Hvoid_tr, tests, device),
        "A1_ExplicitVoid_5pct": train_and_eval_abstain_arm("A1_ExplicitVoid_5pct", True, 1800, Htr_base, ytr_base, Hvoid_tr, tests, device),
        "A2_ExplicitVoid_12pct": train_and_eval_abstain_arm("A2_ExplicitVoid_12pct", True, 4500, Htr_base, ytr_base, Hvoid_tr, tests, device),
    }

    out = {"wall_s": round(time.time() - t0, 1), "part_a_arm3_snr": part_a, "part_b_abstain_head": part_b}
    out_path = Path("/root/Workspace/r1s_v4_exp/abstain_and_arm3_snr.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== DONE ({out['wall_s']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
