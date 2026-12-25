"""Honest OOD-Void Generalization Stress Test for Explicit VOID_ABSTAIN (K+1) Class (on 4090).

Scientific Caveat Check:
  In `abstain_and_arm3_snr.json`, `A1_ExplicitVoid_5pct` scored `AUC=1.0000 / FPR95=0.0000`
  on `severe_flake` vs `fbm_void`, BUT train and test voids came from the SAME FBM cavity family.
  This stress test holds out **3 strictly UNSEEN void mechanisms** (ZERO overlap with train voids!):
    - `OOD_flat_abraded` : stone worn nearly flat (depth <= 0.04, low variance, NO cavity mound!)
    - `OOD_sharp_spall`  : uniform deep flat-bottom pit with jagged border (high depth, flat floor)
    - `OOD_chalk_occl`   : chaotic chalk/pockmark noise obscuring strokes (high freq, random depth)
  Tests `A0_Implicit_500cls` vs `A1_ExplicitVoid_5pct` (trained ONLY on `fbm_void`!) on
  `severe_flake` vs each unseen void type.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path("/root/Workspace/r1s_v4_exp")))
from ds_v42_causal_ocr_test import _fbm, build_split
from ds_v42_hybrid_proof import build_mixture_train
from stele3d_abstain_head_and_arm3_snr import fpr_at_95_tpr
from stele3d_ocr_3d_v2 import CHARS_500, Res3DOCR, render_12ch_batch, roc_auc


def make_ood_voids(kind: str, n: int, sz: int = 96, seed: int = 444) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    hs = []
    for _ in range(n):
        if kind == "OOD_flat_abraded":
            # Smoothly worn flat stone with faint residual ripple
            f = _fbm(sz, ((3, 0.7), (8, 0.3)), rng)
            h = np.clip(0.02 + 0.02 * f + rng.normal(0.0, 0.008, (sz, sz)), 0.0, 1.5).astype(np.float32)
        elif kind == "OOD_sharp_spall":
            # Flat-bottom deep rectangular/polygonal delamination cavity
            h = np.full((sz, sz), float(rng.uniform(0.65, 1.15)), dtype=np.float32)
            # Jagged rim mask
            pts = []
            for k in range(10):
                ang = 2 * np.pi * k / 10.0
                rr = float(rng.uniform(0.38, 0.50)) * sz
                pts.append([int(sz / 2 + rr * np.cos(ang)), int(sz / 2 + rr * np.sin(ang))])
            m = np.zeros((sz, sz), dtype=np.float32)
            cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1.0)
            m = cv2.GaussianBlur(m, (0, 0), 1.5)
            h = np.clip(h * (0.25 + 0.75 * m) + rng.normal(0.0, 0.025, (sz, sz)), 0.0, 1.5).astype(np.float32)
        else:  # OOD_chalk_occl
            # Dense high-frequency random pockmark/chalk occlusion
            f_hi = _fbm(sz, ((16, 0.45), (32, 0.35), (48, 0.20)), rng)
            h = np.clip(0.55 + 0.45 * f_hi + rng.normal(0.0, 0.08, (sz, sz)), 0.0, 1.5).astype(np.float32)
        hs.append(h)
    return torch.from_numpy(np.stack(hs)).unsqueeze(1).float()


def eval_ood_voids(model, explicit_void: bool, H_sev: torch.Tensor, ood_voids: dict, device: torch.device) -> dict:
    model.eval()
    def score_h(H):
        maxp, pread = [], []
        with torch.no_grad():
            for i in range(0, len(H), 256):
                xb = render_12ch_batch(H[i : i + 256].to(device))[:, 2:8]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    probs = F.softmax(model(xb).float(), dim=1)
                maxp.append(probs[:, : len(CHARS_500)].max(dim=1).values.cpu().numpy())
                pread.append((1.0 - probs[:, len(CHARS_500)]).cpu().numpy() if explicit_void else probs.max(dim=1).values.cpu().numpy())
        return np.concatenate(maxp), np.concatenate(pread)

    s_max, s_pr = score_h(H_sev)
    out = {}
    for k, Hv in ood_voids.items():
        v_max, v_pr = score_h(Hv)
        y = np.r_[np.ones(len(s_max)), np.zeros(len(v_max))]
        out[k] = {
            "auc_maxp": round(roc_auc(y, np.r_[s_max, v_max]), 4),
            "fpr95_maxp": fpr_at_95_tpr(y, np.r_[s_max, v_max]),
            "auc_pread": round(roc_auc(y, np.r_[s_pr, v_pr]), 4),
            "fpr95_pread": fpr_at_95_tpr(y, np.r_[s_pr, v_pr]),
            "void_mean_maxp": round(float(v_max.mean()), 4),
            "void_mean_pread": round(float(v_pr.mean()), 4),
        }
    return out


def main() -> None:
    device = torch.device("cuda:0")
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    chars = list(CHARS_500)
    f_multi3 = [pkg / "simkai.ttf", pkg / "STKAITI.TTF", pkg / "NotoSerifTC.ttf"]

    Htr_base, ytr_base = build_mixture_train(chars, f_multi3, [0.60, 0.25, 0.15, 0.00], 9000, seed=777)
    Hvoid_tr, _, _, _ = build_split(chars, f_multi3, "fbm_v42", 1800, seed=888, severities=("void",))
    H_sev, _, _, _ = build_split(chars, [pkg / "simkai.ttf"], "fbm_v42", 800, seed=9101, severities=("severe",))
    ood_voids = {
        "OOD_flat_abraded": make_ood_voids("OOD_flat_abraded", 800, seed=501),
        "OOD_sharp_spall": make_ood_voids("OOD_sharp_spall", 800, seed=502),
        "OOD_chalk_occl": make_ood_voids("OOD_chalk_occl", 800, seed=503),
    }

    res = {}
    for name, exp_v in [("A0_Implicit_500cls", False), ("A1_ExplicitVoid_5pct", True)]:
        t0 = time.time()
        torch.manual_seed(42)
        Htr = torch.cat([Htr_base, Hvoid_tr], dim=0) if exp_v else Htr_base
        ytr = torch.cat([ytr_base, torch.full((len(Hvoid_tr),), len(CHARS_500), dtype=torch.long)], dim=0) if exp_v else ytr_base
        num_cls = len(CHARS_500) + (1 if exp_v else 0)
        model = Res3DOCR(in_ch=6, num_classes=num_cls).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        epochs, bs = 16, 256
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((len(Htr) + bs - 1) // bs), eta_min=1e-4)
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(len(Htr))
            for i in range(0, len(Htr), bs):
                idx = perm[i : i + bs]
                xb = render_12ch_batch(Htr[idx].to(device))[:, 2:8]
                yb = ytr[idx].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
                loss.backward()
                opt.step()
                sched.step()
        r = eval_ood_voids(model, exp_v, H_sev, ood_voids, device)
        res[name] = r
        print(f"=== {name} ({time.time()-t0:.1f}s) ===", flush=True)
        for k, v in r.items():
            print(f"  {k:18s} | maxp AUC={v['auc_maxp']:.4f} FPR95={v['fpr95_maxp']:.4f} | pread AUC={v['auc_pread']:.4f} FPR95={v['fpr95_pread']:.4f}", flush=True)

    Path("/root/Workspace/r1s_v4_exp/ood_void_stress.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
