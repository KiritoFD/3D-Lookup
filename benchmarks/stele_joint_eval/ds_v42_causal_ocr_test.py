"""Track 1.2b Part 5: Downstream Causal Proof — Does DS-V4.2 FBM + Multi-Font Improve Stele3D-OCR?

Hypothesis:
  We calibrated DS-V4.2 `F0_fbm_base` (continuous terraced FBM rock-exfoliation + multi-font)
  against real FPHDR rubbings under gauge-anchored `Arm3`. Now test whether THAT calibrated
  damage generator causally improves downstream `Stele3D-OCR` (`Ortho6_R4_20`, 6 ch) on:
    1. Out-of-distribution damage morphology (smooth vs FBM vs real-like terraced cliff + cracks);
    2. Out-of-distribution UNSEEN stele calligraphy fonts (`ZCOOLXiaoWei`, `MaShanZheng`);
    3. Extreme void-abstain calibration (`ROC-AUC` of max-softmax vs 94%+ destroyed cavities).

Controlled 3-Arm Training (identical backbone, budget, 500 chars, 96x96, 6 ch `D+R4+Slope`):
  - G0_Smooth_SingleFont : legacy smooth Gaussian ellipses + `simkai` only
  - G1_JaggedOval_Multi  : `R2_08`-style jagged ovals + micro-pits + 3 fonts
  - G2_FBM_V42_Multi     : calibrated `DS-V4.2 F0_fbm_base` continuous terraced FBM + 3 fonts
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path("/root/Workspace/r1s_v4_exp")))
from stele3d_ocr_3d_v2 import CHARS_500, Res3DOCR, render_12ch_batch, roc_auc, select_arm


def _fbm(sz: int, octaves, rng: np.random.Generator) -> np.ndarray:
    acc = np.zeros((sz, sz), dtype=np.float32)
    for g, w in octaves:
        n = rng.normal(0.0, 1.0, (g, g)).astype(np.float32)
        acc += w * cv2.resize(n, (sz, sz), interpolation=cv2.INTER_CUBIC if g <= 16 else cv2.INTER_LINEAR)
    return (acc - acc.mean()) / max(1e-4, acc.std())


def _apply_damage(h0: np.ndarray, mode: str, severity: str, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    sz = h0.shape[0]
    h = h0.copy()
    is_void = False
    if severity == "intact":
        return np.clip(h + rng.normal(0.0, 0.012, (sz, sz)).astype(np.float32), 0.0, 1.5), False
    if severity == "shallow":
        scale = float(rng.uniform(0.14, 0.34))
        h *= scale
        return np.clip(h + rng.normal(0.0, 0.018, (sz, sz)).astype(np.float32), 0.0, 1.5), False
    if severity == "void":
        is_void = True
        fbm = _fbm(sz, ((4, 0.5), (10, 0.3), (24, 0.2)), rng)
        h = np.maximum(h * 0.03, np.clip(0.85 + 0.35 * fbm, 0.3, 1.4))
        return np.clip(h + rng.normal(0.0, 0.02, (sz, sz)).astype(np.float32), 0.0, 1.5), is_void

    # medium or severe carving loss
    sev = 0.38 if severity == "medium" else 0.62
    if mode == "smooth":
        nb = int(rng.integers(1, 3)) if severity == "medium" else int(rng.integers(2, 5))
        dmg = np.zeros((sz, sz), dtype=np.float32)
        for _ in range(nb):
            cx, cy = int(rng.integers(16, sz - 16)), int(rng.integers(16, sz - 16))
            rx, ry = int(rng.integers(12, 26)), int(rng.integers(12, 26))
            tmp = np.zeros((sz, sz), dtype=np.float32)
            cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
            dmg = np.maximum(dmg, cv2.GaussianBlur(tmp, (11, 11), 3.0) * float(rng.uniform(0.7, 1.2) * (1.0 + 0.3 * sev)))
        h = np.maximum(h, dmg)
        noise_sd = 0.020
    elif mode == "jagged_oval":
        frac = _fbm(sz, ((6, 0.4), (16, 0.35), (40, 0.25)), rng)
        nb = int(rng.integers(2, 5)) if severity == "medium" else int(rng.integers(3, 7))
        dmg = np.zeros((sz, sz), dtype=np.float32)
        for _ in range(nb):
            cx, cy = int(rng.integers(12, sz - 12)), int(rng.integers(12, sz - 12))
            rx, ry = int(rng.integers(10, 24)), int(rng.integers(10, 26))
            tmp = np.zeros((sz, sz), dtype=np.float32)
            cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
            tmp = cv2.GaussianBlur(tmp, (9, 9), 2.5)
            jag = np.clip((tmp + 0.38 * frac - 0.32) / 0.40, 0.0, 1.0)
            dmg = np.maximum(dmg, jag * float(rng.uniform(0.7, 1.25)))
        # micro-pits
        for _ in range(int(rng.integers(3, 9))):
            px, py = int(rng.integers(8, sz - 8)), int(rng.integers(8, sz - 8))
            cv2.circle(dmg, (px, py), int(rng.integers(2, 5)), float(rng.uniform(0.5, 1.0)), -1)
        h = np.maximum(h, dmg)
        noise_sd = 0.032
    else:  # "fbm_v42" — continuous terraced FBM rock exfoliation!
        fbm = _fbm(sz, ((3, 0.42), (7, 0.30), (16, 0.18), (36, 0.10)), rng)
        thr = 0.35 if severity == "medium" else -0.15
        thr += float(rng.normal(0.0, 0.25))
        raw = np.clip((fbm - thr) / 1.15, 0.0, 1.0)
        shelf = 0.55 * np.power(raw, 0.65) + 0.45 * np.power(raw, 1.65)
        shelf = cv2.GaussianBlur(shelf, (0, 0), 1.4)
        tex = _fbm(sz, ((16, 0.55), (40, 0.45)), rng)
        dmg = np.clip(shelf * (1.0 + 0.14 * tex) * float(rng.uniform(0.75, 1.25)), 0.0, 1.45)
        h = np.maximum(h, dmg)
        noise_sd = 0.012

    h = np.clip(h + rng.normal(0.0, noise_sd, (sz, sz)).astype(np.float32), 0.0, 1.5)
    return h, is_void


def build_split(chars, fonts, mode, n_per_regime, sz=96, seed=42, severities=("intact", "shallow", "medium", "severe")):
    rng = np.random.default_rng(seed)
    # Cache fonts by (f_idx, fs) for speed
    fcache: dict[tuple[int, int], ImageFont.FreeTypeFont] = {}
    hs, ys, regs, voids = [], [], [], []
    for r_idx, sev in enumerate(severities):
        for _ in range(n_per_regime):
            c_idx = int(rng.integers(0, len(chars)))
            f_idx = int(rng.integers(0, len(fonts)))
            fs = int(sz * rng.uniform(0.70, 0.84))
            key = (f_idx, fs)
            if key not in fcache:
                fcache[key] = ImageFont.truetype(str(fonts[f_idx]), fs)
            canvas = Image.new("L", (sz, sz), 0)
            draw = ImageDraw.Draw(canvas)
            ox = (sz - fs) // 2 + int(rng.integers(-4, 5))
            oy = (sz - fs) // 2 + int(rng.integers(-4, 5))
            draw.text((ox, oy), chars[c_idx], fill=255, font=fcache[key])
            mask = (np.asarray(canvas, dtype=np.float32) / 255.0) > 0.25
            dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
            h0 = np.clip(dist / float(rng.uniform(2.6, 4.4)), 0.0, 1.0) * float(rng.uniform(0.72, 1.18))
            h, is_v = _apply_damage(h0, mode, sev, rng)
            hs.append(h)
            ys.append(c_idx)
            regs.append(r_idx)
            voids.append(1 if is_v else 0)
    return (
        torch.from_numpy(np.stack(hs)).unsqueeze(1).float(),
        torch.tensor(ys, dtype=torch.long),
        np.asarray(regs),
        np.asarray(voids),
    )


def eval_set(model, H, y, regs, sev_names, device):
    model.eval()
    preds, confs = [], []
    with torch.no_grad():
        for i in range(0, len(H), 256):
            hb = H[i : i + 256].to(device)
            xb = select_arm(render_12ch_batch(hb), "V3_Raking4_Geom")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
            probs = F.softmax(logits.float(), dim=1)
            c, p = probs.max(dim=1)
            preds.append(p.cpu().numpy())
            confs.append(c.cpu().numpy())
    preds = np.concatenate(preds)
    confs = np.concatenate(confs)
    yv = y.numpy()
    by_reg = {}
    for ri, nm in enumerate(sev_names):
        m = regs == ri
        if nm == "void":
            by_reg["void_mean_conf"] = round(float(confs[m].mean()), 4)
        else:
            by_reg[nm] = round(100.0 * float((preds[m] == yv[m]).mean()), 2)
    non_void = np.isin(regs, [i for i, nm in enumerate(sev_names) if nm != "void"])
    acc_all = round(100.0 * float((preds[non_void] == yv[non_void]).mean()), 2)
    res = {"all": acc_all, "by_regime": by_reg}
    if "void" in sev_names:
        vi = sev_names.index("void")
        labels = (regs != vi).astype(np.float64)
        res["void_auc"] = round(roc_auc(labels, confs), 4)
    return res


def main() -> None:
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    out_dir = Path("/root/Workspace/r1s_v4_exp/ds_v42_causal_ocr")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t0 = time.time()

    chars = list(CHARS_500)
    f_simkai = [pkg / "simkai.ttf"]
    f_multi3 = [pkg / "simkai.ttf", pkg / "STKAITI.TTF", pkg / "NotoSerifTC.ttf"]
    f_unseen = [pkg / "ZCOOLXiaoWei-Regular.ttf", pkg / "MaShanZheng-Regular.ttf"]

    print(f"Building shared strictly held-out OOD test suites ({len(chars)} chars)...", flush=True)
    test_suites = {
        "T_smooth_seen": build_split(chars, f_simkai, "smooth", 600, seed=9001, severities=("intact", "shallow", "medium", "severe", "void")),
        "T_fbm_seen": build_split(chars, f_simkai, "fbm_v42", 600, seed=9002, severities=("intact", "shallow", "medium", "severe", "void")),
        "T_jagged_seen": build_split(chars, f_simkai, "jagged_oval", 600, seed=9003, severities=("intact", "shallow", "medium", "severe", "void")),
        "T_fbm_unseen_zcool": build_split(chars, [f_unseen[0]], "fbm_v42", 500, seed=9004, severities=("intact", "shallow", "medium", "severe")),
        "T_fbm_unseen_mashan": build_split(chars, [f_unseen[1]], "fbm_v42", 500, seed=9005, severities=("intact", "shallow", "medium", "severe")),
    }
    sev5 = ("intact", "shallow", "medium", "severe", "void")
    sev4 = ("intact", "shallow", "medium", "severe")

    arms = [
        ("G0_Smooth_SingleFont", f_simkai, "smooth"),
        ("G1_JaggedOval_Multi3", f_multi3, "jagged_oval"),
        ("G2_FBM_V42_Multi3", f_multi3, "fbm_v42"),
        ("G3_FBM_V42_SingleFont", f_simkai, "fbm_v42"),
    ]

    summary = {"arms": {}}
    for ai, (name, fonts, mode) in enumerate(arms):
        ta = time.time()
        torch.manual_seed(42)
        np.random.seed(42)
        # 36,000 train samples (9,000 x 4 severities)
        Htr, ytr, _, _ = build_split(chars, fonts, mode, 9000, seed=100 + ai * 17, severities=sev4)
        model = Res3DOCR(in_ch=6, num_classes=len(chars)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        epochs = 16
        bs = 256
        steps_total = epochs * ((len(Htr) + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_total, eta_min=1e-4)
        g_dev = torch.Generator(device=device).manual_seed(42 + ai)

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(Htr))
            for i in range(0, len(Htr), bs):
                idx = perm[i : i + bs]
                hb = Htr[idx].to(device)
                xb = select_arm(render_12ch_batch(hb), "V3_Raking4_Geom")
                yb = ytr[idx].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
                loss.backward()
                opt.step()
                sched.step()

        res = {"wall_s": round(time.time() - ta, 1)}
        for tname, (Xt, yt, rt, _) in test_suites.items():
            sn = sev5 if "seen" in tname else sev4
            res[tname] = eval_set(model, Xt, yt, rt, sn, device)
        res["avg_fbm_unseen"] = round(0.5 * (res["T_fbm_unseen_zcool"]["all"] + res["T_fbm_unseen_mashan"]["all"]), 2)
        res["avg_all_dmg_seen"] = round((res["T_smooth_seen"]["all"] + res["T_fbm_seen"]["all"] + res["T_jagged_seen"]["all"]) / 3.0, 2)
        summary["arms"][name] = res
        print(
            f"  [{name:22s}] {res['wall_s']:5.1f}s | sm={res['T_smooth_seen']['all']:.2f}% "
            f"fbm={res['T_fbm_seen']['all']:.2f}% jag={res['T_jagged_seen']['all']:.2f}% "
            f"| AVG_SEEN={res['avg_all_dmg_seen']:.2f}% | UNSEEN_Z={res['T_fbm_unseen_zcool']['all']:.2f}% "
            f"UNSEEN_M={res['T_fbm_unseen_mashan']['all']:.2f}% | AVG_UNSEEN={res['avg_fbm_unseen']:.2f}% "
            f"| voidAUC_fbm={res['T_fbm_seen']['void_auc']:.4f}",
            flush=True,
        )

    summary["wall_s"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== DS-V4.2 CAUSAL OCR TRANSFER COMPLETE ({summary['wall_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
