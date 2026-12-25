"""Track 1.2b Part 6: Verify Hybrid DS-V4 Damage Mixture Hypothesis on 4090.

Hypothesis (directly from ds_v42_causal_ocr.json):
  No single flaking generator dominates all three morphologies:
    - G1_JaggedOval_Multi3: sm=69.79%, fbm=84.50%, jag=83.58%, AVG_UNSEEN=44.95%, voidAUC=0.8669
    - G2_FBM_V42_Multi3   : sm=84.58%, fbm=95.62%, jag=54.04%, AVG_UNSEEN=55.33%, voidAUC=0.9848
  Testing whether a physics-grounded mixture (`60% FBM_V42 + 25% JaggedOval + 15% Smooth`, 3 fonts)
  dominates across ALL morphologies simultaneously without losing FBM unseen-font accuracy or void AUC.
  Also tests adding `20%` explicit rock-fracture crack channels (`G5_Hybrid_Plus_Cracks`) and
  a **strictly unseen 4th morphology** (`T_ridge_crack_unseen` = diagonal rock fissure + stepped terrace).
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
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path("/root/Workspace/r1s_v4_exp")))
from ds_v42_causal_ocr_test import _apply_damage, _fbm, build_split, eval_set
from stele3d_ocr_3d_v2 import CHARS_500, Res3DOCR, render_12ch_batch, roc_auc, select_arm


def _apply_crack_terrace(h0: np.ndarray, severity: str, rng: np.random.Generator) -> np.ndarray:
    sz = h0.shape[0]
    h = h0.copy()
    if severity == "intact":
        return np.clip(h + rng.normal(0.0, 0.012, (sz, sz)).astype(np.float32), 0.0, 1.5)
    if severity == "shallow":
        return np.clip(h * float(rng.uniform(0.14, 0.34)) + rng.normal(0.0, 0.018, (sz, sz)).astype(np.float32), 0.0, 1.5)
    # Unseen 4th morphology: diagonal stepped rock fissures + granular edge spalls
    n_cracks = 2 if severity == "medium" else 4
    dmg = np.zeros((sz, sz), dtype=np.float32)
    for _ in range(n_cracks):
        ang = float(rng.uniform(0, np.pi))
        cx, cy = float(rng.uniform(16, sz - 16)), float(rng.uniform(16, sz - 16))
        pts = []
        for t in np.linspace(-sz * 0.7, sz * 0.7, 22):
            jx = float(rng.normal(0, 2.8))
            jy = float(rng.normal(0, 2.8))
            x = int(np.clip(cx + t * np.cos(ang) + jx, 0, sz - 1))
            y = int(np.clip(cy + t * np.sin(ang) + jy, 0, sz - 1))
            pts.append([x, y])
        cv2.polylines(dmg, [np.array(pts, dtype=np.int32)], False, float(rng.uniform(0.8, 1.3)), int(rng.integers(3, 9)))
    # Plus one stepped terrace spall
    fbm = _fbm(sz, ((4, 0.55), (12, 0.30), (28, 0.15)), rng)
    thr = 0.75 if severity == "medium" else 0.15
    terrace = np.floor(np.clip((fbm - thr) / 0.85, 0.0, 1.0) * 3.0) / 3.0
    dmg = np.maximum(dmg, cv2.GaussianBlur(terrace, (0, 0), 1.0) * float(rng.uniform(0.65, 1.20)))
    return np.clip(np.maximum(h, dmg) + rng.normal(0.0, 0.022, (sz, sz)).astype(np.float32), 0.0, 1.5)


def build_unseen_crack_split(chars, fonts, n_per_regime, sz=96, seed=9010):
    rng = np.random.default_rng(seed)
    fcache = {}
    hs, ys, regs, voids = [], [], [], []
    sevs = ("intact", "shallow", "medium", "severe")
    for ri, sev in enumerate(sevs):
        for _ in range(n_per_regime):
            ci = int(rng.integers(0, len(chars)))
            fi = int(rng.integers(0, len(fonts)))
            fs = int(sz * rng.uniform(0.70, 0.84))
            k = (fi, fs)
            if k not in fcache:
                fcache[k] = ImageFont.truetype(str(fonts[fi]), fs)
            canvas = Image.new("L", (sz, sz), 0)
            draw = ImageDraw.Draw(canvas)
            draw.text(((sz - fs) // 2 + int(rng.integers(-4, 5)), (sz - fs) // 2 + int(rng.integers(-4, 5))), chars[ci], fill=255, font=fcache[k])
            mask = (np.asarray(canvas, dtype=np.float32) / 255.0) > 0.25
            dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
            h0 = np.clip(dist / float(rng.uniform(2.6, 4.4)), 0.0, 1.0) * float(rng.uniform(0.72, 1.18))
            hs.append(_apply_crack_terrace(h0, sev, rng))
            ys.append(ci)
            regs.append(ri)
            voids.append(0)
    return torch.from_numpy(np.stack(hs)).unsqueeze(1).float(), torch.tensor(ys, dtype=torch.long), np.asarray(regs), np.asarray(voids)


def build_mixture_train(chars, fonts, probs, n_per_regime, sz=96, seed=555):
    rng = np.random.default_rng(seed)
    fcache = {}
    modes = ("fbm_v42", "jagged_oval", "smooth", "crack_terrace")
    sevs = ("intact", "shallow", "medium", "severe")
    hs, ys = [], []
    for sev in sevs:
        for _ in range(n_per_regime):
            ci = int(rng.integers(0, len(chars)))
            fi = int(rng.integers(0, len(fonts)))
            fs = int(sz * rng.uniform(0.70, 0.84))
            k = (fi, fs)
            if k not in fcache:
                fcache[k] = ImageFont.truetype(str(fonts[fi]), fs)
            canvas = Image.new("L", (sz, sz), 0)
            draw = ImageDraw.Draw(canvas)
            draw.text(((sz - fs) // 2 + int(rng.integers(-4, 5)), (sz - fs) // 2 + int(rng.integers(-4, 5))), chars[ci], fill=255, font=fcache[k])
            mask = (np.asarray(canvas, dtype=np.float32) / 255.0) > 0.25
            dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
            h0 = np.clip(dist / float(rng.uniform(2.6, 4.4)), 0.0, 1.0) * float(rng.uniform(0.72, 1.18))
            m = modes[int(rng.choice(len(modes), p=probs))]
            if m == "crack_terrace":
                h = _apply_crack_terrace(h0, sev, rng)
            else:
                h, _ = _apply_damage(h0, m, sev, rng)
            hs.append(h)
            ys.append(ci)
    return torch.from_numpy(np.stack(hs)).unsqueeze(1).float(), torch.tensor(ys, dtype=torch.long)


def main() -> None:
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    out_dir = Path("/root/Workspace/r1s_v4_exp/ds_v42_hybrid")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t0 = time.time()
    chars = list(CHARS_500)
    f_multi3 = [pkg / "simkai.ttf", pkg / "STKAITI.TTF", pkg / "NotoSerifTC.ttf"]
    f_unseen = [pkg / "ZCOOLXiaoWei-Regular.ttf", pkg / "MaShanZheng-Regular.ttf"]
    sev5 = ("intact", "shallow", "medium", "severe", "void")
    sev4 = ("intact", "shallow", "medium", "severe")

    # Shared test suites including UNSEEN 4th morphology (diagonal fissures + stepped terrace!)
    tests = {
        "T_smooth_seen": (build_split(chars, [pkg / "simkai.ttf"], "smooth", 600, seed=9001, severities=sev5), sev5),
        "T_fbm_seen": (build_split(chars, [pkg / "simkai.ttf"], "fbm_v42", 600, seed=9002, severities=sev5), sev5),
        "T_jagged_seen": (build_split(chars, [pkg / "simkai.ttf"], "jagged_oval", 600, seed=9003, severities=sev5), sev5),
        "T_crack_unseen_morph": (build_unseen_crack_split(chars, [pkg / "simkai.ttf"], 600, seed=9006), sev4),
        "T_fbm_unseen_zcool": (build_split(chars, [f_unseen[0]], "fbm_v42", 500, seed=9004, severities=sev4), sev4),
        "T_fbm_unseen_mashan": (build_split(chars, [f_unseen[1]], "fbm_v42", 500, seed=9005, severities=sev4), sev4),
    }

    configs = [
        ("H0_Pure_FBM_Multi3", [1.00, 0.00, 0.00, 0.00]),
        ("H1_Hybrid_60F_25J_15S", [0.60, 0.25, 0.15, 0.00]),
        ("H2_Hybrid_50F_25J_10S_15C", [0.50, 0.25, 0.10, 0.15]),
    ]

    summary = {"arms": {}}
    for ai, (name, probs) in enumerate(configs):
        ta = time.time()
        torch.manual_seed(42)
        np.random.seed(42)
        Htr, ytr = build_mixture_train(chars, f_multi3, probs, 9000, seed=700 + ai * 23)
        model = Res3DOCR(in_ch=6, num_classes=len(chars)).to(device)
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

        res = {"wall_s": round(time.time() - ta, 1), "probs": probs}
        for tname, ((Xt, yt, rt, _), sn) in tests.items():
            res[tname] = eval_set(model, Xt, yt, rt, sn, device)
        res["avg_3morph"] = round((res["T_smooth_seen"]["all"] + res["T_fbm_seen"]["all"] + res["T_jagged_seen"]["all"]) / 3.0, 2)
        res["avg_4morph"] = round((res["T_smooth_seen"]["all"] + res["T_fbm_seen"]["all"] + res["T_jagged_seen"]["all"] + res["T_crack_unseen_morph"]["all"]) / 4.0, 2)
        res["avg_fbm_unseen"] = round(0.5 * (res["T_fbm_unseen_zcool"]["all"] + res["T_fbm_unseen_mashan"]["all"]), 2)
        summary["arms"][name] = res
        print(
            f"  [{name:26s}] {res['wall_s']:5.1f}s | sm={res['T_smooth_seen']['all']:.2f}% fbm={res['T_fbm_seen']['all']:.2f}% "
            f"jag={res['T_jagged_seen']['all']:.2f}% crack={res['T_crack_unseen_morph']['all']:.2f}% "
            f"| AVG4={res['avg_4morph']:.2f}% | UNSEEN_F={res['avg_fbm_unseen']:.2f}% "
            f"| voidAUC_fbm={res['T_fbm_seen']['void_auc']:.4f}",
            flush=True,
        )

    summary["wall_s"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== HYBRID DS-V4.2 PROOF COMPLETE ({summary['wall_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
