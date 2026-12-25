"""Track 2.4B Part 2: Testing the Parallax-Misalignment Hypothesis (Early Concat vs Late Multi-View Fusion)
   + 4-az vs 8-az vs Multi-Elevation Raking Lights (3-seed mean ± std on 4090).

Hypothesis from Stele3D-OCR v2:
  Direct early-channel concat of oblique ±24° views (`V4_Early`) HURT accuracy (-1.86 pp vs V3_Raking4_Geom)
  because projective parallax misaligns pixel locations inside a shared 2D Conv stem.
  -> Prediction: Fusing the EXACT same oblique views via a **separate Siamese Late-Fusion branch** (`V4_Late`)
     should eliminate the misalignment penalty AND preserve the superior Tier-4 void_abstain AUC (0.994)!
  -> Also compares `Raking4 (0/90/180/270 @ 20°)` vs `Raking8 (every 45°)` vs `MultiElev (el=12°/28°)`!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import ImageFont

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stele3d_ocr_3d_v2 import CHARS_500, Res3DOCR, make_height_glyph, roc_auc


def render_rich_batch(H_batch: torch.Tensor, tilt_deg: float = 24.0) -> dict[str, torch.Tensor]:
    H = H_batch.float()
    B, _, S, _ = H.shape
    dev = H.device
    H_local = H - F.avg_pool2d(F.pad(H, (20, 20, 20, 20), mode="reflect"), 41, stride=1)
    d_norm = (-H_local).clamp(0.0, 1.5) / 1.5

    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2).contiguous()
    Hp = F.pad(H, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(Hp, kx) * 8.0
    gy = F.conv2d(Hp, ky) * 8.0
    nx, ny, nz = -gx, -gy, torch.ones_like(gx)
    inv = torch.rsqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx, ny, nz = nx * inv, ny * inv, nz * inv

    def lambert(az_deg: float, el_deg: float) -> torch.Tensor:
        a, e = math.radians(az_deg), math.radians(el_deg)
        return (math.cos(a) * math.cos(e) * nx + math.sin(a) * math.cos(e) * ny + math.sin(e) * nz).clamp(0.0, 1.0)

    r4_20 = torch.cat([lambert(a, 20.0) for a in (0, 90, 180, 270)], dim=1)
    r4_diag = torch.cat([lambert(a, 20.0) for a in (45, 135, 225, 315)], dim=1)
    r4_12 = torch.cat([lambert(a, 12.0) for a in (0, 90, 180, 270)], dim=1)
    r4_32 = torch.cat([lambert(a, 32.0) for a in (0, 90, 180, 270)], dim=1)
    slope = torch.sqrt(gx * gx + gy * gy + 1e-8).clamp(0.0, 2.5) / 2.5

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, S, device=dev),
        torch.linspace(-1.0, 1.0, S, device=dev),
        indexing="ij",
    )
    sc = math.tan(math.radians(tilt_deg)) * 0.09
    xb, yb, hl = xx.unsqueeze(0).expand(B, -1, -1), yy.unsqueeze(0).expand(B, -1, -1), H_local[:, 0]
    obl = torch.cat([
        F.grid_sample(lambert(0.0, 16.0), torch.stack([xb + sc * hl, yb], -1), mode="bilinear", padding_mode="border", align_corners=False),
        F.grid_sample(lambert(180.0, 16.0), torch.stack([xb - sc * hl, yb], -1), mode="bilinear", padding_mode="border", align_corners=False),
        F.grid_sample(lambert(90.0, 16.0), torch.stack([xb, yb + sc * hl], -1), mode="bilinear", padding_mode="border", align_corners=False),
        F.grid_sample(lambert(270.0, 16.0), torch.stack([xb, yb - sc * hl], -1), mode="bilinear", padding_mode="border", align_corners=False),
    ], dim=1)
    return {
        "ortho_6": torch.cat([d_norm, r4_20, slope], dim=1),
        "r8_10": torch.cat([d_norm, r4_20, r4_diag, slope], dim=1),
        "multiel_10": torch.cat([d_norm, r4_12, r4_32, slope], dim=1),
        "early_10": torch.cat([d_norm, r4_20, slope, obl], dim=1),
        "obl_4": obl,
    }


class LateFusionMultiView3DOCR(nn.Module):
    """Ortho geometry branch (6 ch) + Late-fused Oblique Multi-View branch (4 views, shared 1-ch encoder!)."""

    def __init__(self, num_classes: int = 500):
        super().__init__()
        def make_enc(ci):
            def blk(a, b, s=1):
                return nn.Sequential(
                    nn.Conv2d(a, b, 3, stride=s, padding=1, bias=False),
                    nn.GroupNorm(8, b),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(b, b, 3, stride=1, padding=1, bias=False),
                    nn.GroupNorm(8, b),
                    nn.SiLU(inplace=True),
                )
            return nn.Sequential(blk(ci, 64, 2), blk(64, 128, 2), blk(128, 256, 2), blk(256, 384, 2), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())

        self.ortho_enc = make_enc(6)
        self.obl_enc = make_enc(1)  # Shared Siamese encoder across 4 oblique views!
        self.gate = nn.Sequential(nn.Linear(384 * 2, 128), nn.SiLU(inplace=True), nn.Linear(128, 384), nn.Sigmoid())
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(384, num_classes))

    def forward(self, ortho6: torch.Tensor, obl4: torch.Tensor) -> torch.Tensor:
        fo = self.ortho_enc(ortho6)  # [B, 384]
        B, V, H, W = obl4.shape
        fv_all = self.obl_enc(obl4.view(B * V, 1, H, W)).view(B, V, -1)
        fv = fv_all.mean(dim=1)  # Permutation-invariant pooled oblique view embedding
        g = self.gate(torch.cat([fo, fv], dim=-1))
        return self.head(fo + g * fv)


def main() -> None:
    font_path = str(Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg/simkai.ttf"))
    out_dir = Path("/root/Workspace/r1s_v4_exp/stele3d_ocr_3d_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    size = 96
    font_cache = {fs: ImageFont.truetype(font_path, fs) for fs in range(int(size * 0.66), int(size * 0.85))}
    t0 = time.time()

    tr_regimes = ("intact", "shallow_weather", "deep_shadow", "medium_flake", "severe_flake")
    te_regimes = ("intact", "shallow_weather", "deep_shadow", "medium_flake", "severe_flake", "void_abstain")
    rng_tr = np.random.default_rng(42)
    tr_Hl, tr_yl = [], []
    for _ in range(40000):
        ci = int(rng_tr.integers(0, len(CHARS_500)))
        rg = tr_regimes[int(rng_tr.choice([0, 1, 2, 3, 4], p=[0.20, 0.22, 0.18, 0.20, 0.20]))]
        tr_Hl.append(make_height_glyph(font_cache, CHARS_500[ci], size, rg, rng_tr))
        tr_yl.append(ci)
    tr_H_t = torch.from_numpy(np.asarray(tr_Hl)[:, None]).half()
    tr_y_t = torch.tensor(tr_yl, dtype=torch.long)
    del tr_Hl, tr_yl

    rng_te = np.random.default_rng(2026)
    te_Hl, te_yl, te_rl = [], [], []
    for ri, rg in enumerate(te_regimes):
        for _ in range(1000):
            ci = int(rng_te.integers(0, len(CHARS_500)))
            te_Hl.append(make_height_glyph(font_cache, CHARS_500[ci], size, rg, rng_te))
            te_yl.append(ci)
            te_rl.append(ri)
    te_H_t = torch.from_numpy(np.asarray(te_Hl)[:, None]).half()
    te_y_t = torch.tensor(te_yl, dtype=torch.long)
    te_r_np = np.asarray(te_rl)
    print(f"[3D-OCR v3] Data ready in {time.time()-t0:.1f}s", flush=True)

    arms = ("A0_Ortho6_R4_20", "A1_Ortho10_R8_20", "A2_Ortho10_MultiEl", "A3_Early_Oblique10", "A4_Late_Oblique_Siamese")
    seeds = (42, 101)
    summary = {}

    for arm in arms:
        seed_rows = []
        for sd in seeds:
            torch.manual_seed(sd)
            if arm == "A4_Late_Oblique_Siamese":
                model = LateFusionMultiView3DOCR(num_classes=len(CHARS_500)).to(device)
            else:
                in_c = 6 if arm == "A0_Ortho6_R4_20" else 10
                model = Res3DOCR(in_ch=in_c, num_classes=len(CHARS_500)).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-2)
            epochs, bs = 20, 256
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (len(tr_H_t) // bs), eta_min=1e-4)

            for _ep in range(epochs):
                model.train()
                perm = torch.randperm(len(tr_H_t))
                for st in range(0, len(perm) - bs + 1, bs):
                    idx = perm[st : st + bs]
                    Hb, yb = tr_H_t[idx].to(device), tr_y_t[idx].to(device)
                    with torch.no_grad():
                        d = render_rich_batch(Hb)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if arm == "A4_Late_Oblique_Siamese":
                            logits = model((d["ortho_6"] - 0.5) / 0.5, (d["obl_4"] - 0.5) / 0.5)
                        elif arm == "A0_Ortho6_R4_20":
                            logits = model((d["ortho_6"] - 0.5) / 0.5)
                        elif arm == "A1_Ortho10_R8_20":
                            logits = model((d["r8_10"] - 0.5) / 0.5)
                        elif arm == "A2_Ortho10_MultiEl":
                            logits = model((d["multiel_10"] - 0.5) / 0.5)
                        else:
                            logits = model((d["early_10"] - 0.5) / 0.5)
                        loss = F.cross_entropy(logits.float(), yb, label_smoothing=0.05)
                    loss.backward()
                    opt.step()
                    sched.step()

            model.eval()
            ok_all, cf_all = [], []
            with torch.no_grad():
                for st in range(0, len(te_H_t), 256):
                    Hb, yb = te_H_t[st : st + 256].to(device), te_y_t[st : st + 256].to(device)
                    d = render_rich_batch(Hb)
                    if arm == "A4_Late_Oblique_Siamese":
                        logits = model((d["ortho_6"] - 0.5) / 0.5, (d["obl_4"] - 0.5) / 0.5)
                    elif arm == "A0_Ortho6_R4_20":
                        logits = model((d["ortho_6"] - 0.5) / 0.5)
                    elif arm == "A1_Ortho10_R8_20":
                        logits = model((d["r8_10"] - 0.5) / 0.5)
                    elif arm == "A2_Ortho10_MultiEl":
                        logits = model((d["multiel_10"] - 0.5) / 0.5)
                    else:
                        logits = model((d["early_10"] - 0.5) / 0.5)
                    pr = torch.softmax(logits.float(), dim=-1)
                    cf, pred = pr.max(dim=-1)
                    ok_all.append((pred == yb).float().cpu().numpy())
                    cf_all.append(cf.cpu().numpy())
            ok_np, cf_np = np.concatenate(ok_all), np.concatenate(cf_all)
            nv = te_r_np < 5
            seed_rows.append({
                "seed": sd,
                "acc_5k": float(ok_np[nv].mean()) * 100.0,
                "shallow": float(ok_np[te_r_np == 1].mean()) * 100.0,
                "medium": float(ok_np[te_r_np == 3].mean()) * 100.0,
                "severe": float(ok_np[te_r_np == 4].mean()) * 100.0,
                "void_auc": roc_auc(nv.astype(np.float64), cf_np),
            })

        def ms(k):
            v = [r[k] for r in seed_rows]
            return round(float(np.mean(v)), 3), round(float(np.std(v)), 3)

        summary[arm] = {
            "acc_5k_mean_std": list(ms("acc_5k")),
            "shallow_mean_std": list(ms("shallow")),
            "medium_mean_std": list(ms("medium")),
            "severe_mean_std": list(ms("severe")),
            "void_auc_mean_std": list(ms("void_auc")),
            "runs": seed_rows,
        }
        print(
            f"==> [{arm:24s}] 5k={ms('acc_5k')[0]:.2f}±{ms('acc_5k')[1]:.2f}% | "
            f"SH={ms('shallow')[0]:.2f}% M={ms('medium')[0]:.2f}% S={ms('severe')[0]:.2f}% | "
            f"void_AUC={ms('void_auc')[0]:.4f}",
            flush=True,
        )

    out = {"wall_s": round(time.time() - t0, 1), "summary": summary}
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== 3D-OCR v3 FUSION & MULTI-LIGHT COMPLETE ({out['wall_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
