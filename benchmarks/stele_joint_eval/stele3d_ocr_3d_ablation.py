"""Track 2.4B (Pure-3D Synthetic Physics Ablation on 4090):
   Single-Light vs 4-Azimuth Raking Light vs 4-Azimuth + Oblique Multi-View (±18 deg) for Ink-Free 3D-OCR!

Scientifically isolates the exact value of:
  1. Multi-azimuth raking lighting (0/90/180/270 deg @ 20 deg elevation) vs single default lighting,
  2. Multi-view oblique rendering (±18 deg yaw/pitch projective tilt on real 2.5D height field + wall occlusion),
  3. Depth + slope channel vs pure shaded intensity,
on 300 common epigraphic/Buddhist characters with shallow weathering, flaking cavities, and NO ink (pure 3D scan!).

Controlled 4-Arm Ablation (identical compact ResNet-18/ConvNeXt, BF16, 12 epochs, exact same held-out damaged 3D test glyphs):
  V0_SingleLight  : [L(az=35, el=45)]                                      (1 ch — single-photo baseline)
  V1_Raking4      : [L0, L90, L180, L270 @ el=20 deg]                      (4 ch — multi-azimuth raking light)
  V2_Raking4_Geom : [D_norm, L0, L90, L180, L270, Slope]                   (6 ch — multi-light + geometry)
  V3_MultiView_3D : [D_norm, L0, L90, L180, L270, Slope, Oblique+X, -X]    (8 ch — multi-light + oblique views)
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# 200 distinct high-frequency Buddhist/epigraphic Chinese characters
CHARS_200 = list(
    "佛法僧般若波羅蜜多心經觀自在菩薩行深照見五蘊皆空度一切苦厄舍利子色不異受想識亦復如是"
    "諸相生滅垢淨增減故中無眼耳鼻舌身意聲香味觸界乃至無明老死集道智得以得提埵依罣礙恐怖遠"
    "離顛倒夢想究竟涅槃三世阿耨多羅藐知大神呪明上等等能除真實虛說即揭諦大唐貞觀開元天寶石"
    "房山雲居寺銘墓誌皇帝后太子王公將軍刺史別駕施主功德造像記永徽麟德咸亨儀鳳天地玄黃宇宙"
    "洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結為霜金生麗水玉出崑"
    "岡劍號巨闕珠稱夜光果珍李柰菜重芥薑海鹹河淡鱗潛羽翔龍師火帝鳥官人皇始制文字乃服衣裳"
)
CHARS_200 = list(dict.fromkeys(CHARS_200))[:200]


def make_3d_char_height(font_path: Path, ch: str, size: int, severity: str, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a realistic 2.5D stone-carved height field H (outward=0, carved groove=-depth)."""
    canvas = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(canvas)
    fsize = int(rng.integers(int(size * 0.68), int(size * 0.84)))
    font = ImageFont.truetype(str(font_path), fsize)
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = (size - tw) // 2 - bbox[0] + int(rng.integers(-5, 6))
    oy = (size - th) // 2 - bbox[1] + int(rng.integers(-5, 6))
    draw.text((ox, oy), ch, fill=255, font=font)
    mask = (np.asarray(canvas, dtype=np.float32) / 255.0) > 0.25

    # V-groove distance profile
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    # Shallow weathering shrinks groove depth dramatically!
    if severity == "intact":
        depth = float(rng.uniform(0.55, 1.00))
        dmg_frac = 0.0
        noise_sd = float(rng.uniform(0.015, 0.04))
    elif severity == "shallow_weather":
        depth = float(rng.uniform(0.10, 0.28))  # ultra-shallow 0.1-0.28 mm equivalent!
        dmg_frac = 0.15
        noise_sd = float(rng.uniform(0.025, 0.055))
    elif severity == "medium_flake":
        depth = float(rng.uniform(0.28, 0.70))
        dmg_frac = 0.35
        noise_sd = float(rng.uniform(0.025, 0.05))
    else:  # severe_flake
        depth = float(rng.uniform(0.22, 0.65))
        dmg_frac = 0.58
        noise_sd = float(rng.uniform(0.03, 0.06))

    d_stroke = np.clip(dist / max(2.2, float(rng.uniform(2.8, 4.8))), 0.0, 1.0) * depth

    # Add realistic subtractive stone flaking/spalling pits that swallow strokes!
    d_dmg = np.zeros((size, size), dtype=np.float32)
    if dmg_frac > 0.0:
        n_b = int(rng.integers(1, 4))
        for _ in range(n_b):
            cx = int(rng.integers(10, size - 10))
            cy = int(rng.integers(10, size - 10))
            rad = int(round(size * math.sqrt(dmg_frac / max(1, n_b)) * rng.uniform(0.45, 0.72)))
            rx = max(6, int(round(rad * rng.uniform(0.7, 1.3))))
            ry = max(6, int(round(rad * rng.uniform(0.7, 1.3))))
            tmp = np.zeros((size, size), dtype=np.float32)
            cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
            tmp = cv2.GaussianBlur(tmp, (9, 9), 2.5)
            d_dmg = np.maximum(d_dmg, tmp * float(rng.uniform(0.75, 1.45)))

    # Macroscopic curved stone dome + fine grain roughness
    yy, xx = np.indices((size, size), dtype=np.float32)
    xn = (xx / (size - 1)) * 2.0 - 1.0
    yn = (yy / (size - 1)) * 2.0 - 1.0
    dome = float(rng.uniform(-0.22, 0.22)) * (xn * xn + 0.8 * yn * yn) + float(rng.uniform(-0.12, 0.12)) * xn + float(rng.uniform(-0.12, 0.12)) * yn
    grain = cv2.GaussianBlur(rng.normal(0.0, noise_sd, size=(size, size)).astype(np.float32), (3, 3), 0.7)
    d = np.maximum(d_stroke, d_dmg) + grain
    # H = -D + macro dome (NO ink! Pure 3D geometry!)
    return (-d + dome).astype(np.float32)


def render_8ch_3d_batch(H_batch: torch.Tensor, tilt_deg: float = 20.0) -> torch.Tensor:
    """Render pure-3D height field H [B, 1, S, S] into 8 physical views/lights:
      [0] L_default(az=35, el=45)
      [1] D_norm (detrended local depth)
      [2..5] Raking_0, Raking_90, Raking_180, Raking_270 @ el=20 deg
      [6] Wall slope ||grad H||
      [7] Oblique +X shaded view (simulates +-20 deg turntable view parallax + grazing wall exposure)
      [8] Oblique -X shaded view
    Returns [B, 9, S, S].
    """
    H = H_batch.float()
    B, _, S, _ = H.shape
    # Fast local quadratic-like mean subtraction via large avg_pool so dome curvature doesn't blind lighting
    H_local = H - F.avg_pool2d(F.pad(H, (16, 16, 16, 16), mode="reflect"), 33, stride=1)
    d_norm = (-H_local).clamp(0.0, 1.5) / 1.5

    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=H.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2).contiguous()
    Hp = F.pad(H, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(Hp, kx) * 8.0
    gy = F.conv2d(Hp, ky) * 8.0
    nx, ny, nz = -gx, -gy, torch.ones_like(gx)
    inv = torch.rsqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx, ny, nz = nx * inv, ny * inv, nz * inv

    def lambert(az_deg: float, el_deg: float) -> torch.Tensor:
        a, e = math.radians(az_deg), math.radians(el_deg)
        lx, ly, lz = math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)
        return (lx * nx + ly * ny + lz * nz).clamp(0.0, 1.0)

    l_def = lambert(35.0, 45.0)
    r0 = lambert(0.0, 20.0)
    r90 = lambert(90.0, 20.0)
    r180 = lambert(180.0, 20.0)
    r270 = lambert(270.0, 20.0)
    slope = torch.sqrt(gx * gx + gy * gy + 1e-8).clamp(0.0, 2.5) / 2.5

    # Oblique +/-X height-parallax warp simulating 3D turntable camera tilt (exposes opposite groove walls!)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, S, device=H.device),
        torch.linspace(-1.0, 1.0, S, device=H.device),
        indexing="ij",
    )
    shift_scale = math.tan(math.radians(tilt_deg)) * 0.08
    grid_p = torch.stack([xx.unsqueeze(0) + shift_scale * H_local[:, 0], yy.unsqueeze(0).expand(B, -1, -1)], dim=-1)
    grid_m = torch.stack([xx.unsqueeze(0) - shift_scale * H_local[:, 0], yy.unsqueeze(0).expand(B, -1, -1)], dim=-1)
    obl_p = F.grid_sample(lambert(0.0, 16.0), grid_p, mode="bilinear", padding_mode="border", align_corners=False)
    obl_m = F.grid_sample(lambert(180.0, 16.0), grid_m, mode="bilinear", padding_mode="border", align_corners=False)

    return torch.cat([l_def, d_norm, r0, r90, r180, r270, slope, obl_p, obl_m], dim=1)


def slice_arm(x9: torch.Tensor, arm: str) -> torch.Tensor:
    if arm == "V0_SingleLight":
        return x9[:, 0:1]
    if arm == "V1_Raking4":
        return x9[:, 2:6]
    if arm == "V2_Raking4_Geom":
        return x9[:, 1:7]
    # V3_MultiView_3D: D_norm + R0/R90/R180/R270 + Slope + Oblique+X/-X (8 ch)
    return x9[:, 1:9]


class Small3DOCR(nn.Module):
    def __init__(self, in_ch: int, num_classes: int = 200):
        super().__init__()
        def blk(ci, co, s=1):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, stride=s, padding=1, bias=False),
                nn.GroupNorm(8, co),
                nn.SiLU(inplace=True),
                nn.Conv2d(co, co, 3, stride=1, padding=1, bias=False),
                nn.GroupNorm(8, co),
                nn.SiLU(inplace=True),
            )
        self.net = nn.Sequential(
            blk(in_ch, 48, 2),   # 64 -> 32
            blk(48, 96, 2),      # 32 -> 16
            blk(96, 192, 2),     # 16 -> 8
            blk(192, 256, 2),    # 8 -> 4
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    font_path = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg/simkai.ttf")
    out_dir = Path("/root/Workspace/r1s_v4_exp/stele3d_ocr_3d_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    size = 64
    t0 = time.time()

    # Pre-generate frozen train (16,000) & multi-severity test (4,000: 1k per severity) 3D height fields!
    print("[3D-OCR Ablation] Generating 20,000 pure-3D carved stone height fields...", flush=True)
    rng_tr = np.random.default_rng(42)
    sevs = ("intact", "shallow_weather", "medium_flake", "severe_flake")
    tr_H, tr_y = [], []
    for _ in range(16000):
        ci = int(rng_tr.integers(0, len(CHARS_200)))
        sv = sevs[int(rng_tr.choice([0, 1, 2, 3], p=[0.25, 0.30, 0.25, 0.20]))]
        tr_H.append(make_3d_char_height(font_path, CHARS_200[ci], size, sv, rng_tr))
        tr_y.append(ci)
    tr_H_t = torch.from_numpy(np.asarray(tr_H)[:, None]).half()
    tr_y_t = torch.tensor(tr_y, dtype=torch.long)

    rng_te = np.random.default_rng(2026)
    te_H, te_y, te_s = [], [], []
    for si, sv in enumerate(sevs):
        for _ in range(1000):
            ci = int(rng_te.integers(0, len(CHARS_200)))
            te_H.append(make_3d_char_height(font_path, CHARS_200[ci], size, sv, rng_te))
            te_y.append(ci)
            te_s.append(si)
    te_H_t = torch.from_numpy(np.asarray(te_H)[:, None]).half()
    te_y_t = torch.tensor(te_y, dtype=torch.long)
    te_s_np = np.asarray(te_s)
    print(f"[3D-OCR Ablation] Generated in {time.time()-t0:.1f}s", flush=True)

    arms = ("V0_SingleLight", "V1_Raking4", "V2_Raking4_Geom", "V3_MultiView_3D")
    results = {}
    for arm in arms:
        torch.manual_seed(42)
        in_ch = 1 if arm == "V0_SingleLight" else (4 if arm == "V1_Raking4" else (6 if arm == "V2_Raking4_Geom" else 8))
        model = Small3DOCR(in_ch=in_ch, num_classes=len(CHARS_200)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
        epochs, bs = 18, 256
        steps = epochs * (len(tr_H_t) // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        ta = time.time()

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(tr_H_t))
            for st in range(0, len(perm) - bs + 1, bs):
                idx = perm[st : st + bs]
                Hb = tr_H_t[idx].to(device)
                yb = tr_y_t[idx].to(device)
                with torch.no_grad():
                    x9 = render_8ch_3d_batch(Hb)
                    xb = (slice_arm(x9, arm) - 0.5) / 0.5
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(xb).float(), yb, label_smoothing=0.05)
                loss.backward()
                opt.step()
                sched.step()

        model.eval()
        ok_all = []
        with torch.no_grad():
            for st in range(0, len(te_H_t), 256):
                Hb = te_H_t[st : st + 256].to(device)
                yb = te_y_t[st : st + 256].to(device)
                x9 = render_8ch_3d_batch(Hb)
                xb = (slice_arm(x9, arm) - 0.5) / 0.5
                pred = model(xb).argmax(dim=-1)
                ok_all.append((pred == yb).float().cpu().numpy())
        ok_np = np.concatenate(ok_all)
        per_sev = {sv: round(float(ok_np[te_s_np == si].mean()) * 100.0, 2) for si, sv in enumerate(sevs)}
        row = {
            "in_ch": in_ch,
            "wall_s": round(time.time() - ta, 1),
            "all_acc": round(float(ok_np.mean()) * 100.0, 2),
            "per_severity": per_sev,
        }
        results[arm] = row
        print(
            f"==> [{arm:16s}] ({row['wall_s']}s) ALL={row['all_acc']:.2f}% | "
            f"intact={per_sev['intact']:.2f}% shallow={per_sev['shallow_weather']:.2f}% "
            f"med={per_sev['medium_flake']:.2f}% sev={per_sev['severe_flake']:.2f}%",
            flush=True,
        )

    out = {"wall_s": round(time.time() - t0, 1), "arms": results}
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== PURE-3D MULTI-LIGHT / MULTI-VIEW OCR ABLATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
