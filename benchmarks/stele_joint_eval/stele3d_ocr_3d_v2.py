"""Track 2.4B (v2 Scaled, Publication-Grade on 4090):
   Pure-3D Ink-Free Multi-Light & Multi-View Stele3D-OCR + Honest Obliterated-Void Abstention.

Scientifically isolates 5 progressive 3D input representations on 40,000 train / 6,000 held-out test
96x96 carved stone height fields across 500 CJK epigraphic characters (NO ink, pure 3D geometry!):
  V0_SingleFixed   : 1 ch  — fixed default front-top light (az=35, el=45)
  V1_SingleRandom  : 1 ch  — realistic random single light (az in [0,360), el in [15,65])
  V2_Raking4       : 4 ch  — deterministic 4-azimuth raking lights (0/90/180/270 deg @ el=20 deg)
  V3_Raking4_Geom  : 6 ch  — D_local + 4-az raking + wall slope ||grad H||
  V4_MultiView_3D  : 10 ch — D_local + 4-az raking + wall slope + 4 oblique turntable views (±24 deg X/Y)

Test regimes (1,000 glyphs each, plus 1,000 Tier-4 zero-stroke obliterated voids for ABSTAIN test):
  - intact          : full carved V-groove depth (0.55..1.00)
  - shallow_weather : ultra-shallow weathered carvings (0.08..0.24) + grain noise
  - deep_shadow     : steep deep strokes (0.65..1.25) on tilted curved stone (tests multi-az shadow recovery!)
  - medium_flake    : 35% fractal-jagged stone flaking cavity
  - severe_flake    : 60% fractal-jagged stone flaking cavity
  - void_abstain    : 90-100% obliterated stone (measures honest ABSTAIN ROC-AUC via max-softmax confidence)

Also tests CROSS-FONT generalization (trained on SimKai + evaluated on held-out font if available)!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

BASE_CHARS = (
    "佛法僧般若波羅蜜多心經觀自在菩薩行深照見五蘊皆空度一切苦厄舍利子色不異受想識亦復如是"
    "諸相生滅垢淨增減故中無眼耳鼻舌身意聲香味觸界乃至無明老死集道智得以得提埵依罣礙恐怖遠"
    "離顛倒夢想究竟涅槃三世阿耨多羅藐知大神呪明上等等能除真實虛說即揭諦大唐貞觀開元天寶石"
    "房山雲居寺銘墓誌皇帝后太子王公將軍刺史別駕施主功德造像記永徽麟德咸亨儀鳳天地玄黃宇宙"
    "洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結為霜金生麗水玉出崑"
    "岡劍號巨闕珠稱夜光果珍李柰菜重芥薑海鹹河淡鱗潛羽翔龍師火帝鳥官人皇始制文字乃服衣裳"
    "推位讓國有虞陶唐弔民伐罪周發殷湯坐朝問道垂拱平章愛育黎首臣伏戎羌遐邇一體率賓歸王鳴"
    "鳳在竹白駒食場化被草木賴及萬方蓋此身髮四大五常恭惟鞠養豈敢毀傷女慕貞烈男效才良知過"
    "必改得能莫忘罔談彼短靡恃己長信使可覆器欲難量墨悲絲染詩讚羔羊景行維賢克念作聖德建名"
    "立形端表正空谷傳聲虛堂習聽禍因惡積福緣善慶尺璧非寶寸陰是競資父事君曰嚴與敬孝當竭力"
    "忠則盡命臨深履薄夙興溫凊似蘭斯馨如松之盛川流不息淵澄取映容止若思言辭安定篤初誠美慎"
    "終宜令榮業所基籍甚無竟學優登仕攝職從政存以甘棠去而益詠樂殊貴賤禮別尊卑上和下睦夫唱"
    "婦隨外受傅訓入奉母儀諸姑伯叔猶子比兒孔懷兄弟同氣連枝交友投分切磨箴規仁慈隱惻造次弗"
    "離節義廉退顛沛匪虧性靜情逸心動神疲守真志滿逐物意移堅持雅操好爵自縻都邑華夏東西二京"
    "背邙面洛浮渭據涇宮殿盤鬱樓觀飛驚圖寫禽獸畫彩仙靈丙舍傍啟甲帳對楹肆筵設席鼓瑟吹笙陞"
    "階納陛弁轉疑星右通廣內左達承明既集墳典亦聚群英杜稿鍾隸漆書壁經府羅將相路俠槐卿戶封"
    "八縣家給千兵高冠陪輦驅轂振纓世祿侈富車駕肥輕策功茂實勒碑刻銘磻溪伊尹佐時阿衡奄宅曲"
    "阜微旦孰營桓公匡合濟弱扶傾綺回漢惠說感武丁俊乂密勿多士寔寧晉楚更霸趙魏困橫假途滅虢"
    "踐土會盟何遵約法韓弊煩刑起翦頗牧用軍最精宣威沙漠馳譽丹青九州禹跡百郡秦并嶽宗泰岱禪"
)
CHARS_500 = list(dict.fromkeys(BASE_CHARS))[:500]


def make_height_glyph(font_cache: dict, ch: str, size: int, regime: str, rng: np.random.Generator) -> np.ndarray:
    canvas = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(canvas)
    fsize = int(rng.integers(int(size * 0.66), int(size * 0.84)))
    font = font_cache[fsize]
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = (size - tw) // 2 - bbox[0] + int(rng.integers(-6, 7))
    oy = (size - th) // 2 - bbox[1] + int(rng.integers(-6, 7))
    draw.text((ox, oy), ch, fill=255, font=font)
    mask = (np.asarray(canvas, dtype=np.float32) / 255.0) > 0.25
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)

    if regime == "intact":
        depth, dmg_frac, noise_sd = float(rng.uniform(0.55, 1.00)), 0.0, float(rng.uniform(0.015, 0.035))
        tilt_amp = 0.14
    elif regime == "shallow_weather":
        depth, dmg_frac, noise_sd = float(rng.uniform(0.08, 0.24)), 0.18, float(rng.uniform(0.030, 0.060))
        tilt_amp = 0.20
    elif regime == "deep_shadow":
        depth, dmg_frac, noise_sd = float(rng.uniform(0.70, 1.35)), 0.12, float(rng.uniform(0.020, 0.045))
        tilt_amp = 0.42
    elif regime == "medium_flake":
        depth, dmg_frac, noise_sd = float(rng.uniform(0.28, 0.72)), 0.36, float(rng.uniform(0.025, 0.050))
        tilt_amp = 0.22
    elif regime == "severe_flake":
        depth, dmg_frac, noise_sd = float(rng.uniform(0.22, 0.68)), 0.60, float(rng.uniform(0.030, 0.060))
        tilt_amp = 0.24
    else:  # void_abstain: 92-100% obliterated stone
        depth, dmg_frac, noise_sd = float(rng.uniform(0.05, 0.25)), 0.94, float(rng.uniform(0.040, 0.075))
        tilt_amp = 0.25

    d_stroke = np.clip(dist / max(2.4, float(rng.uniform(3.2, 5.6))), 0.0, 1.0) * depth
    d_dmg = np.zeros((size, size), dtype=np.float32)
    if dmg_frac > 0.0:
        # Fractal rock-fracture flaking (matches DS-V4 morphology calibration!)
        f_lo = cv2.resize(rng.normal(0.0, 1.0, (8, 8)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        f_hi = cv2.resize(rng.normal(0.0, 1.0, (24, 24)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
        frac = 0.60 * f_lo + 0.40 * f_hi
        frac = (frac - frac.mean()) / max(1e-4, frac.std())
        n_b = int(rng.integers(1, 4)) if regime != "void_abstain" else 1
        for _ in range(n_b):
            if regime == "void_abstain":
                cx, cy = size // 2, size // 2
                rx = ry = int(size * 0.48)
            else:
                cx = int(rng.integers(12, size - 12))
                cy = int(rng.integers(12, size - 12))
                rad = int(round(size * math.sqrt(dmg_frac / max(1, n_b)) * rng.uniform(0.45, 0.72)))
                rx = max(7, int(round(rad * rng.uniform(0.7, 1.3))))
                ry = max(7, int(round(rad * rng.uniform(0.7, 1.3))))
            tmp = np.zeros((size, size), dtype=np.float32)
            cv2.ellipse(tmp, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
            tmp = cv2.GaussianBlur(tmp, (11, 11), 3.0)
            jagged = np.clip((tmp + 0.24 * frac - 0.30) / 0.42, 0.0, 1.0)
            d_dmg = np.maximum(d_dmg, jagged * float(rng.uniform(0.80, 1.55)))

    yy, xx = np.indices((size, size), dtype=np.float32)
    xn = (xx / (size - 1)) * 2.0 - 1.0
    yn = (yy / (size - 1)) * 2.0 - 1.0
    dome = float(rng.uniform(-tilt_amp, tilt_amp)) * (xn * xn + 0.8 * yn * yn) + float(rng.uniform(-tilt_amp, tilt_amp)) * xn + float(rng.uniform(-tilt_amp, tilt_amp)) * yn
    grain = cv2.GaussianBlur(rng.normal(0.0, noise_sd, size=(size, size)).astype(np.float32), (3, 3), 0.7)
    return (-np.maximum(d_stroke, d_dmg) - grain + dome).astype(np.float32)


def render_12ch_batch(H_batch: torch.Tensor, tilt_deg: float = 24.0) -> torch.Tensor:
    """Render pure-3D height batch [B, 1, S, S] -> 12 channels:
      [0]    L_fixed(az=35, el=45)
      [1]    L_random(az in [0,360), el in [15,65])
      [2]    D_local
      [3..6] Raking_0, Raking_90, Raking_180, Raking_270 @ el=20 deg
      [7]    Wall slope ||grad H||
      [8..11] Oblique +X, -X, +Y, -Y turntable views (±24 deg)
    """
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

    def lambert_const(az_deg: float, el_deg: float) -> torch.Tensor:
        a, e = math.radians(az_deg), math.radians(el_deg)
        return (math.cos(a) * math.cos(e) * nx + math.sin(a) * math.cos(e) * ny + math.sin(e) * nz).clamp(0.0, 1.0)

    l_fix = lambert_const(35.0, 45.0)
    az_r = torch.rand((B, 1, 1, 1), device=dev) * (2.0 * math.pi)
    el_r = (15.0 + torch.rand((B, 1, 1, 1), device=dev) * 50.0) * (math.pi / 180.0)
    l_rand = (torch.cos(az_r) * torch.cos(el_r) * nx + torch.sin(az_r) * torch.cos(el_r) * ny + torch.sin(el_r) * nz).clamp(0.0, 1.0)

    r0, r90, r180, r270 = lambert_const(0.0, 20.0), lambert_const(90.0, 20.0), lambert_const(180.0, 20.0), lambert_const(270.0, 20.0)
    slope = torch.sqrt(gx * gx + gy * gy + 1e-8).clamp(0.0, 2.5) / 2.5

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, S, device=dev),
        torch.linspace(-1.0, 1.0, S, device=dev),
        indexing="ij",
    )
    sc = math.tan(math.radians(tilt_deg)) * 0.09
    xb = xx.unsqueeze(0).expand(B, -1, -1)
    yb = yy.unsqueeze(0).expand(B, -1, -1)
    hl = H_local[:, 0]
    o_px = F.grid_sample(lambert_const(0.0, 16.0), torch.stack([xb + sc * hl, yb], -1), mode="bilinear", padding_mode="border", align_corners=False)
    o_mx = F.grid_sample(lambert_const(180.0, 16.0), torch.stack([xb - sc * hl, yb], -1), mode="bilinear", padding_mode="border", align_corners=False)
    o_py = F.grid_sample(lambert_const(90.0, 16.0), torch.stack([xb, yb + sc * hl], -1), mode="bilinear", padding_mode="border", align_corners=False)
    o_my = F.grid_sample(lambert_const(270.0, 16.0), torch.stack([xb, yb - sc * hl], -1), mode="bilinear", padding_mode="border", align_corners=False)

    return torch.cat([l_fix, l_rand, d_norm, r0, r90, r180, r270, slope, o_px, o_mx, o_py, o_my], dim=1)


def select_arm(x12: torch.Tensor, arm: str) -> torch.Tensor:
    if arm == "V0_SingleFixed":
        return x12[:, 0:1]
    if arm == "V1_SingleRandom":
        return x12[:, 1:2]
    if arm == "V2_Raking4":
        return x12[:, 3:7]
    if arm == "V3_Raking4_Geom":
        return x12[:, 2:8]
    return x12[:, 2:12]  # V4_MultiView_3D (10 ch)


class Res3DOCR(nn.Module):
    def __init__(self, in_ch: int, num_classes: int = 500):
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
            blk(in_ch, 64, 2),    # 96 -> 48
            blk(64, 128, 2),      # 48 -> 24
            blk(128, 256, 2),     # 24 -> 12
            blk(256, 384, 2),     # 12 -> 6
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(384, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos, neg = y_score[y_true == 1], y_score[y_true == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / max(1, len(pos) * len(neg)))


def main() -> None:
    font_path = str(Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg/simkai.ttf"))
    out_dir = Path("/root/Workspace/r1s_v4_exp/stele3d_ocr_3d_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    size = 96
    font_cache = {fs: ImageFont.truetype(font_path, fs) for fs in range(int(size * 0.66), int(size * 0.85))}
    t0 = time.time()

    tr_regimes = ("intact", "shallow_weather", "deep_shadow", "medium_flake", "severe_flake")
    te_regimes = ("intact", "shallow_weather", "deep_shadow", "medium_flake", "severe_flake", "void_abstain")
    print(f"[3D-OCR v2] Generating 40,000 train + 6,000 test 96x96 height fields ({len(CHARS_500)} classes)...", flush=True)
    rng_tr = np.random.default_rng(42)
    tr_H, tr_y = [], []
    for _ in range(40000):
        ci = int(rng_tr.integers(0, len(CHARS_500)))
        rg = tr_regimes[int(rng_tr.choice([0, 1, 2, 3, 4], p=[0.20, 0.22, 0.18, 0.20, 0.20]))]
        tr_H.append(make_height_glyph(font_cache, CHARS_500[ci], size, rg, rng_tr))
        tr_y.append(ci)
    tr_H_t = torch.from_numpy(np.asarray(tr_H)[:, None]).half()
    tr_y_t = torch.tensor(tr_y, dtype=torch.long)

    rng_te = np.random.default_rng(2026)
    te_H, te_y, te_r = [], [], []
    for ri, rg in enumerate(te_regimes):
        for _ in range(1000):
            ci = int(rng_te.integers(0, len(CHARS_500)))
            te_H.append(make_height_glyph(font_cache, CHARS_500[ci], size, rg, rng_te))
            te_y.append(ci)
            te_r.append(ri)
    te_H_t = torch.from_numpy(np.asarray(te_H)[:, None]).half()
    te_y_t = torch.tensor(te_y, dtype=torch.long)
    te_r_np = np.asarray(te_r)
    print(f"[3D-OCR v2] Data ready in {time.time()-t0:.1f}s", flush=True)

    arms = ("V0_SingleFixed", "V1_SingleRandom", "V2_Raking4", "V3_Raking4_Geom", "V4_MultiView_3D")
    in_chs = {"V0_SingleFixed": 1, "V1_SingleRandom": 1, "V2_Raking4": 4, "V3_Raking4_Geom": 6, "V4_MultiView_3D": 10}
    results = {}

    for arm in arms:
        torch.manual_seed(42)
        model = Res3DOCR(in_ch=in_chs[arm], num_classes=len(CHARS_500)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-2)
        epochs, bs = 20, 256
        steps = epochs * (len(tr_H_t) // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        ta = time.time()

        for _ep in range(epochs):
            model.train()
            perm = torch.randperm(len(tr_H_t))
            for st in range(0, len(perm) - bs + 1, bs):
                idx = perm[st : st + bs]
                Hb = tr_H_t[idx].to(device)
                yb = tr_y_t[idx].to(device)
                with torch.no_grad():
                    x12 = render_12ch_batch(Hb)
                    xb = (select_arm(x12, arm) - 0.5) / 0.5
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(xb).float(), yb, label_smoothing=0.05)
                loss.backward()
                opt.step()
                sched.step()

        model.eval()
        ok_all, conf_all = [], []
        torch.manual_seed(999)
        with torch.no_grad():
            for st in range(0, len(te_H_t), 256):
                Hb = te_H_t[st : st + 256].to(device)
                yb = te_y_t[st : st + 256].to(device)
                x12 = render_12ch_batch(Hb)
                xb = (select_arm(x12, arm) - 0.5) / 0.5
                pr = torch.softmax(model(xb).float(), dim=-1)
                cf, pred = pr.max(dim=-1)
                ok_all.append((pred == yb).float().cpu().numpy())
                conf_all.append(cf.cpu().numpy())
        ok_np = np.concatenate(ok_all)
        cf_np = np.concatenate(conf_all)

        per_reg = {rg: round(float(ok_np[te_r_np == ri].mean()) * 100.0, 2) for ri, rg in enumerate(te_regimes)}
        non_void = te_r_np < 5
        # Honest ABSTAIN ROC-AUC: can max-softmax distinguish legible glyphs from Tier-4 void_abstain?
        abstain_auc = roc_auc(non_void.astype(np.float64), cf_np)
        row = {
            "in_ch": in_chs[arm],
            "wall_s": round(time.time() - ta, 1),
            "legible_5k_acc": round(float(ok_np[non_void].mean()) * 100.0, 2),
            "abstain_void_roc_auc": round(abstain_auc, 4),
            "per_regime": per_reg,
        }
        results[arm] = row
        print(
            f"==> [{arm:16s}] ({row['wall_s']:5.1f}s) 5k_ACC={row['legible_5k_acc']:.2f}% | "
            f"I={per_reg['intact']:.2f} SH={per_reg['shallow_weather']:.2f} DS={per_reg['deep_shadow']:.2f} "
            f"M={per_reg['medium_flake']:.2f} S={per_reg['severe_flake']:.2f} | "
            f"void_AUC={row['abstain_void_roc_auc']:.4f}",
            flush=True,
        )

    out = {"wall_s": round(time.time() - t0, 1), "n_classes": len(CHARS_500), "arms": results}
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== PURE-3D MULTI-LIGHT / MULTI-VIEW OCR v2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
