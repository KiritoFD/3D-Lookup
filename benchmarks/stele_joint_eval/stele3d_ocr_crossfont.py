"""Track 2.4B Part 3: Multi-Font Cross-Font Generalization for Pure-3D Stele3D-OCR (Informing DS V4!).

Controlled 2x2 Factorial Experiment on 4090 (96x96, 500 CJK chars, pure 3D ink-free!):
  Factor 1 (Input Representation): SingleFixed (1 ch) vs Raking4_Geom (6 ch: D + R0/90/180/270 + Slope)
  Factor 2 (Training Fonts)      : SimKai-only vs Multi-Font [SimKai + STKAITI + NotoSerifTC]

Blind Zero-Shot Evaluation on TWO UNSEEN calligraphy stele fonts:
  - Seen font   : SimKai (in-domain sanity check)
  - Unseen font1: ZCOOLXiaoWei-Regular (refined epigraphic Kai/Song hybrid)
  - Unseen font2: MaShanZheng-Regular  (bold calligraphic brush/stele strokes)
across 5 regimes (intact, shallow_weather, deep_shadow, medium_flake, severe_flake).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stele3d_ocr_3d_v2 import CHARS_500, Res3DOCR, make_height_glyph, render_12ch_batch, select_arm


def make_font_cache(path: Path, size: int = 96) -> dict:
    return {fs: ImageFont.truetype(str(path), fs) for fs in range(int(size * 0.66), int(size * 0.85))}


def gen_split(font_caches: list[dict], n: int, size: int, regimes: tuple[str, ...], probs: list[float] | None, seed: int):
    rng = np.random.default_rng(seed)
    Hl, yl, rl = [], [], []
    for _ in range(n):
        ci = int(rng.integers(0, len(CHARS_500)))
        ri = int(rng.choice(len(regimes), p=probs))
        fc = font_caches[int(rng.integers(0, len(font_caches)))]
        Hl.append(make_height_glyph(fc, CHARS_500[ci], size, regimes[ri], rng))
        yl.append(ci)
        rl.append(ri)
    return (
        torch.from_numpy(np.asarray(Hl)[:, None]).half(),
        torch.tensor(yl, dtype=torch.long),
        np.asarray(rl, dtype=np.int64),
    )


def eval_on_font(model, arm_mode: str, te_H, te_y, te_r, regimes, device) -> dict:
    model.eval()
    ok_all = []
    with torch.no_grad():
        for st in range(0, len(te_H), 256):
            Hb, yb = te_H[st : st + 256].to(device), te_y[st : st + 256].to(device)
            x12 = render_12ch_batch(Hb)
            xb = (select_arm(x12, arm_mode) - 0.5) / 0.5
            pred = model(xb).argmax(dim=-1)
            ok_all.append((pred == yb).float().cpu().numpy())
    ok_np = np.concatenate(ok_all)
    return {
        "all": round(float(ok_np.mean()) * 100.0, 2),
        "by_regime": {rg: round(float(ok_np[te_r == ri].mean()) * 100.0, 2) for ri, rg in enumerate(regimes)},
    }


def main() -> None:
    pkg = Path("/root/Workspace/r1s_v4_exp/r1s_v4_pkg")
    out_dir = Path("/root/Workspace/r1s_v4_exp/stele3d_ocr_crossfont")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    size = 96
    t0 = time.time()

    regimes = ("intact", "shallow_weather", "deep_shadow", "medium_flake", "severe_flake")
    probs = [0.20, 0.22, 0.18, 0.20, 0.20]

    fc_simkai = make_font_cache(pkg / "simkai.ttf", size)
    fc_stkaiti = make_font_cache(pkg / "STKAITI.TTF", size)
    fc_noto = make_font_cache(pkg / "NotoSerifTC.ttf", size)
    fc_zcool = make_font_cache(pkg / "ZCOOLXiaoWei-Regular.ttf", size)
    fc_mashan = make_font_cache(pkg / "MaShanZheng-Regular.ttf", size)

    print("[CrossFont] Building 36k train (single vs multi-font) + 3 x 2.5k blind test sets...", flush=True)
    tr_single = gen_split([fc_simkai], 36000, size, regimes, probs, seed=42)
    tr_multi = gen_split([fc_simkai, fc_stkaiti, fc_noto], 36000, size, regimes, probs, seed=42)
    te_simkai = gen_split([fc_simkai], 2500, size, regimes, None, seed=2026)
    te_zcool = gen_split([fc_zcool], 2500, size, regimes, None, seed=2027)
    te_mashan = gen_split([fc_mashan], 2500, size, regimes, None, seed=2028)
    print(f"[CrossFont] Ready in {time.time()-t0:.1f}s", flush=True)

    configs = [
        ("CF0_SingleFont_SingleLight", tr_single, "V0_SingleFixed", 1),
        ("CF1_SingleFont_Raking4Geom", tr_single, "V3_Raking4_Geom", 6),
        ("CF2_MultiFont_SingleLight", tr_multi, "V0_SingleFixed", 1),
        ("CF3_MultiFont_Raking4Geom", tr_multi, "V3_Raking4_Geom", 6),
    ]
    results = {}
    for name, (tr_H, tr_y, _), arm_mode, in_ch in configs:
        torch.manual_seed(42)
        model = Res3DOCR(in_ch=in_ch, num_classes=len(CHARS_500)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-2)
        epochs, bs = 20, 256
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (len(tr_H) // bs), eta_min=1e-4)
        ta = time.time()
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(len(tr_H))
            for st in range(0, len(perm) - bs + 1, bs):
                idx = perm[st : st + bs]
                Hb, yb = tr_H[idx].to(device), tr_y[idx].to(device)
                with torch.no_grad():
                    x12 = render_12ch_batch(Hb)
                    xb = (select_arm(x12, arm_mode) - 0.5) / 0.5
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(xb).float(), yb, label_smoothing=0.05)
                loss.backward()
                opt.step()
                sched.step()

        r_sim = eval_on_font(model, arm_mode, *te_simkai, regimes, device)
        r_zco = eval_on_font(model, arm_mode, *te_zcool, regimes, device)
        r_mas = eval_on_font(model, arm_mode, *te_mashan, regimes, device)
        avg_unseen = round(0.5 * (r_zco["all"] + r_mas["all"]), 2)
        results[name] = {
            "wall_s": round(time.time() - ta, 1),
            "seen_simkai": r_sim,
            "unseen_zcool": r_zco,
            "unseen_mashan": r_mas,
            "avg_unseen": avg_unseen,
        }
        print(
            f"==> [{name:27s}] ({results[name]['wall_s']:.1f}s) | "
            f"SimKai(seen)={r_sim['all']:.2f}% | ZCOOL(unseen)={r_zco['all']:.2f}% | "
            f"MaShan(unseen)={r_mas['all']:.2f}% | AVG_UNSEEN={avg_unseen:.2f}%",
            flush=True,
        )

    out = {"wall_s": round(time.time() - t0, 1), "arms": results}
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== CROSS-FONT STELE3D-OCR COMPLETE ({out['wall_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
