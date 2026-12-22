"""Diagnostic evaluation for SteleCondUNet:
  1) Counterfactual condition control grid on synthetic val samples:
     same damaged image under (light/0.10/D0), (medium/0.30/D2), (severe/0.60/D3), (zero/uncond),
     plus (no content_prior) vs (with content_prior) and (with mask) vs (empty mask).
  2) Per-tier & per-scenario quantitative breakdown on full val subset (n=96).
  3) Real stele rubbing (FS159 & FS138) zero-shot inference on real damaged character crops!
     (Shows whether synthetic->real domain gap is a DATA issue or a NETWORK issue!)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import huggingface_hub
if not hasattr(huggingface_hub, "cached_download"):
    huggingface_hub.cached_download = huggingface_hub.hf_hub_download
sys.path.insert(0, "/root/bagel_exp/AutoHDR")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
from PIL import Image, ImageDraw
from src.diffusers import DDIMScheduler

from benchmarks.stele_joint_eval.degradation_sim.train_cond_unet import (
    COND_DIM,
    SteleCondUNet,
    SteleDataset,
    _psnr,
    _render_generic_char,
    ddim_sample,
    encode_condition,
)


def to_rub(t: torch.Tensor) -> np.ndarray:
    return (1.0 - ((t.float().cpu().numpy() * 0.5 + 0.5).clip(0, 1))).mean(axis=1)


@torch.no_grad()
def main():
    ckpt_path = Path(sys.argv[1])
    data_root = Path(sys.argv[2])
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sz = int(ck["args"].get("image_size", 128))
    model = SteleCondUNet(ck["args"]["pretrained_unet"], cond_dim=ck["cond_dim"]).to(device)
    model.load_state_dict(ck["ema_state"], strict=True)
    model.eval()
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear",
                          beta_start=0.0001, beta_end=0.02, prediction_type="sample",
                          clip_sample=True)

    # ------------------------------------------------------------------
    # 1) Counterfactual condition control grid on 6 diverse val samples
    # ------------------------------------------------------------------
    val_ds = SteleDataset(data_root, "val", image_size=sz, limit=400, seed=42)
    picked = []
    seen_bins = set()
    for i in range(len(val_ds)):
        r = val_ds.rows[i]
        b = r["damage_bin"]
        if b in ("light", "medium", "severe") and (b not in seen_bins or len(picked) < 6):
            picked.append(i)
            seen_bins.add(b)
        if len(picked) >= 6:
            break

    cf_specs = [
        ("true_cond", None),
        ("light_D0", {"damage_bin": "light", "ratio": 0.10, "depth_level": "D0", "residual_depth": 1.0, "appearance_types": ["block"], "physical_damage_types": ["rubbing_artifact"]}),
        ("med_D2", {"damage_bin": "medium", "ratio": 0.30, "depth_level": "D2", "residual_depth": 0.45, "appearance_types": ["faded"], "physical_damage_types": ["erosion"]}),
        ("sev_D3", {"damage_bin": "severe", "ratio": 0.60, "depth_level": "D3", "residual_depth": 0.10, "appearance_types": ["block"], "physical_damage_types": ["spalling"]}),
        ("zero_cond", "ZERO"),
        ("no_prior", "NO_PRIOR"),
    ]
    cols = ["damaged", "content", "mask"] + [c[0] for c in cf_specs] + ["clean_gt"]
    sheet = Image.new("RGB", (len(cols) * sz, len(picked) * (sz + 18) + 18), (16, 16, 16))
    dr = ImageDraw.Draw(sheet)
    for ci, name in enumerate(cols):
        dr.text((ci * sz + 2, 2), name, fill=(255, 230, 120))
    cf_stats = []
    for ri, idx in enumerate(picked):
        it = val_ds[idx]
        meta = val_ds.rows[idx]
        dam = it["damaged"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        cnt = it["content"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        msk = it["mask_cond"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        gt = to_rub(it["clean"].unsqueeze(0))[0]
        dam_np = to_rub(dam)[0]
        cnt_np = 1.0 - (it["content"][0].numpy() * 0.5 + 0.5)
        msk_np = it["mask_cond"][0].numpy() * 0.5 + 0.5

        preds = {}
        for name, spec in cf_specs:
            if spec is None:
                c = torch.from_numpy(encode_condition(meta)).unsqueeze(0).to(device, dtype=torch.bfloat16)
                p = ddim_sample(model, sched, dam, cnt, msk, c, steps=25, seed=7)
            elif spec == "ZERO":
                c = torch.zeros((1, COND_DIM), device=device, dtype=torch.bfloat16)
                p = ddim_sample(model, sched, dam, cnt, msk, c, steps=25, seed=7)
            elif spec == "NO_PRIOR":
                c = torch.from_numpy(encode_condition(meta)).unsqueeze(0).to(device, dtype=torch.bfloat16)
                p = ddim_sample(model, sched, dam, torch.ones_like(cnt), msk, c, steps=25, seed=7)
            else:
                c = torch.from_numpy(encode_condition(meta, override=spec)).unsqueeze(0).to(device, dtype=torch.bfloat16)
                p = ddim_sample(model, sched, dam, cnt, msk, c, steps=25, seed=7)
            preds[name] = to_rub(p)[0]

        y = 18 + ri * (sz + 18)
        row_arrs = [dam_np, cnt_np, msk_np] + [preds[n] for n, _ in cf_specs] + [gt]
        for ci, arr in enumerate(row_arrs):
            sheet.paste(Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode="L").convert("RGB"), (ci * sz, y))
        l1_ls = float(np.mean(np.abs(preds["light_D0"] - preds["sev_D3"])))
        l1_np = float(np.mean(np.abs(preds["true_cond"] - preds["no_prior"])))
        cf_stats.append({"id": meta["sample_id"], "bin": meta["damage_bin"], "depth": meta["geometry"]["depth_level"],
                         "psnr_true": round(_psnr(preds["true_cond"], gt), 2),
                         "psnr_no_prior": round(_psnr(preds["no_prior"], gt), 2),
                         "l1_light_vs_sev": round(l1_ls, 4), "l1_prior_effect": round(l1_np, 4)})
        dr.text((2, y + sz + 2), f"{meta['sample_id']} bin={meta['damage_bin']} l1(L/S)={l1_ls:.3f} l1(prior)={l1_np:.3f}", fill=(255, 255, 255))
    sheet.save(out_dir / "counterfactual_grid.jpg", quality=92)

    # ------------------------------------------------------------------
    # 2) Stratified val breakdown (n=96 across bins & scenarios)
    # ------------------------------------------------------------------
    val_idxs = list(range(0, len(val_ds), max(1, len(val_ds) // 96)))[:96]
    by_bin, by_scen = {}, {}
    for start in range(0, len(val_idxs), 16):
        b_idxs = val_idxs[start:start + 16]
        items = [val_ds[i] for i in b_idxs]
        dam = torch.stack([it["damaged"] for it in items]).to(device, dtype=torch.bfloat16)
        cnt = torch.stack([it["content"] for it in items]).to(device, dtype=torch.bfloat16)
        msk = torch.stack([it["mask_cond"] for it in items]).to(device, dtype=torch.bfloat16)
        cnd = torch.stack([it["cond"] for it in items]).to(device, dtype=torch.bfloat16)
        pred = to_rub(ddim_sample(model, sched, dam, cnt, msk, cnd, steps=20, seed=42))
        gt = to_rub(torch.stack([it["clean"] for it in items]))
        dam_np = to_rub(dam)
        for j, idx in enumerate(b_idxs):
            r = val_ds.rows[idx]
            mg = items[j]["mask_gt"].numpy()[0]
            p_all = _psnr(pred[j], gt[j])
            p_in = _psnr(dam_np[j], gt[j])
            p_dmg = _psnr(pred[j], gt[j], mg)
            rec = {"psnr": p_all, "gain": p_all - p_in, "psnr_dmg": p_dmg}
            by_bin.setdefault(r["damage_bin"], []).append(rec)
            by_scen.setdefault(r.get("condition_scenario", "?"), []).append(rec)

    def agg(d):
        out = {}
        for k, vals in sorted(d.items()):
            pd = [v["psnr_dmg"] for v in vals if not math.isnan(v["psnr_dmg"])]
            out[k] = {"n": len(vals), "psnr": round(float(np.mean([v["psnr"] for v in vals])), 2),
                      "gain_over_input": round(float(np.mean([v["gain"] for v in vals])), 2),
                      "psnr_dmg": round(float(np.mean(pd)), 2) if pd else None}
        return out

    # ------------------------------------------------------------------
    # 3) Real stele rubbing zero-shot inference (FS159 & FS138 crops!)
    # ------------------------------------------------------------------
    real_cases = [
        # (page_path, cx, cy, half_size, char_hint, label)
        ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", 320, 620, 64, "師", "FS159_dmg_shi"),
        ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", 420, 520, 64, "坐", "FS159_dmg_zuo"),
        ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", 240, 700, 64, "法", "FS159_heavy_fa"),
        ("/root/Test/UniHIR/examples/FS_12_159_2.jpg", 620, 600, 64, "佛", "FS159_clean_fo"),
        ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", 220, 560, 64, "如", "FS138_dmg_ru"),
        ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", 380, 460, 64, "心", "FS138_dmg_xin"),
        ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", 200, 380, 64, "觀", "FS138_heavy_guan"),
        ("/root/Test/UniHIR/examples/FS_12_138_2.jpg", 1250, 400, 64, "生", "FS138_clean_sheng"),
    ]
    r_cols = ["real_crop", "auto_mask", "pred_no_prior_2D", "pred_sev_no_prior", "pred_with_hint", "diff_x4"]
    r_sheet = Image.new("RGB", (len(r_cols) * sz, len(real_cases) * (sz + 18) + 18), (16, 16, 16))
    rdr = ImageDraw.Draw(r_sheet)
    for ci, name in enumerate(r_cols):
        rdr.text((ci * sz + 2, 2), name, fill=(255, 230, 120))

    real_stats = []
    for ri, (pp, cx, cy, hs, ch, lbl) in enumerate(real_cases):
        arr = np.asarray(Image.open(pp).convert("L"), dtype=np.uint8)
        H, W = arr.shape
        x0, y0 = max(0, cx - hs), max(0, cy - hs)
        crop = arr[y0:y0 + 2 * hs, x0:x0 + 2 * hs]
        crop = np.asarray(Image.fromarray(crop, mode="L").resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        # crude white-blotch mask estimate (simulates an imperfect real segmentation mask!)
        import cv2
        wb = (crop > 0.56).astype(np.uint8)
        # keep larger bright blotches (exclude thin white strokes via opening!)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        blotch = cv2.morphologyEx(wb, cv2.MORPH_OPEN, k_open)
        blotch = cv2.dilate(blotch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        msk_np = blotch.astype(np.float32)
        dam_inv = 1.0 - crop
        dam_t = torch.from_numpy(dam_inv * 2.0 - 1.0).unsqueeze(0).repeat(3, 1, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)
        msk_t = torch.from_numpy(msk_np * 2.0 - 1.0).unsqueeze(0).unsqueeze(0).to(device, dtype=torch.bfloat16)
        cnt_empty = torch.ones((1, 1, sz, sz), device=device, dtype=torch.bfloat16)
        # centered generic glyph hint
        g = _render_generic_char(ch, int(sz * 0.52), int(sz * 0.52))
        c_canvas = np.full((sz, sz), 255, dtype=np.uint8)
        off = (sz - g.shape[0]) // 2
        c_canvas[off:off + g.shape[0], off:off + g.shape[1]] = g
        cnt_hint = torch.from_numpy((c_canvas.astype(np.float32) / 255.0) * 2.0 - 1.0).unsqueeze(0).unsqueeze(0).to(device, dtype=torch.bfloat16)

        base_meta = {"appearance_types": ["block"], "physical_damage_types": [], "damage_bin": "medium",
                     "severity": {"effective_stroke_loss_ratio": 0.30}, "geometry": {"depth_level": "unknown", "residual_depth_ratio": 0.0}}
        c_med = torch.from_numpy(encode_condition(base_meta)).unsqueeze(0).to(device, dtype=torch.bfloat16)
        c_sev = torch.from_numpy(encode_condition(base_meta, override={"damage_bin": "severe", "ratio": 0.60, "appearance_types": ["block", "faded"]})).unsqueeze(0).to(device, dtype=torch.bfloat16)

        p_nop = to_rub(ddim_sample(model, sched, dam_t, cnt_empty, msk_t, c_med, steps=25, seed=7))[0]
        p_sev = to_rub(ddim_sample(model, sched, dam_t, cnt_empty, msk_t, c_sev, steps=25, seed=7))[0]
        p_hnt = to_rub(ddim_sample(model, sched, dam_t, cnt_hint, msk_t, c_med, steps=25, seed=7))[0]
        diff = np.clip(np.abs(p_nop - crop) * 4.0, 0, 1)

        y = 18 + ri * (sz + 18)
        for ci, a in enumerate([crop, msk_np, p_nop, p_sev, p_hnt, diff]):
            r_sheet.paste(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), mode="L").convert("RGB"), (ci * sz, y))
        rdr.text((2, y + sz + 2), f"{lbl} mask={msk_np.mean():.2f} diff={np.abs(p_nop-crop).mean():.3f}", fill=(255, 255, 255))
        real_stats.append({"label": lbl, "mask_frac": round(float(msk_np.mean()), 3),
                           "l1_change_nop": round(float(np.abs(p_nop - crop).mean()), 4),
                           "l1_med_vs_sev": round(float(np.abs(p_nop - p_sev).mean()), 4),
                           "l1_hint_effect": round(float(np.abs(p_nop - p_hnt).mean()), 4)})
    r_sheet.save(out_dir / "real_stele_eval.jpg", quality=92)

    report = {
        "ckpt": str(ckpt_path),
        "val_by_bin": agg(by_bin),
        "val_by_scenario": agg(by_scen),
        "counterfactual": cf_stats,
        "real_stele": real_stats,
    }
    (out_dir / "diag_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
