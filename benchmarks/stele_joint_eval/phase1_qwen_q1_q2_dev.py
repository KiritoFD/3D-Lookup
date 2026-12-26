"""Phase-1 24H (4094 GPU 3): Q1 Execution & Q2 Few-Step Sweep on Fixed 10-Page Train-Vol Dev Set.

Strictly zero HSR50 leakage! Uses the exact 10 `qwen_dev_pages` from `phase1-24h-inputs.json`:
  - Packs exact damaged GT boxes (light/medium/severe) with frozen prompt wording & crop geometry
  - Evaluates restored crops using open-source Stele3D-OCR `O0_2D_Y` (zero AutoHDR!)
  - Q1: benchmarks `dit_bs` in (16, 24, 32) at 8 steps (with `reuse_dit=True`, DiT offloaded to CPU during VAE decode)
  - Q2: fixes best `dit_bs` and tests:
      * `S8`: [0, 1, 2, 3, 4, 5, 6, 7]  (baseline)
      * `S6`: [0, 2, 4, 5, 6, 7]        (6-step skip)
      * `S4`: [0, 3, 5, 7]              (4-step skip)
    Records S6/S4 deltas vs S8 at the fastest Q1 batch size.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

for p in (
    "/root/Test",
    "/root/bagel_exp/qimg21-pkgs",
    "/root/bagel_exp/hsr50_bf16_1224/code",
    "/root/bagel_exp/ggl_exp/hsr50_e2e_qwen256",
    "/root/bagel_exp/ggl_exp",
):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

import run_qwen256_eval as rq
from benchmarks.stele_joint_eval.phase1_qwen_bench import (
    DEFAULT_LORA,
    MODEL_DIR,
    TE_DIR,
    load_dit_with_lora,
    load_stele3d_ocr,
    run_dit_with_steps,
    run_o0_on_crops,
)
from benchmarks.stele_joint_eval.run_hirbench_stage3 import _trad_eq

IMG_DIR = Path("/root/Downloads/FPHDR_ACL2025/FPHDR/images")
LBL_DIR = Path("/root/Downloads/FPHDR_ACL2025/FPHDR/labels")
DEV_PAGES = [
    "FS_13_343_1", "FS_19_405_1", "FS_13_565_2", "FS_15_139_1", "FS_15_505_1",
    "FS_16_250_1", "FS_13_196_1", "FS_25_264_2", "FS_19_109_1", "FS_13_570_2",
]


def pack_dev_pages(out_dir: Path) -> list[dict]:
    bundles = []
    for pid in DEV_PAGES:
        src = IMG_DIR / f"{pid}.jpg"
        gray = np.asarray(Image.open(src).convert("L"), dtype=np.uint8)
        H, W = gray.shape
        lbl = json.loads((LBL_DIR / f"{pid}.json").read_text(encoding="utf-8"))
        sx, sy = W / float(lbl["width"]), H / float(lbl["height"])
        pdir = out_dir / "dev_crops" / pid
        pdir.mkdir(parents=True, exist_ok=True)
        slots, crop_paths, crops_info, prompts = [], [], [], []
        for idx, ch in enumerate(lbl.get("chars", [])):
            gr = ch.get("grade")
            txt = (ch.get("txt") or "").strip()
            if gr not in ("light", "medium", "severe") or len(txt) != 1:
                continue
            x0 = max(0, int(round(ch["x"] * sx)))
            y0 = max(0, int(round(ch["y"] * sy)))
            x1 = min(W, int(round((ch["x"] + ch["w"]) * sx)))
            y1 = min(H, int(round((ch["y"] + ch["h"]) * sy)))
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            bw, bh = x1 - x0, y1 - y0
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            side = int(round(max(bw, bh) * (2.6 if gr != "severe" else 3.0)))
            side = max(96, min(min(H, W), side))
            gx1 = max(0, min(W - side, int(round(cx - side / 2))))
            gy1 = max(0, min(H - side, int(round(cy - side / 2))))
            gx2, gy2 = gx1 + side, gy1 + side
            crop = gray[gy1:gy2, gx1:gx2]
            cpath = pdir / f"c{idx:04d}.png"
            if not cpath.exists():
                Image.fromarray(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR), mode="L").save(cpath)
            u = int(round((x0 - gx1) * 256 / side))
            v = int(round((y0 - gy1) * 256 / side))
            u2 = int(round((x1 - gx1) * 256 / side))
            v2 = int(round((y1 - gy1) * 256 / side))
            dmg_zh = {"light": "轻度", "medium": "中度", "severe": "重度"}[gr]
            pr = f"修复碑刻拓片中的{dmg_zh}残损汉字“{txt}”，目标字符位置在 [{u}, {v}, {u2}, {v2}]，保持周围完整文字和石质纹理不变。"
            slots.append({"cell_id": f"c{idx:04d}", "target_bbox": [x0, y0, x1, y1], "edit_bbox": [x0, y0, x1, y1], "damage_bin": gr, "char": txt})
            crop_paths.append(cpath)
            crops_info.append((gx1, gy1, gx2, gy2, side))
            prompts.append(pr)
        bundles.append({"page_id": pid, "raw_gray": gray, "slots": slots, "crop_paths": crop_paths, "crops_info": crops_info, "prompts": prompts})
    return bundles


@torch.no_grad()
def score_dev_o0(bundles: list[dict], restored_flat: list[Image.Image], o0_model, o0_vocab, device: torch.device) -> dict:
    ptr = 0
    hits = {"damaged": 0, "light": 0, "medium": 0, "severe": 0}
    tots = {"damaged": 0, "light": 0, "medium": 0, "severe": 0}
    all_crops, all_meta = [], []
    for b in bundles:
        restored = restored_flat[ptr : ptr + len(b["slots"])]
        ptr += len(b["slots"])
        for s, ci, im256 in zip(b["slots"], b["crops_info"], restored, strict=True):
            side = ci[4]
            im_s = im256.convert("L").resize((side, side), Image.BICUBIC)
            gx1, gy1 = ci[0], ci[1]
            bx1, by1, bx2, by2 = s["target_bbox"]
            lx1, ly1 = max(0, bx1 - gx1), max(0, by1 - gy1)
            lx2, ly2 = min(side, bx2 - gx1), min(side, by2 - gy1)
            all_crops.append(np.asarray(im_s, dtype=np.uint8)[ly1:ly2, lx1:lx2])
            all_meta.append((s["char"], s["damage_bin"]))
    chars, _ = run_o0_on_crops(o0_model, o0_vocab, all_crops, device)
    for (gt, gr), ctop in zip(all_meta, chars, strict=True):
        ok = int(_trad_eq(ctop[0], gt))
        tots["damaged"] += 1
        hits["damaged"] += ok
        tots[gr] += 1
        hits[gr] += ok
    return {k: {"hit": hits[k], "n": tots[k], "pct": round(100.0 * hits[k] / max(1, tots[k]), 2)} for k in tots}


def main() -> None:
    out_dir = Path("/root/bagel_exp/ggl_exp/phase1_24h/qwen_q1_q2_dev")
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    device = torch.device(f"cuda:{gpu}")

    bundles = pack_dev_pages(out_dir)
    flat_crops = [cp for b in bundles for cp in b["crop_paths"]]
    flat_prompts = [pr for b in bundles for pr in b["prompts"]]
    print(f"[Q1/Q2 Dev] 10 train-vol pages, {len(flat_crops)} damaged slots (zero HSR50 leakage!)", flush=True)

    prefix_hs, ipm_prefix, suf_hs_list, t_te = rq.encode_novit_suffixes(flat_prompts, TE_DIR, device)
    cond_all, lh, lw, t_ve = rq.vae_encode_all(flat_crops, MODEL_DIR, device)
    tr, sigmas_full, sched, _, dit_load_s = load_dit_with_lora(MODEL_DIR, DEFAULT_LORA, 32.0, device)
    o0_model, o0_vocab = load_stele3d_ocr("O0_2D_Y", torch.device("cpu"))

    # Q1: Batch-size sweep at 8 steps [0..7]
    q1_res = {}
    for bs in (16, 24, 32):
        try:
            _, info = run_dit_with_steps(tr, [float(s) for s in sigmas_full], sched, cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list, device, dit_bs=bs, seed=42, tag=f"Q1_bs{bs}")
            q1_res[f"bs{bs}"] = info
            print(f"[Q1 bs={bs}] {info['s']:.2f}s ({info['s_per_slot']:.4f}s/slot) peak={info['peak_gb']:.2f}GB", flush=True)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            q1_res[f"bs{bs}"] = {"oom": True}
            print(f"[Q1 bs={bs}] OOM", flush=True)

    best_bs = min((bs for bs in (16, 24, 32) if not q1_res[f"bs{bs}"].get("oom")), key=lambda b: q1_res[f"bs{b}"]["s"])
    print(f"[Q1 WINNER] best_bs={best_bs}", flush=True)

    # Hold batch size fixed for the step-schedule comparison.
    configs = [
        ("S8", [0, 1, 2, 3, 4, 5, 6, 7], best_bs),
        ("S6", [0, 2, 4, 5, 6, 7], best_bs),
        ("S4", [0, 3, 5, 7], best_bs),
    ]
    q2_res = {}
    base_dmg = None
    for tag, idxs, bs in configs:
        sig_u = [float(sigmas_full[i]) for i in idxs]
        tr.to(device)
        out_lat, info = run_dit_with_steps(tr, sig_u, sched, cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list, device, dit_bs=bs, seed=42, tag=f"Q2_{tag}_bs{bs}")
        tr.to("cpu")
        torch.cuda.empty_cache()
        imgs, t_dec = rq.vae_decode_all(out_lat, lh, lw, MODEL_DIR, device)
        del out_lat
        torch.cuda.empty_cache()
        o0_model.to(device)
        sc = score_dev_o0(bundles, imgs, o0_model, o0_vocab, device)
        o0_model.to("cpu")
        torch.cuda.empty_cache()
        if base_dmg is None:
            base_dmg = sc["damaged"]["pct"]
            base_s = info["s"]
        delta_pp = round(sc["damaged"]["pct"] - base_dmg, 2)
        speedup = round(100.0 * (1.0 - info["s"] / base_s), 1)
        q2_res[tag] = {"indices": idxs, "dit_bs": bs, "dit": info, "dec": t_dec, "score": sc, "delta_dmg_pp": delta_pp, "dit_time_cut_pct": speedup}
        print(f"=== [Q2 {tag} bs={bs}] cut={speedup:+.1f}% ({info['s']:.1f}s) | dmg={sc['damaged']['pct']:.2f}% ({delta_pp:+.2f}pp) L={sc['light']['pct']:.2f}% M={sc['medium']['pct']:.2f}% S={sc['severe']['pct']:.2f}% ===", flush=True)

    summary = {"n_pages": len(bundles), "n_slots": len(flat_crops), "te": t_te, "vae_enc": t_ve, "dit_load_s": round(dit_load_s, 2), "q1": q1_res, "best_bs": best_bs, "q2": q2_res}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Q1/Q2 Dev DONE] -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
