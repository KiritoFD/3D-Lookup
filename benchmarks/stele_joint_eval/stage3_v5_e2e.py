"""Stage3-v5 End-to-End Pipeline: 100% Open-Source, ZERO AutoHDR, ZERO UniHIR, ZERO VLM!

Components (every single runtime component is our own open-source model):
  1. Char Detection : CharDetYYD D0_Y_base (53.3 ms/p, ZERO AutoHDR det_model)
  2. Damage Scoring : C4_convnext_t_y_yd (4xTTA) + V2_D_full (w=0.10, YD-Net P5, ZERO DGL)
  3. Char OCR       : Stele3D-OCR O0_2D_Y (1ch) vs O1_3D_Raking4 (8ch 2D+3D) — ZERO AutoHDR reg_model!
  4. Lit Alignment  : Full Taisho T01-T32 Top-5 prob-weighted Banded SW + zero-leak vol_strict_ge2
  5. Restoration    : Qwen-Image 256^2 BF16 NoViT (exact-sig crop reuse from Stage3-v4a/v3a + fresh deltas)
  6. Closed-Loop G3 : 2-seed severe/high-dmg retry scored by open-source Stele3D-OCR O0_2D_Y (ZERO AutoHDR!)

NOTE (Honest Volume-Overlap Audit):
  HSR50 has 0 stem overlap with real_full_fphdr train, but shares volume prefixes (FS_12/13...).
  For strictly zero-volume-overlap OCR proof, always pair with test21 (FS_21) & val2 (FS_2) in
  docs/exp/stele3d-ocr-507k-results.md!
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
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
    "/root/bagel_exp/cbeta_taisho_full",
    "/root/bagel_exp/ggl_exp/char_fullres_exp",
    "/root/bagel_exp/ggl_exp/char_fullres_exp/v2",
    "/root/bagel_exp/ggl_exp/yd_plus_vlm_v3",
    "/root/bagel_exp/ggl_exp",
):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import composite_outputs
from benchmarks.stele_joint_eval.repair_boxes import apply_image_policy
from benchmarks.stele_joint_eval.run_hirbench_stage3 import (
    _trad_eq,
    fuse_det_and_dgl_boxes,
    write_qwen_inputs,
)
import build_and_bench_full_taisho as bt
import stele3d_ocr as s3o
import step2_top5_dp_and_yd_gap_recovery as s2
import train_char_dmg_fullres as cf
import train_char_dmg_v2 as cfv2

HSR_ROOT = Path("/root/bagel_exp/hsr50_bf16_1224")
HSR_IMG = HSR_ROOT / "image_inputs"
LABELS_DIR = Path("/root/Downloads/FPHDR_ACL2025/FPHDR/labels")
V3_DIR = Path("/root/bagel_exp/ggl_exp/yd_plus_vlm_v3")
V4_DIR = Path("/root/bagel_exp/ggl_exp/stage3_v4_full_d0_vol")
V2_HSR_PROBS = Path("/root/bagel_exp/ggl_exp/region_exp/hsr50_e2e/probs")
YD_NEW_DIR = V3_DIR / "yd_hsr50_p5_new"
OCR_DIR = Path("/root/bagel_exp/ggl_exp/stele3d_ocr_exp")
D0_PREDS = Path("/root/bagel_exp/ggl_exp/chardet_yyd_exp/D0_Y_base_hsr50_preds.json")
LORA_256 = Path("/root/bagel_exp/qwen21_compress/run_256_128k_bf16_r32/lora_epoch_04.safetensors")

W_V2D = 0.10
THR_DET = 0.505


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _pool_map(prob_map: np.ndarray, bbox, orig_hw: tuple[int, int]) -> tuple[float, float]:
    if prob_map.ndim == 3:
        prob_map = prob_map[0]
    H, W = orig_hw
    mh, mw = prob_map.shape
    x1 = max(0, min(mw - 1, int(round(bbox[0] * mw / W))))
    y1 = max(0, min(mh - 1, int(round(bbox[1] * mh / H))))
    x2 = max(x1 + 1, min(mw, int(round(bbox[2] * mw / W))))
    y2 = max(y1 + 1, min(mh, int(round(bbox[3] * mh / H))))
    sub = prob_map[y1:y2, x1:x2]
    return float(sub.mean()), float(sub.max())


def _crop_letterbox(arr: np.ndarray, size: int, pad_val: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((size, size) if arr.ndim == 2 else (size, size, arr.shape[2]), pad_val, dtype=np.uint8)
    if h >= w:
        nh, nw = size, max(1, int(round(w * size / float(h))))
    else:
        nw, nh = size, max(1, int(round(h * size / float(w))))
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    rs = cv2.resize(arr, (nw, nh), interpolation=interp)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    if arr.ndim == 2:
        out = np.full((size, size), pad_val, dtype=np.uint8)
        out[y0 : y0 + nh, x0 : x0 + nw] = rs
    else:
        out = np.full((size, size, arr.shape[2]), pad_val, dtype=np.uint8)
        out[y0 : y0 + nh, x0 : x0 + nw] = rs
    return out


def load_stele3d_ocr(arm: str, device: torch.device) -> tuple[torch.nn.Module, list[str]]:
    vocab = json.loads((OCR_DIR / "vocab.json").read_text(encoding="utf-8"))
    ck = torch.load(OCR_DIR / f"{arm}_best.pt", map_location="cpu", weights_only=False)
    in_ch = int(ck["in_ch"])
    model = s3o.Stele3DOCRNet(in_ch=in_ch, num_classes=len(vocab)).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, vocab


@torch.no_grad()
def run_stele3d_ocr_on_boxes(
    arm: str,
    model: torch.nn.Module,
    vocab: list[str],
    pages_gray: dict[str, np.ndarray],
    pages_yd3: dict[str, np.ndarray] | None,
    box_jobs: list[tuple[str, int, list[float]]],
    device: torch.device,
    bs: int = 256,
    img_size: int = 96,
) -> tuple[list[list[str]], list[list[float]], float]:
    """Exact training-faithful 6% pad + 96x96 letterbox inference on arbitrary boxes."""
    if not box_jobs:
        return [], [], 0.0
    t0 = time.perf_counter()
    tensors = []
    for pid, _ci, bb in box_jobs:
        gray = pages_gray[pid]
        H, W = gray.shape
        x0, y0, x1, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
        bw, bh = max(2.0, x1 - x0), max(2.0, y1 - y0)
        px, py = int(round(0.06 * bw)), int(round(0.06 * bh))
        ax0, ay0 = max(0, int(round(x0)) - px), max(0, int(round(y0)) - py)
        ax1, ay1 = min(W, max(ax0 + 2, int(round(x1)) + px)), min(H, max(ay0 + 2, int(round(y1)) + py))
        y_sq = _crop_letterbox(gray[ay0:ay1, ax0:ax1], img_size, pad_val=127)
        arr = np.zeros((4, img_size, img_size), dtype=np.float32)
        arr[0] = y_sq.astype(np.float32) / 255.0
        if arm != "O0_2D_Y":
            assert pages_yd3 is not None
            yd3 = pages_yd3[pid]
            h2, w2 = yd3.shape[:2]
            hx0 = max(0, min(w2 - 2, int(round(ax0 * w2 / float(W)))))
            hy0 = max(0, min(h2 - 2, int(round(ay0 * h2 / float(H)))))
            hx1 = max(hx0 + 1, min(w2, int(round(ax1 * w2 / float(W)))))
            hy1 = max(hy0 + 1, min(h2, int(round(ay1 * h2 / float(H)))))
            yd_sq = _crop_letterbox(yd3[hy0:hy1, hx0:hx1], img_size, pad_val=0)
            arr[1] = yd_sq[:, :, 0].astype(np.float32) / 255.0
            arr[2] = yd_sq[:, :, 1].astype(np.float32) / 255.0
            arr[3] = yd_sq[:, :, 2].astype(np.float32) / 255.0
        tensors.append(arr)

    chars_out, probs_out = [], []
    for i in range(0, len(tensors), bs):
        xb = torch.from_numpy(np.stack(tensors[i : i + bs], axis=0)).to(device, dtype=torch.float32)
        xin = s3o.build_ocr_input_gpu(xb, arm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _dmg = model(xin)
        pr = torch.softmax(logits.float(), dim=-1)
        vals, idxs = torch.topk(pr, k=10, dim=-1)
        for vv, ii in zip(vals.cpu().tolist(), idxs.cpu().tolist()):
            chars_out.append([vocab[j] for j in ii])
            probs_out.append(vv)
    return chars_out, probs_out, time.perf_counter() - t0


@torch.no_grad()
def run_o0_on_crops(
    model: torch.nn.Module,
    vocab: list[str],
    gray_crops: list[np.ndarray],
    device: torch.device,
    bs: int = 256,
    img_size: int = 96,
) -> tuple[list[list[str]], list[list[float]]]:
    """Run O0_2D_Y directly on restored 2D grayscale glyph crops (no YD needed, ZERO AutoHDR!)."""
    if not gray_crops:
        return [], []
    tensors = []
    for gc_im in gray_crops:
        if gc_im.ndim == 3:
            gc_im = cv2.cvtColor(gc_im, cv2.COLOR_RGB2GRAY)
        y_sq = _crop_letterbox(gc_im, img_size, pad_val=127)
        arr = np.zeros((4, img_size, img_size), dtype=np.float32)
        arr[0] = y_sq.astype(np.float32) / 255.0
        tensors.append(arr)
    chars_out, probs_out = [], []
    for i in range(0, len(tensors), bs):
        xb = torch.from_numpy(np.stack(tensors[i : i + bs], axis=0)).to(device, dtype=torch.float32)
        xin = s3o.build_ocr_input_gpu(xb, "O0_2D_Y")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _dmg = model(xin)
        pr = torch.softmax(logits.float(), dim=-1)
        vals, idxs = torch.topk(pr, k=10, dim=-1)
        for vv, ii in zip(vals.cpu().tolist(), idxs.cpu().tolist()):
            chars_out.append([vocab[j] for j in ii])
            probs_out.append(vv)
    return chars_out, probs_out


def build_variant_map(cell_lists: list[list[dict]], min_obs: int = 2, min_ratio: float = 0.70) -> dict[str, str]:
    obs: dict[str, Counter] = defaultdict(Counter)
    for cl in cell_lists:
        for c in cl:
            ct = c.get("taisho_char", "")
            t1 = c.get("top1", "")
            if len(ct) != 1 or len(t1) != 1:
                continue
            if c.get("p1", 0.0) >= 0.85 and c.get("p_fused", 1.0) < 0.30:
                obs[ct][t1] += 1
    vmap = {}
    for ct, cnt in obs.items():
        tot = sum(cnt.values())
        best_ch, best_n = cnt.most_common(1)[0]
        if best_ch != ct and best_n >= min_obs and (best_n / tot) >= min_ratio:
            vmap[ct] = best_ch
    return vmap


def eval_policies(
    pids: list[str],
    pages_hw: dict[str, tuple[int, int]],
    pages_cells: dict[str, list[dict]],
    doc_ids: dict[str, str],
    tag: str,
) -> tuple[dict, dict]:
    by_vol = defaultdict(list)
    for pid in pids:
        by_vol["_".join(pid.split("_")[:2])].append(pid)
    page_vmaps = {pid: build_variant_map([pages_cells[pid]]) for pid in pids}
    vol_vmaps = {vol: build_variant_map([pages_cells[p] for p in ps]) for vol, ps in by_vol.items()}

    policy_reports = {}
    packed_slots_by_policy = {}
    for pol_name in ("none", "page_strict_ge2", "vol_strict_ge2"):
        tp = fp = n_pred = n_gt = 0
        g_hit = Counter()
        g_tot = Counter()
        g_joint = Counter()
        prompt_hit_trad = prompt_hit_exact = 0
        slots_by_pid = {}
        ev_cnt = Counter()

        for pid in pids:
            H, W = pages_hw[pid]
            vol = "_".join(pid.split("_")[:2])
            vmap = {} if pol_name == "none" else (page_vmaps[pid] if pol_name == "page_strict_ge2" else vol_vmaps[vol])
            d = json.loads((LABELS_DIR / f"{pid}.json").read_text())
            sx, sy = W / d["width"], H / d["height"]
            gts = []
            for ch in d["chars"]:
                if not ch.get("txt"):
                    continue
                g = ch["grade"] if ch["grade"] not in (None, "None") else "intact"
                if g == "intact":
                    continue
                x, y = max(0, round(ch["x"] * sx)), max(0, round(ch["y"] * sy))
                u, v = min(W, round((ch["x"] + ch["w"]) * sx)), min(H, round((ch["y"] + ch["h"]) * sy))
                if x < u and y < v:
                    gts.append(([x, y, u, v], g, ch["txt"]))
                    g_tot[g] += 1
            n_gt += len(gts)

            slots = []
            for c in pages_cells[pid]:
                if c["p_fused"] < THR_DET:
                    continue
                cid = c["cell_id"]
                o1 = c["top1"] if len(c["top1"]) == 1 else "待"
                tch = c["taisho_char"]
                if len(tch) == 1:
                    pred_ch = vmap.get(tch, tch)
                    ev = "taisho_top5_vmap" if pred_ch != tch else "taisho_top5_dp"
                else:
                    pred_ch = o1
                    ev = f"{tag}_ocr_fallback"
                ev_cnt[ev] += 1
                slots.append({
                    "cell_id": cid,
                    "bbox": [int(round(v)) for v in c["bbox_px"]],
                    "glyph_bbox": [int(round(v)) for v in c["bbox_px"]],
                    "recovered_character": pred_ch,
                    "disposition": "submit",
                    "evidence_type": ev,
                    "c4_prob": round(c["p_fused"], 4),
                })

            slots_by_pid[pid] = slots
            n_pred += len(slots)
            used = set()
            for s in slots:
                pb = s["bbox"]
                bi, bj = 0.0, -1
                for j, (gb, _g, _t) in enumerate(gts):
                    if j in used:
                        continue
                    v_iou = _iou(pb, gb)
                    if v_iou > bi:
                        bi, bj = v_iou, j
                if bi >= 0.50 and bj >= 0:
                    used.add(bj)
                    tp += 1
                    _, gg, gtxt = gts[bj]
                    g_hit[gg] += 1
                    if s["recovered_character"] == gtxt:
                        prompt_hit_exact += 1
                    if _trad_eq(s["recovered_character"], gtxt):
                        prompt_hit_trad += 1
                        g_joint[gg] += 1
                else:
                    fp += 1

        P = tp / max(1, n_pred)
        R = tp / max(1, n_gt)
        F1 = 2 * P * R / max(1e-9, P + R)
        rep = {
            "n_gt": n_gt, "n_pred": n_pred, "tp": tp, "fp": fp,
            "P": round(100 * P, 2), "R": round(100 * R, 2), "F1": round(100 * F1, 2),
            "r_L": round(100 * g_hit["light"] / max(1, g_tot["light"]), 2),
            "r_M": round(100 * g_hit["medium"] / max(1, g_tot["medium"]), 2),
            "r_S": round(100 * g_hit["severe"] / max(1, g_tot["severe"]), 2),
            "missed_severe": g_tot["severe"] - g_hit["severe"],
            "prompt_acc_trad_on_tp": round(100 * prompt_hit_trad / max(1, tp), 2),
            "prompt_acc_exact_on_tp": round(100 * prompt_hit_exact / max(1, tp), 2),
            "JOINT_trad": round(100 * prompt_hit_trad / max(1, n_gt), 2),
            "JOINT_exact": round(100 * prompt_hit_exact / max(1, n_gt), 2),
            "JOINT_severe_trad": round(100 * g_joint["severe"] / max(1, g_tot["severe"]), 2),
            "aligned_pages": sum(1 for v in doc_ids.values() if v),
            "evidence_counts": dict(ev_cnt),
        }
        policy_reports[pol_name] = rep
        packed_slots_by_policy[pol_name] = slots_by_pid
        print(
            f"  [{tag} | {pol_name:15s}] F1={rep['F1']:.2f}% (P={rep['P']:.2f} R={rep['R']:.2f}) "
            f"r_S={rep['r_S']:.2f}% | Prompt_trad={rep['prompt_acc_trad_on_tp']:.2f}% "
            f"exact={rep['prompt_acc_exact_on_tp']:.2f}% | JOINT_trad={rep['JOINT_trad']:.2f}% "
            f"JOINT_S={rep['JOINT_severe_trad']:.2f}% aligned={rep['aligned_pages']}/50",
            flush=True,
        )
    return policy_reports, packed_slots_by_policy


def run_stage4_qwen256_zero_autohdr(
    pids: list[str],
    base_cells: dict[str, list[dict]],
    slots_by_pid: dict[str, list[dict]],
    out_dir: Path,
    tag: str,
    gpu_gen: int,
    lora_path: Path = LORA_256,
    run_gate3_retry: bool = True,
) -> dict:
    """Run Qwen-Image 256^2 BF16 NoViT + Gate 3 retry scored by open-source O0_2D_Y (ZERO AutoHDR!)."""
    import run_qwen256_eval as rq

    device = torch.device(f"cuda:{gpu_gen}")
    pack_root = out_dir / f"inputs_{tag}"
    out_gen = out_dir / f"out_{tag}_v5a"
    out_retry = out_dir / f"out_{tag}_v5b_retry"

    bundles = []
    for pid in pids:
        src = HSR_IMG / pid / "page.png"
        gray = np.asarray(Image.open(src).convert("L"), dtype=np.uint8)
        cells_all = [{"cell_id": c["cell_id"], "bbox_px": [int(round(v)) for v in c["bbox_px"]]} for c in base_cells[pid]]
        slots = slots_by_pid[pid]
        pdir = pack_root / pid
        pdir.mkdir(parents=True, exist_ok=True)
        led = {"page_id": pid, "cells": cells_all, "slots": slots}
        apply_image_policy(led, gray)
        conds = write_qwen_inputs(pdir, src, gray, led)
        cinfo_list = json.loads((pdir / "qwen_input/crops_info.json").read_text())
        ev_by_id = {s["cell_id"]: (s["evidence_type"], s["c4_prob"]) for s in slots}
        b_slots, crop_paths, crops_info, prompts = [], [], [], []
        for c, ci in zip(conds, cinfo_list, strict=True):
            ev_t, c4_p = ev_by_id[c["cell_id"]]
            b_slots.append({
                "cell_id": c["cell_id"], "target_bbox": c["glyph_bbox"], "edit_bbox": c["edit_bbox"],
                "damage_bin": c["damage_bin"], "char": c["char"],
                "evidence_type": ev_t, "c4_prob": c4_p,
            })
            crop_paths.append(pdir / "qwen_input" / c["crop_rel"])
            crops_info.append((ci["gx1"], ci["gy1"], ci["gx2"], ci["gy2"], ci["side"]))
            prompts.append(c["prompt"])
        bundles.append({
            "page_id": pid, "raw_gray": gray, "slots": b_slots,
            "crop_paths": crop_paths, "crops_info": crops_info, "prompts": prompts,
        })

    # Reuse exact verbatim raw_256 crops from Stage3-v4a and Stage3-v3a (strict (pid, prompt, target_bbox, edit_bbox) match)
    reuse_map = {}
    for root_in, root_out in (
        (V3_DIR / "stage3_v3_inputs", V3_DIR / "out_stage3_v3a_ep04"),
        (V4_DIR / "inputs_vol_strict_ge2", V4_DIR / "out_vol_strict_ge2_v4a"),
    ):
        for pid in pids:
            cf_old = root_in / pid / "qwen_input/conditions.json"
            if not cf_old.exists():
                continue
            for c in json.loads(cf_old.read_text()):
                for rp in (
                    root_out / "raw_256" / pid / f"{c['cell_id']}.png",
                    root_out / "pages" / pid / "raw_256" / f"{c['cell_id']}.png",
                ):
                    if rp.exists():
                        reuse_map[(pid, c["prompt"], tuple(c["glyph_bbox"]), tuple(c["edit_bbox"]))] = rp
                        break

    MODEL_DIR = Path("/root/models/Qwen-Image-2.1-Turbo")
    TE_DIR = Path("/root/models/Qwen3-VL-NoViT")

    run_keys, run_prompts, run_crops = [], [], []
    reused_paths = {}
    for b in bundles:
        pid = b["page_id"]
        for s, cp, pr in zip(b["slots"], b["crop_paths"], b["prompts"], strict=True):
            sig = (pid, pr, tuple(s["target_bbox"]), tuple(s["edit_bbox"]))
            if sig in reuse_map:
                reused_paths[(pid, s["cell_id"])] = reuse_map[sig]
            else:
                run_keys.append((pid, s["cell_id"]))
                run_prompts.append(pr)
                run_crops.append(cp)

    print(f"[Stage4 {tag}] Total={len(reused_paths)+len(run_keys)} | reused={len(reused_paths)} | delta_gen={len(run_keys)}", flush=True)
    gen_imgs = {}
    delta_gen_s = 0.0
    if run_keys:
        tg0 = time.perf_counter()
        prefix_hs, ipm_prefix, suf_hs_list, _ = rq.encode_novit_suffixes(run_prompts, TE_DIR, device)
        torch.cuda.empty_cache()
        cond_all, lh, lw, _ = rq.vae_encode_all(run_crops, MODEL_DIR, device)
        out_all, _ = rq.dit_denoise_all(
            cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list,
            MODEL_DIR, lora_path, 32.0, device, dit_bs=16, seed=42,
        )
        del cond_all, suf_hs_list
        torch.cuda.empty_cache()
        imgs_out, _ = rq.vae_decode_all(out_all, lh, lw, MODEL_DIR, device)
        del out_all
        torch.cuda.empty_cache()
        for k, im in zip(run_keys, imgs_out, strict=True):
            gen_imgs[k] = im
        delta_gen_s = time.perf_counter() - tg0
        print(f"[Stage4 {tag}] Generated {len(run_keys)} deltas in {delta_gen_s:.1f}s", flush=True)

    (out_gen / "pages").mkdir(parents=True, exist_ok=True)
    (out_gen / "raw_256").mkdir(parents=True, exist_ok=True)
    for b in bundles:
        pid = b["page_id"]
        raw_dir = out_gen / "raw_256" / pid
        raw_dir.mkdir(parents=True, exist_ok=True)
        restored_pil = []
        for s in b["slots"]:
            k = (pid, s["cell_id"])
            im = gen_imgs[k] if k in gen_imgs else Image.open(reused_paths[k]).convert("RGB")
            im.save(raw_dir / f"{s['cell_id']}.png")
            restored_pil.append(im)
        p_out = out_gen / "pages" / pid
        p_out.mkdir(parents=True, exist_ok=True)
        out_box, out_nb = composite_outputs(b["raw_gray"], b["slots"], b["crops_info"], restored_pil)
        Image.fromarray(out_box, mode="L").save(p_out / "box_blend.png")
        Image.fromarray(out_nb, mode="L").save(p_out / "nb_blend.png")

    # External frozen official evaluator ONLY (not part of runtime pipeline!)
    sc_v5a = rq.score_pages(bundles, out_gen)
    print(
        f"=== [Stage3-v5a {tag} | ZERO AutoHDR] damaged={sc_v5a['ocr']['damaged']['nb_blend_pct']:.2f}% "
        f"(L={sc_v5a['ocr']['light']['nb_blend_pct']:.2f}% M={sc_v5a['ocr']['medium']['nb_blend_pct']:.2f}% "
        f"S={sc_v5a['ocr']['severe']['nb_blend_pct']:.2f}%) | intact={sc_v5a['ocr']['intact']['nb_blend_pct']:.2f}% "
        f"all={sc_v5a['ocr']['all']['nb_blend_pct']:.2f}% ===",
        flush=True,
    )
    res = {
        "n_total": len(reused_paths) + len(run_keys),
        "n_reused": len(reused_paths),
        "n_delta_gen": len(run_keys),
        "delta_gen_s": round(delta_gen_s, 1),
        "v5a": sc_v5a,
    }

    if run_gate3_retry:
        # Gate 3 closed-loop self-check using open-source Stele3D-OCR O0_2D_Y (ZERO AutoHDR!)
        o0_model, o0_vocab = load_stele3d_ocr("O0_2D_Y", device)
        retry_items = []
        for bi, b in enumerate(bundles):
            pid = b["page_id"]
            im_nb = np.asarray(Image.open(out_gen / "pages" / pid / "nb_blend.png").convert("L"), dtype=np.uint8)
            h, w = im_nb.shape
            cand_idxs = [si for si, s in enumerate(b["slots"]) if s["damage_bin"] == "severe" or s["c4_prob"] >= 0.90]
            if not cand_idxs:
                continue
            crops = []
            for si in cand_idxs:
                x, y, u, v = [int(round(val)) for val in b["slots"][si]["target_bbox"]]
                x, y, u, v = max(0, x), max(0, y), min(w, u), min(h, v)
                crops.append(im_nb[y:v, x:u])
            chars, probs = run_o0_on_crops(o0_model, o0_vocab, crops, device)
            for si, c_top, p_top in zip(cand_idxs, chars, probs, strict=True):
                s = b["slots"][si]
                tgt = s["char"]
                if not _trad_eq(c_top[0], tgt):
                    p_tgt = max((float(tp) for tc, tp in zip(c_top, p_top) if _trad_eq(tc, tgt)), default=0.0)
                    retry_items.append({
                        "bi": bi, "si": si, "pid": pid, "cid": s["cell_id"],
                        "tgt": tgt, "orig_p_tgt": p_tgt,
                        "crop_path": b["crop_paths"][si], "prompt": b["prompts"][si],
                    })

        print(f"[Gate 3 {tag} | O0_2D_Y] Triggered {len(retry_items)} retries...", flush=True)
        upgraded = {}
        if retry_items:
            del o0_model
            torch.cuda.empty_cache()
            r_prompts = [r["prompt"] for r in retry_items]
            r_crops = [r["crop_path"] for r in retry_items]
            prefix_hs, ipm_prefix, suf_hs_list, _ = rq.encode_novit_suffixes(r_prompts, TE_DIR, device)
            torch.cuda.empty_cache()
            cond_all, lh, lw, _ = rq.vae_encode_all(r_crops, MODEL_DIR, device)
            cand_seeds = {}
            for sd in (101, 202):
                out_all, _ = rq.dit_denoise_all(
                    cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list,
                    MODEL_DIR, lora_path, 32.0, device, dit_bs=16, seed=sd,
                )
                cand_seeds[sd], _ = rq.vae_decode_all(out_all, lh, lw, MODEL_DIR, device)
                del out_all
                torch.cuda.empty_cache()
            del cond_all, suf_hs_list
            torch.cuda.empty_cache()

            o0_model, o0_vocab = load_stele3d_ocr("O0_2D_Y", device)
            for sd in (101, 202):
                eval_crops = []
                for ri, im_256 in zip(retry_items, cand_seeds[sd], strict=True):
                    b = bundles[ri["bi"]]
                    ci = b["crops_info"][ri["si"]]
                    side = ci[4]
                    im_s = im_256.convert("L").resize((side, side), Image.BICUBIC)
                    gx1, gy1 = ci[0], ci[1]
                    bx1, by1, bx2, by2 = [int(round(val)) for val in b["slots"][ri["si"]]["target_bbox"]]
                    lx1, ly1 = max(0, bx1 - gx1), max(0, by1 - gy1)
                    lx2, ly2 = min(side, bx2 - gx1), min(side, by2 - gy1)
                    eval_crops.append(np.asarray(im_s, dtype=np.uint8)[ly1:ly2, lx1:lx2])
                chars, probs = run_o0_on_crops(o0_model, o0_vocab, eval_crops, device)
                for ri, im_256, c_top, p_top in zip(retry_items, cand_seeds[sd], chars, probs, strict=True):
                    tgt = ri["tgt"]
                    p_tgt = max((float(tp) for tc, tp in zip(c_top, p_top) if _trad_eq(tc, tgt)), default=0.0)
                    top1_ok = _trad_eq(c_top[0], tgt)
                    k = (ri["pid"], ri["cid"])
                    prev_sc = upgraded[k][0] if k in upgraded else (0, ri["orig_p_tgt"])
                    cur_sc = (1 if top1_ok else 0, p_tgt)
                    if cur_sc > prev_sc and (top1_ok or p_tgt >= ri["orig_p_tgt"] + 0.15):
                        upgraded[k] = (cur_sc, im_256)
        del o0_model
        torch.cuda.empty_cache()

        print(f"[Gate 3 {tag} | O0_2D_Y] Upgraded {len(upgraded)} / {len(retry_items)} slots!", flush=True)
        (out_retry / "pages").mkdir(parents=True, exist_ok=True)
        for b in bundles:
            pid = b["page_id"]
            restored_pil = []
            for s in b["slots"]:
                k = (pid, s["cell_id"])
                im = upgraded[k][1] if k in upgraded else Image.open(out_gen / "raw_256" / pid / f"{s['cell_id']}.png").convert("RGB")
                restored_pil.append(im)
            p_out = out_retry / "pages" / pid
            p_out.mkdir(parents=True, exist_ok=True)
            out_box, out_nb = composite_outputs(b["raw_gray"], b["slots"], b["crops_info"], restored_pil)
            Image.fromarray(out_box, mode="L").save(p_out / "box_blend.png")
            Image.fromarray(out_nb, mode="L").save(p_out / "nb_blend.png")

        sc_v5b = rq.score_pages(bundles, out_retry)
        print(
            f"=== [Stage3-v5b Retry {tag} | ZERO AutoHDR] damaged={sc_v5b['ocr']['damaged']['nb_blend_pct']:.2f}% "
            f"(L={sc_v5b['ocr']['light']['nb_blend_pct']:.2f}% M={sc_v5b['ocr']['medium']['nb_blend_pct']:.2f}% "
            f"S={sc_v5b['ocr']['severe']['nb_blend_pct']:.2f}%) | intact={sc_v5b['ocr']['intact']['nb_blend_pct']:.2f}% "
            f"all={sc_v5b['ocr']['all']['nb_blend_pct']:.2f}% ===",
            flush=True,
        )
        res["v5b_retry"] = sc_v5b
        res["n_retried"] = len(retry_items)
        res["n_upgraded"] = len(upgraded)

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/ggl_exp/stage3_v5_zero_autohdr"))
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--mode", choices=["frontend", "full"], default="full")
    ap.add_argument("--gen-arm", default="O1_3D_Raking4", choices=["O0_2D_Y", "O1_3D_Raking4"])
    ap.add_argument("--policy", default="vol_strict_ge2")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    pids = [r["page_id"] for r in json.loads((HSR_ROOT / "inputs.json").read_text())]
    preds_all = json.loads(D0_PREDS.read_text(encoding="utf-8"))

    # 1. Build standalone CharDetYYD D0_Y_base grids + preload Y / YD3
    print("[Stage3-v5] Building standalone CharDetYYD D0_Y_base grids...", flush=True)
    base_cells = {}
    pages_hw = {}
    pages_gray = {}
    pages_yd3 = {}
    for pid in pids:
        gray = np.asarray(Image.open(HSR_IMG / pid / "page.png").convert("L"), dtype=np.uint8)
        H, W = gray.shape
        pages_hw[pid] = (H, W)
        pages_gray[pid] = gray
        with np.load(YD_NEW_DIR / f"{pid}.npz") as z:
            d = np.clip(z["d_half"].astype(np.float32), 0.0, 3.0)
            d_floor = float(np.percentile(d, 20))
            d_rel_u8 = np.clip((d - d_floor) / 1.8 * 255.0, 0.0, 255.0).astype(np.uint8)
            pages_yd3[pid] = np.stack([d_rel_u8, z["prv_half"].astype(np.uint8), z["drw_half"].astype(np.uint8)], axis=-1)
        dets = [{"bbox": d["bbox"], "score": d["score"]} for d in preds_all[pid]]
        cells, _meta = fuse_det_and_dgl_boxes(dets, np.zeros((H, W), dtype=np.uint8), (W, H))
        base_cells[pid] = cells

    # 2. Score C4_convnext_t_y_yd (4xTTA) + V2_D_full (w=0.10)
    print(f"[Stage3-v5] Running C4 4xTTA on cuda:{args.gpu}...", flush=True)
    c4_model = cfv2.CharDmgV2("convnext_tiny", in_ch=7).to(device).eval()
    c4_model.load_state_dict(
        torch.load("/root/bagel_exp/ggl_exp/char_fullres_exp/v2/models/C4_convnext_t_y_yd.pt", map_location="cpu", weights_only=True)
    )
    pages_mem, pid_to_idx, samples, sample_refs = [], {}, [], []
    for pid in pids:
        pid_to_idx[pid] = len(pages_mem)
        pages_mem.append(cf.make_page_entry(pid, HSR_IMG / pid / "page.png", YD_NEW_DIR / f"{pid}.npz", need_yd=True))
        for ci, c in enumerate(base_cells[pid]):
            x0, y0, x1, y1 = [int(round(v)) for v in c["bbox_px"]]
            samples.append((pid_to_idx[pid], x0, y0, x1, y1, 0))
            sample_refs.append((pid, ci))
    ds = cf.CharCropDataset(pages_mem, samples, crop_size=128, use_yd=True, train=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=192, shuffle=False, num_workers=4)
    probs_all = []
    with torch.no_grad():
        for x, _g in dl:
            x = x.to(device, dtype=torch.float32)
            pa = 0.0
            for fh, fv in ((False, False), (True, False), (False, True), (True, True)):
                xf = cfv2.apply_flip_with_normals(x, fh, fv, has_yd=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lc, lo = c4_model(xf)
                pa = pa + 0.5 * ((1.0 - torch.softmax(lc.float(), dim=1)[:, 0]) + torch.sigmoid(lo.float()[:, 0]))
            probs_all.append((pa / 4.0).cpu().numpy())
    p_c4_flat = np.concatenate(probs_all, axis=0)
    del c4_model, ds, dl, pages_mem
    torch.cuda.empty_cache()

    for (pid, ci), pc4 in zip(sample_refs, p_c4_flat):
        base_cells[pid][ci]["c4_prob"] = float(pc4)
    for pid in pids:
        H, W = pages_hw[pid]
        v2d = np.load(V2_HSR_PROBS / f"{pid}_V2_D_full.npy")
        for c in base_cells[pid]:
            v2m, v2x = _pool_map(v2d, c["bbox_px"], (H, W))
            c["p_fused"] = (1.0 - W_V2D) * c["c4_prob"] + W_V2D * (0.5 * v2m + 0.5 * v2x)

    # 3. Load Full Taisho T01-T32 index once
    print("[Stage3-v5] Loading Full Taisho T01-T32 index...", flush=True)
    idx = pickle.loads(Path("/root/bagel_exp/cbeta_taisho_full/taisho_t01_t32_index.pkl").read_bytes())
    xml_root = Path("/root/bagel_exp/cbeta_taisho_full/xml-p5")
    xml_map = {p.stem: p for p in xml_root.rglob("*.xml")}
    trad_cache: dict[str, str] = {}

    def get_trad_text(doc_id: str, expected_simp: str) -> str:
        if doc_id not in trad_cache:
            root = bt.ET.parse(xml_map[doc_id]).getroot()
            body = next(el for el in root.iter() if bt._localname(el.tag) == "body")
            parts: list[str] = []
            bt._extract_cjk(body, parts)
            comp = bt.compact(bt.CJK_RE.sub("", "".join(parts)))
            if len(comp) == len(expected_simp):
                trad_cache[doc_id] = comp
            else:
                out_c: list[str] = []
                for ch in comp:
                    s_ch = bt.to_simplified(ch)
                    out_c.extend([ch] * max(1, len(s_ch)))
                trad_cache[doc_id] = "".join(out_c[: len(expected_simp)])
        return trad_cache[doc_id]

    box_jobs = [(pid, ci, c["bbox_px"]) for pid in pids for ci, c in enumerate(base_cells[pid])]
    print(f"[Stage3-v5] Total standalone grid boxes: {len(box_jobs)}", flush=True)

    # 4. Controlled A/B: O0_2D_Y vs O1_3D_Raking4 inside ZERO-AutoHDR, ZERO-VLM pipeline!
    summary = {"n_boxes": len(box_jobs), "arms": {}}
    gen_slots = None
    for arm in ("O0_2D_Y", "O1_3D_Raking4"):
        model, vocab = load_stele3d_ocr(arm, device)
        chars, probs, ocr_s = run_stele3d_ocr_on_boxes(arm, model, vocab, pages_gray, pages_yd3, box_jobs, device)
        del model
        torch.cuda.empty_cache()

        arm_cells = {pid: [dict(c) for c in base_cells[pid]] for pid in pids}
        for (pid, ci, _bb), tc, tp in zip(box_jobs, chars, probs, strict=True):
            arm_cells[pid][ci]["top10_chars"] = tc
            arm_cells[pid][ci]["top10_probs"] = [float(v) for v in tp]

        t_dp0 = time.perf_counter()
        doc_ids = {}
        for pid in pids:
            cells = arm_cells[pid]
            c4_map = {c["cell_id"]: c["c4_prob"] for c in cells}
            doc_id, _sc, mp, _pairs, _trad, _off = s2.align_page_top5(cells, c4_map, idx, get_trad_text)
            doc_ids[pid] = doc_id
            for c in cells:
                c["top1"] = (c["top10_chars"][0] if c["top10_chars"] else "").strip()
                c["p1"] = float(c["top10_probs"][0]) if c["top10_probs"] else 0.0
                c["taisho_char"] = (mp.get(c["cell_id"]) or "").strip()
        dp_s = time.perf_counter() - t_dp0

        pol_rep, packed = eval_policies(pids, pages_hw, arm_cells, doc_ids, arm)
        summary["arms"][arm] = {
            "ocr_s": round(ocr_s, 2),
            "ocr_ms_per_1k": round(1000.0 * ocr_s / max(1, len(box_jobs)) * 1000.0, 1),
            "dp_s": round(dp_s, 2),
            "policies": pol_rep,
        }
        if arm == args.gen_arm:
            gen_slots = packed[args.policy]

    summary["frontend_wall_s"] = round(time.perf_counter() - t0, 1)
    (args.out_dir / "frontend_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.mode == "full":
        assert gen_slots is not None
        s4 = run_stage4_qwen256_zero_autohdr(
            pids, base_cells, gen_slots, args.out_dir, args.gen_arm, gpu_gen=args.gpu, run_gate3_retry=True
        )
        summary["stage4"] = s4
        (args.out_dir / "full_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage3-v5] DONE in {time.perf_counter() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
