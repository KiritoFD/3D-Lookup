"""Phase-1 24H: Qwen-Image 256^2 BF16 Execution & Few-Step Benchmark (Q0 / Q1 / Q2).

Strictly NO history generated-image reuse! Loads frozen 4,852-slot Stage3-v5 input tree
(or fixed 10-page dev set) and records exact per-phase timings:
  - te_load_s, te_enc_s
  - vae_enc_s
  - dit_load_s, dit_s, dit_s_per_slot, dit_peak_gb
  - vae_dec_s
  - composite_s
  - gate3_selfcheck_s, gate3_gen_s, n_retried, n_upgraded
  - total_gen_s (excluding external scoring!)
  - official hsr50_score.py accuracy (on 50p). Run phase1_qwen_audit.py for mask checks.

Supports:
  --name Q0_full50      : baseline replication (bs=16, 8 steps [0..7], Gate 3 O0_2D_Y seeds 101/202)
  --name custom         : arbitrary --step-indices, --dit-bs, --reuse-dit, --pages-file
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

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

from diffusers import (
    AutoencoderKLQwenImage21,
    FlowMatchEulerDiscreteScheduler,
    QwenImage21Transformer2DModel,
)

import cv2
import run_qwen256_eval as rq
import stele3d_ocr as s3o
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_train_v3 import load_turbo_sigmas
from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import composite_outputs
from benchmarks.stele_joint_eval.run_hirbench_stage3 import _trad_eq

OCR_DIR = Path("/root/bagel_exp/ggl_exp/stele3d_ocr_exp")


def _crop_letterbox(arr: np.ndarray, size: int, pad_val: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((size, size), pad_val, dtype=np.uint8)
    if h >= w:
        nh, nw = size, max(1, int(round(w * size / float(h))))
    else:
        nw, nh = size, max(1, int(round(h * size / float(w))))
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    rs = cv2.resize(arr, (nw, nh), interpolation=interp)
    out = np.full((size, size), pad_val, dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = rs
    return out


def load_stele3d_ocr(arm: str, device: torch.device) -> tuple[torch.nn.Module, list[str]]:
    vocab = json.loads((OCR_DIR / "vocab.json").read_text(encoding="utf-8"))
    ck = torch.load(OCR_DIR / f"{arm}_best.pt", map_location="cpu", weights_only=False)
    model = s3o.Stele3DOCRNet(in_ch=int(ck["in_ch"]), num_classes=len(vocab)).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, vocab


@torch.no_grad()
def run_o0_on_crops(model, vocab: list[str], gray_crops: list[np.ndarray], device: torch.device, bs: int = 256, img_size: int = 96):
    if not gray_crops:
        return [], []
    tensors = []
    for gc_im in gray_crops:
        if gc_im.ndim == 3:
            gc_im = cv2.cvtColor(gc_im, cv2.COLOR_RGB2GRAY)
        arr = np.zeros((4, img_size, img_size), dtype=np.float32)
        arr[0] = _crop_letterbox(gc_im, img_size, pad_val=127).astype(np.float32) / 255.0
        tensors.append(arr)
    chars_out, probs_out = [], []
    for i in range(0, len(tensors), bs):
        xb = torch.from_numpy(np.stack(tensors[i : i + bs], axis=0)).to(device, dtype=torch.float32)
        xin = s3o.build_ocr_input_gpu(xb, "O0_2D_Y")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _dmg = model(xin)
        vals, idxs = torch.topk(torch.softmax(logits.float(), dim=-1), k=10, dim=-1)
        for vv, ii in zip(vals.cpu().tolist(), idxs.cpu().tolist()):
            chars_out.append([vocab[j] for j in ii])
            probs_out.append(vv)
    return chars_out, probs_out

MODEL_DIR = Path("/root/models/Qwen-Image-2.1-Turbo")
TE_DIR = Path("/root/models/Qwen3-VL-NoViT")
HSR_ROOT = Path("/root/bagel_exp/hsr50_bf16_1224")
HSR_IMG = HSR_ROOT / "image_inputs"
DEFAULT_INPUTS = Path("/root/bagel_exp/ggl_exp/stage3_v5_zero_autohdr/inputs_O1_3D_Raking4")
DEFAULT_LORA = Path("/root/bagel_exp/qwen21_compress/run_256_128k_bf16_r32/lora_epoch_04.safetensors")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_v5_bundles(inputs_root: Path, page_ids: list[str] | None = None, img_root: Path = HSR_IMG) -> list[dict]:
    pids = sorted(p.name for p in inputs_root.iterdir() if p.is_dir() and (p / "qwen_input/crops_info.json").exists())
    if page_ids is not None:
        keep = set(page_ids)
        pids = [p for p in pids if p in keep]
    bundles = []
    for pid in pids:
        src = img_root / pid / "page.png"
        if not src.exists():
            src = img_root / f"{pid}.jpg"
        gray = np.asarray(Image.open(src).convert("L"), dtype=np.uint8)
        qi = inputs_root / pid / "qwen_input"
        conds = json.loads((qi / "conditions.json").read_text(encoding="utf-8"))
        cinfo_list = json.loads((qi / "crops_info.json").read_text(encoding="utf-8"))
        meta = json.loads((qi / "meta.json").read_text(encoding="utf-8")) if (qi / "meta.json").exists() else {}
        c4_by_id = {}
        pl_path = qi / "planned_ledger.json"
        if pl_path.exists():
            pl = json.loads(pl_path.read_text(encoding="utf-8"))
            c4_by_id = {sl["cell_id"]: float(sl.get("c4_prob", 0.0)) for sl in pl.get("slots", [])}
        slots, crop_paths, crops_info, prompts = [], [], [], []
        for c, ci in zip(conds, cinfo_list, strict=True):
            assert c["cell_id"] == ci["cell_id"]
            slots.append({
                "cell_id": c["cell_id"],
                "target_bbox": c["glyph_bbox"],
                "edit_bbox": c["edit_bbox"],
                "damage_bin": c["damage_bin"],
                "char": c["char"],
                "c4_prob": c4_by_id.get(c["cell_id"], float(c.get("c4_prob", 0.0))),
            })
            crop_paths.append(qi / c["crop_rel"])
            crops_info.append((ci["gx1"], ci["gy1"], ci["gx2"], ci["gy2"], ci["side"]))
            prompts.append(c["prompt"])
        bundles.append({
            "page_id": pid,
            "raw_gray": gray,
            "slots": slots,
            "crop_paths": crop_paths,
            "crops_info": crops_info,
            "prompts": prompts,
            "meta": meta,
        })
    return bundles


@torch.no_grad()
def load_dit_with_lora(model_dir: Path, lora_path: Path, alpha: float, device: torch.device):
    t0 = time.perf_counter()
    tr = QwenImage21Transformer2DModel.from_pretrained(
        str(model_dir), subfolder="transformer", dtype=torch.bfloat16,
    ).to(device).eval()
    n_merged = rq.merge_lora_bf16(tr, lora_path, alpha=alpha)
    sigmas_full = load_turbo_sigmas(str(model_dir))
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(str(model_dir), subfolder="scheduler")
    return tr, sigmas_full, sched, n_merged, time.perf_counter() - t0


@torch.no_grad()
def run_dit_with_steps(
    tr,
    sigmas_use,
    sched,
    cond_all: torch.Tensor,
    lh: int,
    lw: int,
    prefix_hs: torch.Tensor,
    ipm_prefix: torch.Tensor,
    suf_hs_list: list[torch.Tensor],
    device: torch.device,
    dit_bs: int = 16,
    seed: int = 42,
    tag: str = "pass1",
) -> tuple[torch.Tensor, dict]:
    N, n_tok, c_dim = cond_all.shape
    img_tok_c = n_tok // 4
    lp, dim = prefix_hs.shape
    prefix_d = prefix_hs.to(device, dtype=torch.bfloat16)
    ipm_pref_d = ipm_prefix.to(device, dtype=torch.bool)
    base_noise = torch.randn((1, n_tok, c_dim), generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.bfloat16)

    order = sorted(range(N), key=lambda i: suf_hs_list[i].shape[0])
    out_all = torch.empty((N, n_tok, c_dim), dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats(device)
    t1 = time.perf_counter()
    done = 0
    for st in range(0, N, dit_bs):
        idxs = order[st : st + dit_bs]
        B = len(idxs)
        in_lat = cond_all[idxs].to(device, dtype=torch.bfloat16, non_blocking=True)
        latents = base_noise.expand(B, -1, -1).clone().to(device, dtype=torch.bfloat16)

        max_ls = max(suf_hs_list[i].shape[0] for i in idxs)
        total_l = lp + max_ls
        pe = torch.zeros((B, total_l, dim), dtype=torch.bfloat16, device=device)
        pem = torch.zeros((B, total_l), dtype=torch.bool, device=device)
        pe[:, :lp] = prefix_d.unsqueeze(0)
        pem[:, :lp] = True
        for k, orig_i in enumerate(idxs):
            s = suf_hs_list[orig_i]
            ls = s.shape[0]
            pe[k, lp : lp + ls] = s.to(device, dtype=torch.bfloat16, non_blocking=True)
            pem[k, lp : lp + ls] = True

        ipm = torch.zeros((B, total_l), dtype=torch.bool, device=device)
        ipm[:, :lp] = ipm_pref_d.unsqueeze(0)
        img_mask = torch.cat([ipm, ipm.new_ones(B, img_tok_c)], dim=1)
        img_shapes = [[(1, lh, lw), (1, lh, lw)]] * B

        sched.set_timesteps(sigmas=sigmas_use, device=device)
        for t in sched.timesteps:
            model_in = torch.cat([in_lat, latents], dim=1)
            ts = t.expand(B).to(latents.dtype) / 1000.0
            noise_pred = tr(
                hidden_states=model_in,
                timestep=ts,
                encoder_hidden_states=pe,
                encoder_hidden_states_mask=pem,
                img_shapes=img_shapes,
                img_mask=img_mask,
                return_dict=False,
            )[0]
            noise_pred = noise_pred[:, -n_tok:]
            latents = sched.step(noise_pred, t, latents, return_dict=False)[0]

        out_cpu = latents.cpu().to(torch.bfloat16)
        for k, orig_i in enumerate(idxs):
            out_all[orig_i] = out_cpu[k]
        done += B
        if done % max(dit_bs, dit_bs * 20) == 0 or done == N:
            el = time.perf_counter() - t1
            rate = done / max(1e-6, el)
            print(f"  [{tag}] {done:4d}/{N} | {el/done:.3f}s/slot ({rate:.2f}/s, ETA={(N-done)/rate:.1f}s) | peak={torch.cuda.max_memory_allocated(device)/1e9:.2f}GB", flush=True)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t1
    pk = torch.cuda.max_memory_allocated(device) / 1e9
    return out_all, {"tag": tag, "n": N, "steps": len(sigmas_use), "dit_bs": dit_bs, "seed": seed, "s": round(dt, 2), "s_per_slot": round(dt / max(1, N), 4), "peak_gb": round(pk, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--inputs-root", type=Path, default=DEFAULT_INPUTS)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--lora", type=Path, default=DEFAULT_LORA)
    ap.add_argument("--dit-bs", type=int, default=16)
    ap.add_argument("--step-indices", type=str, default="0,1,2,3,4,5,6,7")
    ap.add_argument("--retry-step-indices", type=str, default="0,1,2,3,4,5,6,7")
    ap.add_argument("--reuse-dit", action="store_true")
    ap.add_argument("--skip-gate3", action="store_true")
    ap.add_argument("--skip-score", action="store_true")
    ap.add_argument("--conditional-seed2", action="store_true", help="Skip seed 202 when seed 101 already passes top-1!")
    ap.add_argument("--resume-pass1", action="store_true", help="Reuse already-saved out-dir/pass1 crops and run Gate 3 + score only.")
    ap.add_argument("--pages-file", type=Path, default=None)
    ap.add_argument("--img-root", type=Path, default=HSR_IMG)
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    device = torch.device(f"cuda:{args.gpu}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    step_idx = [int(x) for x in args.step_indices.split(",") if x.strip()]
    retry_step_idx = [int(x) for x in args.retry_step_indices.split(",") if x.strip()]

    page_ids = None
    if args.pages_file is not None:
        page_ids = json.loads(args.pages_file.read_text(encoding="utf-8"))
    bundles = load_v5_bundles(args.inputs_root, page_ids=page_ids, img_root=args.img_root)

    flat_keys, flat_prompts, flat_crops = [], [], []
    slot_to_flat = {}
    for bi, b in enumerate(bundles):
        for si, (s, cp, pr) in enumerate(zip(b["slots"], b["crop_paths"], b["prompts"], strict=True)):
            slot_to_flat[(bi, si)] = len(flat_keys)
            flat_keys.append((b["page_id"], s["cell_id"]))
            flat_prompts.append(pr)
            flat_crops.append(cp)

    print(f"[{args.name}] pages={len(bundles)} total_slots={len(flat_keys)} bs={args.dit_bs} steps={step_idx} retry_steps={retry_step_idx} reuse_dit={args.reuse_dit}", flush=True)
    timings = {}

    # Phase 1: TE (NoViT)
    prefix_hs, ipm_prefix, suf_hs_list, t_te = rq.encode_novit_suffixes(flat_prompts, TE_DIR, device)
    timings.update(t_te)

    # Phase 2: VAE Encode
    cond_all, lh, lw, t_ve = rq.vae_encode_all(flat_crops, MODEL_DIR, device)
    timings.update(t_ve)

    out_p1 = args.out_dir / "pass1"
    if not args.resume_pass1:
        # Phase 3: DiT Pass 1
        tr, sigmas_full, sched, n_merged, dit_load_s = load_dit_with_lora(MODEL_DIR, args.lora, 32.0, device)
        sig_use = [float(sigmas_full[i]) for i in step_idx]
        sig_retry = [float(sigmas_full[i]) for i in retry_step_idx]
        timings["dit_load_pass1_s"] = round(dit_load_s, 2)
        timings["sigmas_pass1"] = sig_use
        out_all, d1 = run_dit_with_steps(tr, sig_use, sched, cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list, device, dit_bs=args.dit_bs, seed=42, tag="pass1")
        timings["pass1_dit"] = d1

        if args.reuse_dit:
            tr.to("cpu")
            torch.cuda.empty_cache()
        else:
            del tr
            gc.collect()
            torch.cuda.empty_cache()
            tr = None

        # Phase 4: VAE Decode + Composite Pass 1
        imgs_p1, t_vd = rq.vae_decode_all(out_all, lh, lw, MODEL_DIR, device)
        timings.update(t_vd)
        del out_all
        torch.cuda.empty_cache()

        tc0 = time.perf_counter()
        (out_p1 / "pages").mkdir(parents=True, exist_ok=True)
        (out_p1 / "raw_256").mkdir(parents=True, exist_ok=True)
        ptr = 0
        for b in bundles:
            pid = b["page_id"]
            rd = out_p1 / "raw_256" / pid
            rd.mkdir(parents=True, exist_ok=True)
            restored = []
            for s in b["slots"]:
                im = imgs_p1[ptr]
                ptr += 1
                im.save(rd / f"{s['cell_id']}.png")
                restored.append(im)
            pd = out_p1 / "pages" / pid
            pd.mkdir(parents=True, exist_ok=True)
            out_box, out_nb = composite_outputs(b["raw_gray"], b["slots"], b["crops_info"], restored)
            Image.fromarray(out_box, mode="L").save(pd / "box_blend.png")
            Image.fromarray(out_nb, mode="L").save(pd / "nb_blend.png")
        timings["composite_pass1_s"] = round(time.perf_counter() - tc0, 2)
    else:
        tr = None
        sigmas_full = load_turbo_sigmas(str(MODEL_DIR))
        sig_use = [float(sigmas_full[i]) for i in step_idx]
        sig_retry = [float(sigmas_full[i]) for i in retry_step_idx]
        sched = FlowMatchEulerDiscreteScheduler.from_pretrained(str(MODEL_DIR), subfolder="scheduler")
        timings["resumed_from_pass1"] = True

    result = {
        "name": args.name,
        "n_pages": len(bundles),
        "n_slots": len(flat_keys),
        "lora": str(args.lora),
        "lora_sha256": sha256_file(args.lora),
        "step_indices": step_idx,
        "retry_step_indices": retry_step_idx,
        "dit_bs": args.dit_bs,
        "reuse_dit": args.reuse_dit,
        "conditional_seed2": args.conditional_seed2,
        "timings": timings,
    }

    # Gate 3 (open-source O0_2D_Y self-check + seeds 101/202)
    final_out_dir = out_p1
    if not args.skip_gate3:
        tg0 = time.perf_counter()
        o0_model, o0_vocab = load_stele3d_ocr("O0_2D_Y", device)
        retry_items = []
        for bi, b in enumerate(bundles):
            pid = b["page_id"]
            im_nb = np.asarray(Image.open(out_p1 / "pages" / pid / "nb_blend.png").convert("L"), dtype=np.uint8)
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
                    retry_items.append({"bi": bi, "si": si, "fi": slot_to_flat[(bi, si)], "pid": pid, "cid": s["cell_id"], "tgt": tgt, "orig_p_tgt": p_tgt})
        del o0_model
        torch.cuda.empty_cache()
        timings["gate3_check1_s"] = round(time.perf_counter() - tg0, 2)
        timings["n_retried"] = len(retry_items)

        upgraded = {}
        n_seed2 = 0
        if retry_items:
            t_r0 = time.perf_counter()
            if tr is None:
                tr, sigmas_full, sched, _, ld_r = load_dit_with_lora(MODEL_DIR, args.lora, 32.0, device)
                timings["dit_load_retry_s"] = round(ld_r, 2)
            else:
                tr.to(device)

            # Seed 101 (reuse cached cond_all & suf_hs_list!)
            fis1 = [r["fi"] for r in retry_items]
            cond1 = cond_all[fis1]
            sufs1 = [suf_hs_list[i] for i in fis1]
            out1, d_r1 = run_dit_with_steps(tr, sig_retry, sched, cond1, lh, lw, prefix_hs, ipm_prefix, sufs1, device, dit_bs=args.dit_bs, seed=101, tag="retry101")
            timings["retry101_dit"] = d_r1
            # Move DiT to CPU before VAE Decode to prevent 24GB OOM!
            tr.to("cpu")
            torch.cuda.empty_cache()
            imgs1, _ = rq.vae_decode_all(out1, lh, lw, MODEL_DIR, device)
            del out1
            torch.cuda.empty_cache()

            o0_model, o0_vocab = load_stele3d_ocr("O0_2D_Y", device)
            need_s2 = []
            for ri, im_256 in zip(retry_items, imgs1, strict=True):
                b = bundles[ri["bi"]]
                ci = b["crops_info"][ri["si"]]
                side = ci[4]
                im_s = im_256.convert("L").resize((side, side), Image.BICUBIC)
                gx1, gy1 = ci[0], ci[1]
                bx1, by1, bx2, by2 = [int(round(val)) for val in b["slots"][ri["si"]]["target_bbox"]]
                lx1, ly1 = max(0, bx1 - gx1), max(0, by1 - gy1)
                lx2, ly2 = min(side, bx2 - gx1), min(side, by2 - gy1)
                ri["_crop1"] = np.asarray(im_s, dtype=np.uint8)[ly1:ly2, lx1:lx2]
                ri["_im1"] = im_256
            chars1, probs1 = run_o0_on_crops(o0_model, o0_vocab, [r["_crop1"] for r in retry_items], device)
            for ri, c_top, p_top in zip(retry_items, chars1, probs1, strict=True):
                tgt = ri["tgt"]
                p_tgt = max((float(tp) for tc, tp in zip(c_top, p_top) if _trad_eq(tc, tgt)), default=0.0)
                top1_ok = _trad_eq(c_top[0], tgt)
                k = (ri["pid"], ri["cid"])
                if (1 if top1_ok else 0, p_tgt) > (0, ri["orig_p_tgt"]) and (top1_ok or p_tgt >= ri["orig_p_tgt"] + 0.15):
                    upgraded[k] = ((1 if top1_ok else 0, p_tgt), ri["_im1"])
                if (not args.conditional_seed2) or (not top1_ok):
                    need_s2.append(ri)

            n_seed2 = len(need_s2)
            if need_s2:
                fis2 = [r["fi"] for r in need_s2]
                tr.to(device)
                out2, d_r2 = run_dit_with_steps(tr, sig_retry, sched, cond_all[fis2], lh, lw, prefix_hs, ipm_prefix, [suf_hs_list[i] for i in fis2], device, dit_bs=args.dit_bs, seed=202, tag="retry202")
                timings["retry202_dit"] = d_r2
                tr.to("cpu")
                torch.cuda.empty_cache()
                imgs2, _ = rq.vae_decode_all(out2, lh, lw, MODEL_DIR, device)
                del out2
                torch.cuda.empty_cache()
                crops2 = []
                for ri, im_256 in zip(need_s2, imgs2, strict=True):
                    b = bundles[ri["bi"]]
                    ci = b["crops_info"][ri["si"]]
                    side = ci[4]
                    im_s = im_256.convert("L").resize((side, side), Image.BICUBIC)
                    gx1, gy1 = ci[0], ci[1]
                    bx1, by1, bx2, by2 = [int(round(val)) for val in b["slots"][ri["si"]]["target_bbox"]]
                    lx1, ly1 = max(0, bx1 - gx1), max(0, by1 - gy1)
                    lx2, ly2 = min(side, bx2 - gx1), min(side, by2 - gy1)
                    crops2.append(np.asarray(im_s, dtype=np.uint8)[ly1:ly2, lx1:lx2])
                chars2, probs2 = run_o0_on_crops(o0_model, o0_vocab, crops2, device)
                for ri, im_256, c_top, p_top in zip(need_s2, imgs2, chars2, probs2, strict=True):
                    tgt = ri["tgt"]
                    p_tgt = max((float(tp) for tc, tp in zip(c_top, p_top) if _trad_eq(tc, tgt)), default=0.0)
                    top1_ok = _trad_eq(c_top[0], tgt)
                    k = (ri["pid"], ri["cid"])
                    prev_sc = upgraded[k][0] if k in upgraded else (0, ri["orig_p_tgt"])
                    if (1 if top1_ok else 0, p_tgt) > prev_sc and (top1_ok or p_tgt >= ri["orig_p_tgt"] + 0.15):
                        upgraded[k] = ((1 if top1_ok else 0, p_tgt), im_256)
            del o0_model
            if tr is not None:
                del tr
            gc.collect()
            torch.cuda.empty_cache()
            timings["gate3_gen_and_eval_s"] = round(time.perf_counter() - t_r0, 2)
        else:
            if tr is not None:
                del tr
                gc.collect()
                torch.cuda.empty_cache()

        timings["n_seed2"] = n_seed2
        timings["n_upgraded"] = len(upgraded)
        out_r = args.out_dir / "final_retry"
        (out_r / "pages").mkdir(parents=True, exist_ok=True)
        for b in bundles:
            pid = b["page_id"]
            restored = []
            for s in b["slots"]:
                k = (pid, s["cell_id"])
                im = upgraded[k][1] if k in upgraded else Image.open(out_p1 / "raw_256" / pid / f"{s['cell_id']}.png").convert("RGB")
                restored.append(im)
            pd = out_r / "pages" / pid
            pd.mkdir(parents=True, exist_ok=True)
            out_box, out_nb = composite_outputs(b["raw_gray"], b["slots"], b["crops_info"], restored)
            Image.fromarray(out_box, mode="L").save(pd / "box_blend.png")
            Image.fromarray(out_nb, mode="L").save(pd / "nb_blend.png")
        final_out_dir = out_r
    else:
        if tr is not None:
            del tr
            gc.collect()
            torch.cuda.empty_cache()

    # A resumed job excludes the original denoising pass and cannot time full generation.
    elapsed = round(time.perf_counter() - t_all0, 2)
    timer_key = "resume_wall_s" if args.resume_pass1 else "total_gen_s"
    timings[timer_key] = elapsed

    if not args.skip_score:
        sc_p1 = rq.score_pages(bundles, out_p1)
        result["score_pass1"] = sc_p1
        o = sc_p1["ocr"]
        print(f"=== [{args.name} pass1] {timer_key}={elapsed:.1f}s | dmg={o['damaged']['nb_blend_pct']:.2f}% (L={o['light']['nb_blend_pct']:.2f}% M={o['medium']['nb_blend_pct']:.2f}% S={o['severe']['nb_blend_pct']:.2f}%) intact={o['intact']['nb_blend_pct']:.2f}% all={o['all']['nb_blend_pct']:.2f}% ===", flush=True)
        if final_out_dir != out_p1:
            sc_f = rq.score_pages(bundles, final_out_dir)
            result["score_final"] = sc_f
            o = sc_f["ocr"]
            print(f"=== [{args.name} final] retried={timings.get('n_retried',0)} seed2={timings.get('n_seed2',0)} upgraded={timings.get('n_upgraded',0)} | dmg={o['damaged']['nb_blend_pct']:.2f}% (L={o['light']['nb_blend_pct']:.2f}% M={o['medium']['nb_blend_pct']:.2f}% S={o['severe']['nb_blend_pct']:.2f}%) intact={o['intact']['nb_blend_pct']:.2f}% all={o['all']['nb_blend_pct']:.2f}% ===", flush=True)

    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{args.name}] DONE {timer_key}={elapsed:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
