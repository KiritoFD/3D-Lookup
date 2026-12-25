"""Track 3.3 Gate: Zero-Retrain Drop-In Test of Distilled Qwen3.5-0.8B TE (1.59 GB) vs 15.1 GB NoViT.

Strictly controlled apples-to-apples test on 10 HSR50 pages (exact `stage3_v2_fast` or `hsr_boxes` slots):
  - Same frozen `Qwen-Image-2.1-Turbo` 256^2 BF16 DiT + `lora_epoch_04.safetensors` (alpha=32)
  - Same VAE crops, same seed=42, same official unchanged `hsr50_score.py` scoring (`score_pages`)
  - ONLY difference: `15.1 GB Qwen3-VL-NoViT` suffix embeddings vs `1.59 GB Qwen3.5-0.8B` distilled TE!
Gate: damaged OCR drop < 0.50 pp -> unlocks SINGLE-24GB-CARD zero-swap full-chain serving!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

for p in (
    "/root/Test",
    "/root/bagel_exp/qimg21-pkgs",
    "/root/bagel_exp/ggl_exp/hsr50_e2e_qwen256",
    "/root/bagel_exp/hsr50_bf16_1224/code",
):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoTokenizer

import run_qwen256_eval as rq
from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import composite_outputs
from benchmarks.stele_joint_eval.distill_qwen08b_te import CrossAttnBridge, inject_lora_lm

MODEL_DIR = Path("/root/models/Qwen-Image-2.1-Turbo")
TE_DIR = Path("/root/models/Qwen3-VL-NoViT")
STUDENT_DIR = Path("/root/models/Qwen3.5-0.8B")
CACHE_DIR = Path("/root/bagel_exp/qwen21_compress/cache_256_128k_bf16_p0")
DEFAULT_CKPT = Path("/root/bagel_exp/qwen21_compress/te_distill_08b_v2/best_08b_te.pt")
DEFAULT_LORA = Path("/root/bagel_exp/qwen21_compress/run_256_128k_bf16_r32/lora_epoch_04.safetensors")


@torch.no_grad()
def encode_08b_suffixes(prompts: list[str], ckpt_path: Path, device: torch.device, bs: int = 32):
    t0 = time.perf_counter()
    sp = torch.load(CACHE_DIR / "shared_prefix.pt", map_location="cpu", weights_only=False)
    # Match exact prefix_hs & ipm_prefix format expected by dit_denoise_all
    print(f"[0.8B-DropIn] shared_prefix keys: {list(sp.keys())}", flush=True)
    tail_str = sp["tail_str"]
    tok_t = AutoTokenizer.from_pretrained(str(TE_DIR))
    tok_s = AutoTokenizer.from_pretrained(str(STUDENT_DIR))
    pad_id_s = int(tok_s.pad_token_id or 0)

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    full_m = AutoModelForImageTextToText.from_pretrained(str(STUDENT_DIR), dtype=torch.bfloat16)
    lm = full_m.model.language_model
    del full_m
    inject_lora_lm(lm, r=32, alpha=32.0)
    lm_sd = sd.get("trainable_lm", sd["lora"])
    missing, unexpected = lm.load_state_dict(lm_sd, strict=False)
    print(f"[0.8B-DropIn] Loaded {len(lm_sd)} lm params (unexpected={len(unexpected)}, base_frozen={len(missing)})", flush=True)
    lm = lm.to(device).eval()

    bridge = CrossAttnBridge(d_in=1024, d_out=4096, max_len=256, n_layers=2).to(device=device, dtype=torch.bfloat16)
    bridge.load_state_dict(sd["bridge"], strict=True)
    bridge = bridge.eval()
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    s_ids_all = [tok_s.encode(p + tail_str, add_special_tokens=False) for p in prompts]
    t_lens_all = [len(tok_t.encode(p + tail_str, add_special_tokens=False)) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(s_ids_all[i]))
    suf_hs_list = [None] * len(prompts)

    for st in range(0, len(order), bs):
        idxs = order[st : st + bs]
        sub_s = [s_ids_all[i] for i in idxs]
        sub_tl = [t_lens_all[i] for i in idxs]
        s_lens = [len(x) for x in sub_s]
        max_sl = max(s_lens)
        inp = torch.full((len(idxs), max_sl), pad_id_s, dtype=torch.long, device=device)
        am = torch.zeros((len(idxs), max_sl), dtype=torch.long, device=device)
        for k, x in enumerate(sub_s):
            inp[k, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            am[k, : len(x)] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_s = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
            pred, _ = bridge(h_s, s_lens, sub_tl)
        pred_cpu = pred.to(torch.bfloat16).cpu()
        for k, oi in enumerate(idxs):
            suf_hs_list[oi] = pred_cpu[k, : sub_tl[k]].contiguous()

    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    t_enc = time.perf_counter() - t1
    del lm, bridge
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Phase 1 0.8B-TE] {len(prompts)} prompts | load={t_load:.1f}s enc={t_enc:.2f}s peak={peak_gb:.2f}GB", flush=True)
    return suf_hs_list, {"te_load_s": round(t_load, 2), "te_enc_s": round(t_enc, 2), "peak_gb": round(peak_gb, 2)}


def run_eval_arm(tag, bundles, cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list, lora_path, out_root, device):
    out_dir = out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_all, t3 = rq.dit_denoise_all(
        cond_all, lh, lw, prefix_hs, ipm_prefix, suf_hs_list,
        MODEL_DIR, lora_path, 32.0, device, dit_bs=16, seed=42,
    )
    restored, t4 = rq.vae_decode_all(out_all, lh, lw, MODEL_DIR, device)
    del out_all
    torch.cuda.empty_cache()

    pos = 0
    for b in bundles:
        n = len(b["slots"])
        r_sub = restored[pos : pos + n]
        pos += n
        pdir = out_dir / "pages" / b["page_id"]
        pdir.mkdir(parents=True, exist_ok=True)
        out_box, out_nb = composite_outputs(b["raw_gray"], b["slots"], b["crops_info"], r_sub)
        Image.fromarray(out_box, mode="L").save(pdir / "box_blend.png")
        Image.fromarray(out_nb, mode="L").save(pdir / "nb_blend.png")

    sc = rq.score_pages(bundles, out_dir)
    (out_dir / "score.json").write_text(json.dumps(sc, indent=2, ensure_ascii=False), encoding="utf-8")
    o = sc["ocr"]
    print(
        f"=== [{tag}] damaged={o['damaged']['nb_blend_pct']:.2f}% "
        f"(L={o['light']['nb_blend_pct']:.2f}% M={o['medium']['nb_blend_pct']:.2f}% S={o['severe']['nb_blend_pct']:.2f}%) "
        f"| intact={o['intact']['nb_blend_pct']:.2f}% all={o['all']['nb_blend_pct']:.2f}% ===",
        flush=True,
    )
    return {"score": sc["ocr"], "dit": t3, "dec": t4}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pages", type=int, default=10)
    ap.add_argument("--arm", default="hsr_boxes")
    ap.add_argument("--matched-prompt", action="store_true", help="Rewrite prompts to exact training wording (`位于画面中央`) to isolate distillation quality from OOD template shift.")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--lora", type=Path, default=DEFAULT_LORA)
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/qwen21_compress/te08b_dropin_10p"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")  # pinned via CUDA_VISIBLE_DEVICES=1
    base_dir = Path("/root/bagel_exp/ggl_exp/hsr50_e2e_qwen256")
    pids = [r["page_id"] for r in json.loads((rq.HSR_ROOT / "inputs.json").read_text())][: args.n_pages]
    bundles = rq.load_bundles(args.arm, pids, base_dir)
    if args.matched_prompt:
        import re
        for b in bundles:
            b["prompts"] = [
                re.sub(r"位置在 \[\d+,\d+,\d+,\d+\]。", "位于画面中央。", p)
                for p in b["prompts"]
            ]
            # Also simplify descriptive appearance phrase to match `build_stele_prompt` default when present
            b["prompts"] = [
                p.replace("大片块状白斑覆盖（石材剥落缺损）", "局部缺损")
                 .replace("局部白斑覆盖", "局部缺损")
                 .replace("细微磨损或浅表裂纹", "局部缺损")
                for p in b["prompts"]
            ]
    prompts = [p for b in bundles for p in b["prompts"]]
    crops = [c for b in bundles for c in b["crop_paths"]]
    print(f"[DropIn Test] arm={args.arm} pages={len(pids)} total_slots={len(prompts)}", flush=True)

    # Encode shared VAE latents once
    cond_all, lh, lw, _ = rq.vae_encode_all(crops, MODEL_DIR, device)
    # 1. Teacher 15.1 GB NoViT (also produces exact prefix_hs & ipm_prefix!)
    prefix_hs, ipm_prefix, suf_teacher, t_no = rq.encode_novit_suffixes(prompts, TE_DIR, device)
    # 2. Student 1.59 GB Qwen3.5-0.8B TE
    suf_student, t_08 = encode_08b_suffixes(prompts, args.ckpt, device)

    # Cosine sanity check on actual HSR50 prompts
    import torch.nn.functional as F
    cos_list = [float(F.cosine_similarity(a.float(), b.float(), dim=-1).mean().item()) for a, b in zip(suf_teacher, suf_student)]
    print(f"[DropIn Test] Actual HSR50 prompt cos_mean={sum(cos_list)/len(cos_list):.5f} min={min(cos_list):.5f}", flush=True)

    res = {
        "n_pages": len(pids),
        "n_slots": len(prompts),
        "hsr_prompt_cos_mean": round(sum(cos_list) / len(cos_list), 5),
        "hsr_prompt_cos_min": round(min(cos_list), 5),
        "t_novit": t_no,
        "t_08b": t_08,
        "T0_NoViT_15GB": run_eval_arm("T0_NoViT_15GB", bundles, cond_all, lh, lw, prefix_hs, ipm_prefix, suf_teacher, args.lora, args.out_dir, device),
        "T1_Qwen08B_1p6GB": run_eval_arm("T1_Qwen08B_1p6GB", bundles, cond_all, lh, lw, prefix_hs, ipm_prefix, suf_student, args.lora, args.out_dir, device),
    }
    d0 = res["T0_NoViT_15GB"]["score"]["damaged"]["nb_blend_pct"]
    d1 = res["T1_Qwen08B_1p6GB"]["score"]["damaged"]["nb_blend_pct"]
    res["delta_damaged_pp"] = round(d1 - d0, 3)
    res["gate_pass_lt_0p5pp"] = (d1 - d0) > -0.50
    (args.out_dir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== DROP-IN VERDICT: T0={d0:.2f}% vs T1={d1:.2f}% (delta={d1-d0:+.2f} pp) | PASS(<0.5pp drop)={res['gate_pass_lt_0p5pp']} ===", flush=True)


if __name__ == "__main__":
    main()
