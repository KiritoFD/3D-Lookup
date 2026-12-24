"""P1c: (A) Max-batch throughput sweep on 256 / 192 / 128 (INT8 vs pure BF16 + short prompt),
     (B) Prompt compression ablation at 512x512 (P0_full -> P4_bare + counterfactual).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
from diffusers import (
    AutoencoderKLQwenImage21,
    FlowMatchEulerDiscreteScheduler,
    QwenImage21Pipeline,
    QwenImage21Transformer2DModel,
)
from PIL import Image

from benchmarks.stele_joint_eval.degradation_sim.qwen21_compress.p1_track_r1_v1 import (
    _decode_lats,
    _load_test_cases,
    _make_crop_and_prompt,
    _psnr_l1,
    _run_dit_batch,
    _save_grid,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_cache_v3 import (
    encode_vae_batch,
    encode_vl_batch,
    quantize_qwen3vl_llm,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
    apply_lora_to_bf16_transformer,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_pipeline_restore import (
    maybe_quantize_transformer_int8,
)


def _build_prompt_variants(case: dict, cond_size: int) -> dict[str, str]:
    ch = case["char"]
    # Reuse exact baseline prompt for P0_full
    _, p0 = _make_crop_and_prompt(case, cond_size)
    # Extract exact [x1,y1,x2,y2] clause from P0 so P1/P2 share identical coords
    loc = ""
    if "位置在 [" in p0:
        i0 = p0.index("[")
        i1 = p0.index("]", i0) + 1
        loc = p0[i0:i1]
    tier = case.get("damage_bin") if case["kind"] == "real" else case["meta"].get("damage_bin", "medium")
    tier_zh = {"none": "完好", "light": "轻损", "medium": "中损", "severe": "重损"}.get(tier, "中损")
    return {
        "P0_full": p0,
        "P1_mid": f"修复残损碑刻汉字「{ch}」，位置{loc}，{tier_zh}。" if loc else f"修复残损碑刻汉字「{ch}」，{tier_zh}。",
        "P2_char_loc": f"修复汉字「{ch}」，位置{loc}。" if loc else f"修复汉字「{ch}」。",
        "P3_char_only": f"修复汉字「{ch}」。",
        "P4_bare": f"「{ch}」",
    }


def _bench_maxbatch(tr, label: str, seq_txt: int, device: torch.device, batch_list=(16, 32, 64, 96, 128)):
    print(f"\n--- MAX-BATCH SWEEP: {label} (seq_txt={seq_txt}) ---", flush=True)
    rows = []
    for res, lh in ((256, 16), (192, 12), (128, 8)):
        n_tok = lh * lh
        img_shapes = [[(1, lh, lh), (1, lh, lh)]]
        # Note: img_mask must satisfy img_tok == n_tok // 4 per image
        img_tok_c = n_tok // 4
        seq = seq_txt + img_tok_c
        best = None
        for bs in batch_list:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                in_lat = torch.randn(bs, n_tok, 64, device=device, dtype=torch.bfloat16)
                lat = torch.randn(bs, n_tok, 64, device=device, dtype=torch.bfloat16)
                pe = torch.randn(bs, seq, 4096, device=device, dtype=torch.bfloat16)
                pem = torch.ones(bs, seq, device=device, dtype=torch.bool)
                ipm = torch.zeros(bs, seq, device=device, dtype=torch.bool)
                ipm[:, :img_tok_c] = True
                img_mask = torch.cat([ipm, torch.ones(bs, img_tok_c, device=device, dtype=torch.bool)], dim=1)
                ts = torch.tensor([0.5] * bs, device=device, dtype=torch.bfloat16)
                with torch.no_grad():
                    for _ in range(2):
                        _ = tr(hidden_states=torch.cat([in_lat, lat], dim=1), timestep=ts,
                               encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                               img_shapes=img_shapes, img_mask=img_mask, return_dict=False)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(8):
                        _ = tr(hidden_states=torch.cat([in_lat, lat], dim=1), timestep=ts,
                               encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                               img_shapes=img_shapes, img_mask=img_mask, return_dict=False)
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                per = dt / bs
                pk = torch.cuda.max_memory_allocated(device) / 1e9
                rec = {"label": label, "res": res, "n_tok": n_tok, "seq_txt": seq_txt, "bs": bs,
                       "s_per_slot": round(per, 4), "est_117_s": round(per * 117.0, 1), "peak_gb": round(pk, 2)}
                rows.append(rec)
                if best is None or per < best["s_per_slot"]:
                    best = rec
                print(f"  {res}² bs={bs:3d} | {per:.4f}s/slot | 117={per*117:5.1f}s | peak={pk:5.2f}GB", flush=True)
                del in_lat, lat, pe, pem, ipm, img_mask
            except Exception as e:
                print(f"  {res}² bs={bs:3d} | OOM/FAIL ({type(e).__name__})", flush=True)
                break
        if best:
            print(f"  >> BEST {res}² ({label}, txt={seq_txt}): bs={best['bs']} -> {best['s_per_slot']:.4f}s/slot ({best['est_117_s']:.1f}s / 117 slots, {best['peak_gb']:.2f}GB)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--lora-path", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--image", default="/root/Test/UniHIR/examples/FS_12_159_2.jpg")
    ap.add_argument("--ledger", default="/root/bagel_exp/qwen21_lora/hybrid_v4_iter/hybrid_v4_pass1_ledger.json")
    ap.add_argument("--data-root", default="/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k")
    ap.add_argument("--out-dir", default="/root/bagel_exp/qwen21_compress/p1c_batch_prompt")
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    results = {"maxbatch": [], "prompt_512": {}}

    # === Part A1: Pure BF16 max-batch (zero dequant overhead!) ===
    print("=== PART A1: PURE BF16 DiT MAX-BATCH (no TE in VRAM) ===", flush=True)
    tr_bf = QwenImage21Transformer2DModel.from_pretrained(args.model_dir, subfolder="transformer", dtype=torch.bfloat16).to(device).eval()
    results["maxbatch"].extend(_bench_maxbatch(tr_bf, "BF16", seq_txt=134, device=device, batch_list=(16, 32, 64, 96, 128)))
    results["maxbatch"].extend(_bench_maxbatch(tr_bf, "BF16", seq_txt=25, device=device, batch_list=(32, 64, 128)))
    del tr_bf
    gc.collect()
    torch.cuda.empty_cache()

    # === Part A2: INT8 W8A16 max-batch ===
    print("\n=== PART A2: INT8 W8A16 DiT MAX-BATCH (no TE in VRAM) ===", flush=True)
    tr_q = QwenImage21Transformer2DModel.from_pretrained(args.model_dir, subfolder="transformer", dtype=torch.bfloat16)
    maybe_quantize_transformer_int8(tr_q, device)
    tr_q.to(device).eval()
    results["maxbatch"].extend(_bench_maxbatch(tr_q, "INT8_W8A16", seq_txt=134, device=device, batch_list=(16, 32, 64, 96, 128)))
    results["maxbatch"].extend(_bench_maxbatch(tr_q, "INT8_W8A16", seq_txt=25, device=device, batch_list=(32, 64, 128)))
    del tr_q
    gc.collect()
    torch.cuda.empty_cache()

    # === Part B: Prompt compression @ 512x512 ===
    print("\n=== PART B: PROMPT COMPRESSION @ 512x512 ===", flush=True)
    real_cases, syn_cases = _load_test_cases(args.image, args.ledger, args.data_root)
    all_cases = real_cases[:8] + syn_cases
    pairs_512 = [_make_crop_and_prompt(c, 512) for c in all_cases]
    imgs_512 = [p[0] for p in pairs_512]
    pvars_by_case = [_build_prompt_variants(c, 512) for c in all_cases]
    pnames = ["P0_full", "P1_mid", "P2_char_loc", "P3_char_only", "P4_bare"]

    pipe_enc = QwenImage21Pipeline.from_pretrained(args.model_dir, transformer=None, dtype=torch.bfloat16)
    pipe_enc.vae.to(device).eval()
    lats_512, _, _ = encode_vae_batch(pipe_enc, imgs_512, device, torch.bfloat16)
    cond_lats_512 = list(lats_512)
    pipe_enc.vae.to("cpu")
    torch.cuda.empty_cache()

    quantize_qwen3vl_llm(pipe_enc.text_encoder)
    pipe_enc.text_encoder.to(device).eval()
    vl_by_p = {}
    for pn in pnames:
        plist = [pv[pn] for pv in pvars_by_case]
        vls = []
        for i in range(0, len(plist), 2):
            vls.extend(encode_vl_batch(pipe_enc, plist[i : i + 2], imgs_512[i : i + 2], device))
        seq_len = int(vls[0][0].shape[0])
        img_tok = int(vls[0][1].sum().item())
        txt_tok = seq_len - img_tok
        vl_by_p[pn] = {"vls": vls, "seq_len": seq_len, "img_tok": img_tok, "txt_tok": txt_tok}
        print(f"  {pn:13s}: seq={seq_len:3d} (img={img_tok}, txt={txt_tok:3d}) | ex={plist[0]!r}", flush=True)

    # Counterfactual under P0_full, P2_char_loc, P4_bare on C22_R02 ('身' -> '身/華/空/眾')
    cf_chars = ["身", "華", "空", "眾"]
    cf_vl = {}
    for pn in ("P0_full", "P2_char_loc", "P4_bare"):
        base_p = pvars_by_case[0][pn]
        cp = [base_p.replace("「身」", f"「{ch}」") for ch in cf_chars]
        cf_vl[pn] = encode_vl_batch(pipe_enc, cp, [imgs_512[0]] * len(cf_chars), device)

    del pipe_enc
    gc.collect()
    torch.cuda.empty_cache()

    # Load BF16 transformer + run4 LoRA (fits easily in 24GB GPU 3 at bs=1!)
    tr = QwenImage21Transformer2DModel.from_pretrained(args.model_dir, subfolder="transformer", dtype=torch.bfloat16)
    apply_lora_to_bf16_transformer(tr, Path(args.lora_path), alpha=args.alpha, scale_mult=1.0)
    tr.to(device).eval()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model_dir, subfolder="scheduler")
    mi = json.loads((Path(args.model_dir) / "model_index.json").read_text(encoding="utf-8"))
    sigmas = list(mi.get("sample_sigmas") or [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568])

    out_lats = {}
    for pn in pnames:
        lats, tm = _run_dit_batch(tr, scheduler, sigmas, cond_lats_512, 32, 32, vl_by_p[pn]["vls"], 32, 32, device, seed=args.seed)
        out_lats[pn] = lats
        results["prompt_512"][pn] = {
            "seq_len": vl_by_p[pn]["seq_len"], "txt_tok": vl_by_p[pn]["txt_tok"],
            "img_tok": vl_by_p[pn]["img_tok"], "steady_s_per_slot": tm["steady_s_per_slot"],
            "est_117_s": tm["est_117_dit_s"], "example": pvars_by_case[0][pn],
        }
        print(f"  RUN {pn:13s}: txt_tok={vl_by_p[pn]['txt_tok']:3d} | {tm['steady_s_per_slot']:.3f}s/slot | est_117={tm['est_117_dit_s']:.1f}s", flush=True)

    cf_out = {}
    for pn in ("P0_full", "P2_char_loc", "P4_bare"):
        lats_cf, _ = _run_dit_batch(tr, scheduler, sigmas, [cond_lats_512[0]] * len(cf_chars), 32, 32, cf_vl[pn], 32, 32, device, seed=args.seed)
        cf_out[pn] = lats_cf

    del tr
    gc.collect()
    torch.cuda.empty_cache()

    vae = AutoencoderKLQwenImage21.from_pretrained(args.model_dir, subfolder="vae", dtype=torch.bfloat16).to(device).eval()
    p0_decs = _decode_lats(vae, out_lats["P0_full"], 32, 32, device)
    real_rows = [[_make_crop_and_prompt(all_cases[i], 256)[0].convert("L")] for i in range(8)]
    syn_rows = [[c["dam_im"].convert("L")] for c in syn_cases]
    syn_notes = [["input"] for _ in syn_cases]
    for pn in pnames:
        decs = p0_decs if pn == "P0_full" else _decode_lats(vae, out_lats[pn], 32, 32, device)
        for i in range(8):
            real_rows[i].append(decs[i])
        ps_list, l1_p0, rl1_p0 = [], [], []
        for i, c in enumerate(syn_cases):
            ps, _ = _psnr_l1(decs[8 + i], c["cln_im"], sz=256)
            _, d0 = _psnr_l1(decs[8 + i], p0_decs[8 + i], sz=256)
            ps_list.append(ps); l1_p0.append(d0)
            syn_rows[i].append(decs[8 + i])
            syn_notes[i].append(f"{ps:.2f}dB")
        for i in range(8):
            rl1_p0.append(_psnr_l1(decs[i], p0_decs[i], sz=256)[1])
        results["prompt_512"][pn]["syn_psnr_256"] = round(float(np.mean(ps_list)), 2)
        results["prompt_512"][pn]["syn_l1_vs_p0"] = round(float(np.mean(l1_p0)), 4)
        results["prompt_512"][pn]["real_l1_vs_p0"] = round(float(np.mean(rl1_p0)), 4)
    for i, c in enumerate(syn_cases):
        syn_rows[i].append(c["cln_im"].convert("L"))
        syn_notes[i].append("GT")

    cols_lbl = [f"{pn} ({vl_by_p[pn]['txt_tok']}t)" for pn in pnames]
    _save_grid(out_dir / "prompt_real_top8_512.jpg", [f"{c['id']}\n{c['char']}" for c in all_cases[:8]], ["RAW"] + cols_lbl, real_rows, None, tile=160, title="Prompt Compression @512x512 — Real FS_12_159_2 Top-8 (BF16, zero-shot)")
    _save_grid(out_dir / "prompt_syn_512.jpg", [f"{c['id']}\n{c['char']}{'' if c['seen'] else '*'}" for c in syn_cases], ["Damaged"] + cols_lbl + ["GT"], syn_rows, syn_notes, tile=160, title="Prompt Compression @512x512 — Synthetic Val (PSNR @256, BF16, zero-shot)")

    cf_rows = [_decode_lats(vae, cf_out[pn], 32, 32, device) for pn in ("P0_full", "P2_char_loc", "P4_bare")]
    _save_grid(out_dir / "prompt_counterfactual_C22_R02.jpg", ["P0_full", "P2_char_loc", "P4_bare"], [f"target={ch}" for ch in cf_chars], cf_rows, None, tile=170, title="Prompt Compression Counterfactual: C22_R02 ('身') -> 身/華/空/眾")

    (out_dir / "p1c_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== P1C_ALL_DONE ===", flush=True)
    print(json.dumps(results["prompt_512"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
