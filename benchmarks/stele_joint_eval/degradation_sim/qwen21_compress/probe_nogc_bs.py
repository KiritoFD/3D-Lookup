"""Quick probe: pick the largest/fastest `gc=0 + block.compile` batch size dividing 32 under max VRAM."""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/root/bagel_exp/.cache/torch_inductor")
os.environ.setdefault("TRITON_CACHE_DIR", "/root/bagel_exp/.cache/triton")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

import torch
from diffusers import QwenImage21Transformer2DModel

from benchmarks.stele_joint_eval.degradation_sim.qwen21_compress.qwen21_256_train_novit import inject_bf16_lora
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import DEFAULT_LORA_SUFFIXES


def try_bs(size: int, bs: int, pad_suf_len: int, max_gb: float) -> tuple[bool, float, float]:
    lh = lw = size // 16
    n_tok = lh * lw
    img_tok_c = n_tok // 4
    pref_after_drop = 9 + img_tok_c  # 7 head tokens + <vs> + img_tok + <ve>
    pe_len = pref_after_drop + pad_suf_len
    device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        tr = QwenImage21Transformer2DModel.from_pretrained(
            "/root/models/Qwen-Image-2.1-Turbo", subfolder="transformer", dtype=torch.bfloat16
        )
        for p in tr.parameters():
            p.requires_grad_(False)
        inject_bf16_lora(tr, rank=32, alpha=32.0, suffixes=DEFAULT_LORA_SUFFIXES)
        tr.to(device)
        for blk in tr.transformer_blocks:
            blk.compile(dynamic=False)
        params = [p for p in tr.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=3e-5, fused=True)
        clat = torch.randn(bs, n_tok, 64, device=device, dtype=torch.bfloat16)
        tlat = torch.randn(bs, n_tok, 64, device=device, dtype=torch.bfloat16)
        pe = torch.randn(bs, pe_len, 4096, device=device, dtype=torch.bfloat16)
        pem = torch.ones(bs, pe_len, device=device, dtype=torch.bool)
        ipm = torch.zeros(bs, pe_len, device=device, dtype=torch.bool)
        ipm[:, 8 : 8 + img_tok_c] = True
        img_mask = torch.cat([ipm, ipm.new_ones(bs, img_tok_c)], dim=1)
        img_shapes = [[(1, lh, lw), (1, lh, lw)]] * bs
        sig = torch.full((bs,), 0.895, device=device, dtype=torch.bfloat16)
        noise = torch.randn_like(tlat)

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vp = tr(
                    hidden_states=torch.cat([clat, noise], dim=1), timestep=sig,
                    encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                    img_shapes=img_shapes, img_mask=img_mask, return_dict=False,
                )[0]
                loss = ((vp[:, -n_tok:].float() - tlat.float()) ** 2).mean()
            loss.backward()
            opt.step()

        step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        ips = (3 * bs) / max(1e-6, time.perf_counter() - t0)
        peak = torch.cuda.max_memory_allocated() / 1e9
        del tr, opt, params
        torch.cuda.empty_cache()
        return (peak <= max_gb), ips, peak
    except Exception:
        torch.cuda.empty_cache()
        return False, 0.0, 99.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--candidates", default="8,4,2")
    ap.add_argument("--pad-suf-len", type=int, default=176)
    ap.add_argument("--max-gb", type=float, default=22.5)
    args = ap.parse_args()
    for s in args.candidates.split(","):
        bs = int(s.strip())
        ok, ips, peak = try_bs(args.size, bs, args.pad_suf_len, args.max_gb)
        print(f"PROBE size={args.size} bs={bs} ok={ok} ips={ips:.2f} peak={peak:.2f}GB", file=sys.stderr, flush=True)
        if ok:
            print(bs)
            return
    print(1)


if __name__ == "__main__":
    main()
