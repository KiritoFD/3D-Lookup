"""Trainer for Qwen-Image-2.1-Turbo 256x256 LoRA (128K data) with:
  - Standalone visionless Qwen3-VL-NoViT TE (online, zero ViT, zero DeepStack, zero lm_head!)
  - Compact ~28-token prompt retaining char + bbox + polarity ("黑底白字拓片") + tier
  - Compact ~6.8 GB VAE-only cache (zero disk write stall!)
  - Pure BF16 DiT (faster than W8A16 at batch>=16!) or optional INT8, Rank-32 attn-only LoRA
  - Exact Turbo 8-step `sample_sigmas` schedule + sharpness-preserving x0 L1 + intact weight
  - Full checkpoint/resume support + fixed visual poster eval (6 real heavy + 6 syn val)!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Transformer2DModel
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_cache_v3 import QInt8Linear
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_train_v3 import (
    FULL_LORA_SUFFIXES,
    load_turbo_sigmas,
    sample_turbo_sigma,
)
from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import (
    DEFAULT_LORA_SUFFIXES,
    save_lora_safetensors,
)

TIER_SHORT = {"none": "完好", "light": "轻损", "medium": "中损", "severe": "重损"}
PREFIX_IDS_CACHE: dict[str, list[int]] = {}


def build_compact_prompt(item: dict, unknown_prob: float = 0.0) -> str:
    ch = item.get("character", "")
    tier = item.get("damage_bin", "medium")
    if unknown_prob > 0 and random.random() < unknown_prob:
        ch = "？"
    if tier == "none" or item.get("damage_group") == "intact":
        return f"黑底白字拓片完好保持「{ch}」。"
    res = float(item.get("resolution", 256))
    bb = item.get("bbox") or []
    if len(bb) == 4:
        b1000 = [int(round(max(0.0, min(res, float(v))) / max(1.0, res) * 1000.0)) for v in bb]
        loc = f"[{b1000[0]},{b1000[1]},{b1000[2]},{b1000[3]}]"
    else:
        loc = "[200,200,800,800]"
    return f"黑底白字拓片修复「{ch}」，位置{loc}，{TIER_SHORT.get(tier, '中损')}。"


class VisionlessTE:
    """Fast standalone wrapper around `/root/models/Qwen3-VL-NoViT` (zero ViT, zero DeepStack)."""

    def __init__(self, te_dir: str, device: torch.device, img_tok_count: int = 64, use_int8: bool = True):
        p = Path(te_dir)
        meta = json.loads((p / "config_novit.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.device = device
        self.img_tok_id = int(meta["image_token_id"])
        self.vs_id = int(meta["vision_start_token_id"])
        self.ve_id = int(meta["vision_end_token_id"])
        self.drop_idx = int(meta["drop_idx"])
        self.img_tok_count = int(img_tok_count)

        tcfg = Qwen3VLTextConfig(**meta["text_config"])
        self.lm = Qwen3VLTextModel(tcfg).to(dtype=torch.bfloat16)
        self.lm.load_state_dict(load_file(str(p / "model_novit.safetensors")), strict=True)
        if use_int8:
            self._quantize_llm()
        self.lm.to(device).eval()
        for par in self.lm.parameters():
            par.requires_grad_(False)

        self.tok = AutoTokenizer.from_pretrained(str(p))
        self.pad_id = int(self.tok.pad_token_id or 151643)

        # Match Qwen-Image-2.1 `prompt_template_ti2i` prefix exactly up to image span!
        # `<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n<image1><|vision_start|><|image_pad|>*N<|vision_end|>{prompt}<|im_end|>\n<|im_start|>assistant\n`
        # Note: drop_idx=64 trims system prompt cleanly while keeping image_pad_mask IDENTICAL across batch!
        tpl_head = (
            "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), "
            "then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's "
            "requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n"
            "<|im_start|>user\n"
        )
        self.head_ids = self.tok.encode(tpl_head, add_special_tokens=False)
        self.tail_ids = self.tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        # Ensure exact image span starts right at index len(head_ids) + 1 (fixed across ALL samples!)
        self.img_span = [self.vs_id] + [self.img_tok_id] * self.img_tok_count + [self.ve_id]

    def _quantize_llm(self) -> int:
        n = 0
        for name, child in list(self.lm.named_modules()):
            if not isinstance(child, nn.Linear) or child.weight.numel() < 65536:
                continue
            if "layers." not in name:
                continue
            parts = name.split(".")
            par = self.lm
            for pt in parts[:-1]:
                par = getattr(par, pt)
            setattr(par, parts[-1], QInt8Linear(child))
            n += 1
        return n

    @torch.no_grad()
    def encode(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(pe [B, L, 4096], pem [B, L], ipm [B, L])` with IDENTICAL `ipm` layout across batch."""
        seqs = [self.head_ids + self.img_span + self.tok.encode(pr, add_special_tokens=False) + self.tail_ids for pr in prompts]
        max_l = max(len(s) for s in seqs)
        B = len(seqs)
        # RIGHT-pad so drop_idx and image_pad span are strictly aligned at identical positions!
        ids = torch.full((B, max_l), self.pad_id, dtype=torch.long, device=self.device)
        msk = torch.zeros((B, max_l), dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            msk[i, : len(s)] = 1

        embeds = self.lm.embed_tokens(ids)
        embeds = embeds.masked_fill((ids == self.img_tok_id).unsqueeze(-1), 0.0)
        hd = self.lm.norm.register_forward_hook(lambda _m, a, _o: a[0])
        try:
            hs = self.lm(inputs_embeds=embeds, attention_mask=msk, use_cache=False, output_hidden_states=True).hidden_states[-1]
        finally:
            hd.remove()

        d0 = min(self.drop_idx, max_l - 1)
        pe = hs[:, d0:].to(torch.bfloat16)
        pem = msk[:, d0:].to(torch.bool)
        ipm = (ids[:, d0:] == self.img_tok_id)
        if B > 1 and not torch.equal(ipm, ipm[0:1].expand_as(ipm)):
            raise RuntimeError("image_pad_mask misaligned across batch!")
        return pe, pem, ipm


class BF16LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scaling = float(alpha) / float(rank)
        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        return out + F.linear(F.linear(x, a), b) * self.scaling


def inject_bf16_lora(model: nn.Module, rank: int, alpha: float, suffixes: tuple[str, ...]) -> list[str]:
    names = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if not any(name.endswith(s) for s in suffixes):
            continue
        parts = name.split(".")
        par = model
        for pt in parts[:-1]:
            par = getattr(par, pt)
        setattr(par, parts[-1], BF16LoRALinear(mod, rank, alpha))
        names.append(name)
    return names


def save_bf16_lora(model: nn.Module, path: Path, meta: dict):
    from safetensors.torch import save_file
    sd = {}
    for name, mod in model.named_modules():
        if isinstance(mod, BF16LoRALinear):
            sd[f"{name}.lora_A.weight"] = mod.lora_A.detach().cpu().to(torch.bfloat16)
            sd[f"{name}.lora_B.weight"] = mod.lora_B.detach().cpu().to(torch.bfloat16)
    save_file(sd, str(path), metadata={k: str(v) for k, v in meta.items()})


def load_lora_into_bf16(model: nn.Module, lora_path: str, src_alpha: float = 16.0, dst_alpha: float = 32.0):
    sd = load_file(lora_path)
    loaded = 0
    for name, mod in model.named_modules():
        if isinstance(mod, BF16LoRALinear):
            ka = f"{name}.lora_A.weight"
            kb = f"{name}.lora_B.weight"
            if ka not in sd:
                ka = f"{name}.lora_A"
                kb = f"{name}.lora_B"
            if ka in sd and kb in sd:
                A = sd[ka].float()
                B = sd[kb].float()
                r_src = A.shape[0]
                r_dst = mod.lora_A.shape[0]
                if r_src == r_dst:
                    mod.lora_A.data.copy_(A.to(mod.lora_A.device))
                    mod.lora_B.data.copy_(B.to(mod.lora_B.device))
                elif r_src < r_dst:
                    mod.lora_A.data[:r_src].copy_(A.to(mod.lora_A.device))
                    mod.lora_B.data[:, :r_src].copy_(B.to(mod.lora_B.device))
                    # Scale B so effective delta matches src_alpha/r_src
                    sc_fix = (src_alpha / r_src) / (dst_alpha / r_dst)
                    mod.lora_B.data[:, :r_src].mul_(sc_fix)
                loaded += 1
    return loaded


class VaeStreamer:
    def __init__(self, shard_paths: list[str], seed: int = 42, prefetch: int = 2):
        self.shard_paths = list(shard_paths)
        self.rng = random.Random(seed)
        self.order: list[str] = []
        self.idx = 0
        self.pool: list[dict] = []
        self.prefetch = prefetch

    def state_dict(self):
        return {"order": list(self.order), "idx": int(self.idx), "rng": self.rng.getstate()}

    def load_state_dict(self, sd):
        self.order = list(sd.get("order", []))
        self.idx = int(sd.get("idx", 0))
        if "rng" in sd:
            self.rng.setstate(sd["rng"])
        self.pool = []

    def _refill(self):
        if self.idx >= len(self.order):
            self.order = list(self.shard_paths)
            self.rng.shuffle(self.order)
            self.idx = 0
        take = self.order[self.idx : self.idx + self.prefetch]
        self.idx += len(take)
        new = []
        for p in take:
            new.extend(torch.load(p, map_location="cpu", weights_only=False))
        self.rng.shuffle(new)
        self.pool.extend(new)

    def next_batch(self, bs: int) -> list[dict]:
        while len(self.pool) < bs:
            self._refill()
        b = self.pool[:bs]
        del self.pool[:bs]
        return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/models/Qwen-Image-2.1-Turbo")
    ap.add_argument("--te-novit-dir", default="/root/models/Qwen3-VL-NoViT")
    ap.add_argument("--cache-dir", default="/root/bagel_exp/qwen21_compress/vae_cache_256_128k")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-lora", default="/root/bagel_exp/qwen21_lora/run4_simkai_v3_512_r16/lora_step_00600.safetensors")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=6400)
    ap.add_argument("--total-steps", type=int, default=6400)
    ap.add_argument("--warmup-steps", type=int, default=120)
    ap.add_argument("--mask-weight", type=float, default=0.6)
    ap.add_argument("--x0-l1-weight", type=float, default=0.15)
    ap.add_argument("--intact-weight", type=float, default=1.5)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--save-every", type=int, default=800)
    ap.add_argument("--no-gc", action="store_true")
    ap.add_argument("--te-int8", action="store_true", help="Quantize frozen NoViT TE to INT8 only when co-resident on 24GB GPU")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    turbo_sigmas = load_turbo_sigmas(args.model_dir)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "turbo_sigmas": turbo_sigmas}, indent=2), encoding="utf-8")

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    manifest = json.loads((Path(args.cache_dir) / "manifest.json").read_text(encoding="utf-8"))
    size = int(manifest["size"])
    lh = lw = size // 16
    n_tok = lh * lw
    img_tok_c = n_tok // 4
    print(f"Cache: n_train={manifest['n_train']} n_val={manifest['n_val']} size={size} ({lh}x{lw}={n_tok} tok, img_tok={img_tok_c})", flush=True)

    # Load standalone visionless TE (zero ViT, zero DeepStack, zero lm_head!)
    t0 = time.perf_counter()
    te = VisionlessTE(args.te_novit_dir, device=device, img_tok_count=img_tok_c, use_int8=args.te_int8)
    print(f"Loaded Qwen3-VL-NoViT ({'INT8' if args.te_int8 else 'BF16'}) in {time.perf_counter()-t0:.2f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # Load BF16 DiT + inject LoRA
    t1 = time.perf_counter()
    tr = QwenImage21Transformer2DModel.from_pretrained(args.model_dir, subfolder="transformer", dtype=torch.bfloat16)
    for par in tr.parameters():
        par.requires_grad_(False)
    lora_names = inject_bf16_lora(tr, rank=args.rank, alpha=args.alpha, suffixes=DEFAULT_LORA_SUFFIXES)
    if args.init_lora and not args.resume:
        n_ld = load_lora_into_bf16(tr, args.init_lora, src_alpha=16.0, dst_alpha=args.alpha)
        print(f"Initialized {n_ld}/{len(lora_names)} LoRA layers from {args.init_lora}", flush=True)
    tr.to(device)
    if (not args.no_gc) and hasattr(tr, "enable_gradient_checkpointing"):
        tr.enable_gradient_checkpointing()
    lora_params = [p for p in tr.parameters() if p.requires_grad]
    print(f"DiT BF16 + LoRA ({len(lora_names)} layers, r={args.rank}, trainable={sum(p.numel() for p in lora_params)/1e6:.2f}M, gc={not args.no_gc}) VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB ({time.time()-t1:.1f}s)", flush=True)

    # Pre-encode fixed val set once!
    val_items = []
    for p in manifest["val_shards"]:
        val_items.extend(torch.load(p, map_location="cpu", weights_only=False))
    val_pe = []
    for i in range(0, len(val_items), 16):
        sub = val_items[i : i + 16]
        prompts = [build_compact_prompt(it) for it in sub]
        pe, pem, ipm = te.encode(prompts)
        val_pe.append((sub, pe.cpu(), pem.cpu(), ipm.cpu()))
    print(f"Pre-encoded {len(val_items)} val prompts (ex={build_compact_prompt(val_items[0])!r}, seq={val_pe[0][1].shape[1]})", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01, fused=True)
    sched_steps = max(args.max_steps, args.total_steps)
    def lr_mult(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        p = float(s - args.warmup_steps) / float(max(1, sched_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))
    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)

    streamer = VaeStreamer(manifest["train_shards"], seed=args.seed)
    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        for name, mod in tr.named_modules():
            if isinstance(mod, BF16LoRALinear):
                mod.lora_A.data.copy_(ck["lora"][f"{name}.A"].to(device))
                mod.lora_B.data.copy_(ck["lora"][f"{name}.B"].to(device))
        opt.load_state_dict(ck["opt"])
        streamer.load_state_dict(ck["streamer"])
        start_step = int(ck["step"])
        lr_sched.last_epoch = start_step
        print(f"RESUMED from {args.resume} at step={start_step}", flush=True)

    val_sigmas = [0.978, 0.895, 0.705, 0.415]
    @torch.no_grad()
    def eval_val():
        tr.eval()
        fms, x0s = [], []
        gen = torch.Generator(device=device).manual_seed(42)
        for sub, pe_c, pem_c, ipm_c in val_pe:
            B = len(sub)
            clat = torch.stack([it["cond_lat"] for it in sub]).to(device, dtype=torch.bfloat16)
            tlat = torch.stack([it["tgt_lat"] for it in sub]).to(device, dtype=torch.bfloat16)
            pe = pe_c.to(device); pem = pem_c.to(device); ipm = ipm_c.to(device)
            img_shapes = [[(1, lh, lw), (1, lh, lw)]] * B
            img_mask = torch.cat([ipm, ipm.new_ones(B, img_tok_c)], dim=1)
            for s in val_sigmas:
                noise = torch.randn(tlat.shape, generator=gen, device=device, dtype=torch.float32)
                sig = torch.full((B,), s, device=device, dtype=torch.bfloat16)
                zt = ((1.0 - s) * tlat.float() + s * noise).to(torch.bfloat16)
                v_tgt = noise - tlat.float()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vp = tr(hidden_states=torch.cat([clat, zt], dim=1), timestep=sig,
                            encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                            img_shapes=img_shapes, img_mask=img_mask, return_dict=False)[0]
                vp_t = vp[:, -n_tok:].float()
                fms.append(float(((vp_t - v_tgt) ** 2).mean().item()))
                x0s.append(float(((zt.float() - s * vp_t) - tlat.float()).abs().mean().item()))
        tr.train()
        return round(float(np.mean(fms)), 5), round(float(np.mean(x0s)), 5)

    log_f = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    if start_step == 0:
        v0, x0 = eval_val()
        print(f"EVAL step=0 val_fm_mse={v0:.5f} val_x0_l1={x0:.5f}", flush=True)
        log_f.write(json.dumps({"eval_step": 0, "val_fm_mse": v0, "val_x0_l1": x0}) + "\n"); log_f.flush()

    tr.train()
    opt.zero_grad(set_to_none=True)
    step = start_step
    micro = 0
    loss_acc = fm_acc = x0_acc = 0.0
    t_start = time.time()

    while step < args.max_steps:
        items = streamer.next_batch(args.batch_size)
        B = len(items)
        prompts = [build_compact_prompt(it, unknown_prob=0.05) for it in items]
        pe, pem, ipm = te.encode(prompts)
        clat = torch.stack([it["cond_lat"] for it in items]).to(device, dtype=torch.bfloat16)
        tlat = torch.stack([it["tgt_lat"] for it in items]).to(device, dtype=torch.bfloat16)
        mlat = torch.stack([it["mask_lat"] for it in items]).unsqueeze(-1).to(device, dtype=torch.float32)
        is_intact = torch.tensor([1.0 if it.get("damage_bin") == "none" else 0.0 for it in items], device=device, dtype=torch.float32).view(B, 1, 1)
        img_shapes = [[(1, lh, lw), (1, lh, lw)]] * B
        img_mask = torch.cat([ipm, ipm.new_ones(B, img_tok_c)], dim=1)

        u = sample_turbo_sigma(B, turbo_sigmas, device)
        sig = u.to(torch.bfloat16)
        s_bc = u.view(B, 1, 1)
        noise = torch.randn(tlat.shape, device=device, dtype=torch.float32)
        zt_f = (1.0 - s_bc) * tlat.float() + s_bc * noise
        zt = zt_f.to(torch.bfloat16)
        v_tgt = noise - tlat.float()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            vp = tr(hidden_states=torch.cat([clat, zt], dim=1), timestep=sig,
                    encoder_hidden_states=pe, encoder_hidden_states_mask=pem,
                    img_shapes=img_shapes, img_mask=img_mask, return_dict=False)[0]
            vp_t = vp[:, -n_tok:].float()
            fm_err = (vp_t - v_tgt) ** 2
            w = is_intact * args.intact_weight + (1.0 - is_intact) * (1.0 + args.mask_weight * mlat)
            loss_fm = (fm_err * w).mean()
            x0_hat = zt_f - s_bc * vp_t
            loss_x0 = ((x0_hat - tlat.float()).abs() * ((1.0 - s_bc).clamp(min=0.05) * w)).mean()
            loss = (loss_fm + args.x0_l1_weight * loss_x0) / args.grad_accum

        loss.backward()
        loss_acc += float(loss.item() * args.grad_accum)
        fm_acc += float(fm_err.mean().item())
        x0_acc += float((x0_hat - tlat.float()).abs().mean().item())
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            lr_sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0 or step == start_step + 1:
                el = time.time() - t_start
                denom = args.log_every * args.grad_accum if step > start_step + 1 else args.grad_accum
                sps = (step - start_step) / max(1e-6, el)
                eff_bs = args.batch_size * args.grad_accum
                eta_m = (args.max_steps - step) / max(1e-6, sps) / 60.0
                rec = {
                    "step": step, "imgs": step * eff_bs,
                    "loss": round(loss_acc / denom, 5),
                    "fm_mse": round(fm_acc / denom, 5),
                    "x0_l1": round(x0_acc / denom, 5),
                    "lr": round(opt.param_groups[0]["lr"], 7),
                    "imgs_per_s": round(sps * eff_bs, 2),
                    "eta_min": round(eta_m, 1),
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
                }
                print(json.dumps(rec), flush=True)
                log_f.write(json.dumps(rec) + "\n"); log_f.flush()
                loss_acc = fm_acc = x0_acc = 0.0

            if step % args.eval_every == 0 or step == args.max_steps:
                vl, xl = eval_val()
                print(f"EVAL step={step} val_fm_mse={vl:.5f} val_x0_l1={xl:.5f}", flush=True)
                log_f.write(json.dumps({"eval_step": step, "val_fm_mse": vl, "val_x0_l1": xl}) + "\n"); log_f.flush()

            if step % args.save_every == 0 or step == args.max_steps:
                lp = out_dir / f"lora_step_{step:05d}.safetensors"
                save_bf16_lora(tr, lp, meta={"step": step, "rank": args.rank, "alpha": args.alpha, "size": size, "te": "Qwen3-VL-NoViT", "prompt": "compact"})
                lora_sd = {}
                for name, mod in tr.named_modules():
                    if isinstance(mod, BF16LoRALinear):
                        lora_sd[f"{name}.A"] = mod.lora_A.detach().cpu()
                        lora_sd[f"{name}.B"] = mod.lora_B.detach().cpu()
                torch.save({"step": step, "lora": lora_sd, "opt": opt.state_dict(), "streamer": streamer.state_dict()}, out_dir / "state_latest.pt")
                print(f"SAVED {lp}", flush=True)

    log_f.close()
    print(f"DONE [Qwen21 256x256 128K NoViT] {step} steps in {(time.time()-t_start)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
