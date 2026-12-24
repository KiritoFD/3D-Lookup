"""Shared helpers for pure-BF16 InternVL-U LoRA fine-tuning.

Key architecture notes (verified on RTX 4090 24GB):
  - Total weights in pure BF16: ~8.62 GB (vlm 2.35B + gen_dec 1.81B + vae 0.13B).
  - Stage 2 LoRA training caches VLM+VAE outputs, so only `generation_decoder`
    (~3.62 GB BF16) stays on GPU -> pure BF16 needs only ~6-9 GB VRAM (NO INT8 needed!).
  - `to_q` and `add_q_proj` have out_features = 2 * inner_dim (3072 = [query, gate_score]).
  - LoRA targets BOTH image stream (`to_q/to_k/to_v/to_out.0`) AND text/VLM-cond stream
    (`add_q_proj/add_k_proj/add_v_proj/to_add_out`).
  - Flow-matching convention matches `DPMSolverMultistepScheduler` (`use_flow_sigmas=True`,
    `flow_shift=3.0`, `timestep = sigma * 1000.0`, `v_target = noise - x_0`).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

# Both image & text/VLM conditioning attention streams in InternVLUTransformerBlock
ATTN_LORA_SUFFIXES = (
    ".attn.to_q",
    ".attn.to_k",
    ".attn.to_v",
    ".attn.to_out.0",
    ".attn.add_q_proj",
    ".attn.add_k_proj",
    ".attn.add_v_proj",
    ".attn.to_add_out",
)
ATTN_MLP_LORA_SUFFIXES = ATTN_LORA_SUFFIXES + (
    ".img_mlp.net.0.proj",
    ".img_mlp.net.2",
    ".txt_mlp.net.0.proj",
    ".txt_mlp.net.2",
)


class BF16LoRALinear(nn.Module):
    """Frozen pure-BF16 Linear base weight + trainable BF16 LoRA (A, B)."""

    def __init__(
        self,
        linear: nn.Linear,
        rank: int = 32,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        w = linear.weight.detach()
        self.register_buffer("weight", w.to(torch.bfloat16))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.rank), dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute both base and LoRA in BF16 (weights stay FP32 for optimizer precision!).
        # Avoids saving giant FP32 activation tensors across 160+ LoRA layers when gc=False.
        dt = self.weight.dtype
        xd = x.to(dt)
        out = F.linear(xd, self.weight, self.bias)
        lx = self.dropout(xd)
        lora_out = F.linear(F.linear(lx, self.lora_A.to(dt)), self.lora_B.to(dt)) * self.scaling
        return (out + lora_out).to(dtype=x.dtype)


def _set_submodule(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def inject_bf16_lora(
    model: nn.Module,
    rank: int = 32,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_suffixes: Iterable[str] = ATTN_LORA_SUFFIXES,
) -> list[str]:
    """Freeze `model` in pure BF16 and attach FP32-master LoRA adapters."""
    for p in model.parameters():
        p.requires_grad_(False)
    suffixes = tuple(target_suffixes)
    lora_names: list[str] = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if any(name.endswith(suf) for suf in suffixes):
            _set_submodule(
                model,
                name,
                BF16LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout),
            )
            lora_names.append(name)
    return lora_names


def save_lora_safetensors(
    model: nn.Module, path: Path | str, meta: dict | None = None
) -> int:
    tensors = {}
    for name, mod in model.named_modules():
        if isinstance(mod, BF16LoRALinear):
            tensors[f"{name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.bfloat16).contiguous()
            tensors[f"{name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.bfloat16).contiguous()
    str_meta = {str(k): str(v) for k, v in (meta or {}).items()}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(p), metadata=str_meta)
    return len(tensors)


def apply_lora_to_bf16_model(
    model: nn.Module,
    lora_path: Path | str,
    alpha: float | None = None,
    scale_mult: float = 1.0,
) -> int:
    """Merge saved LoRA (A, B) directly into an unmodified BF16 module (zero runtime overhead)."""
    from safetensors import safe_open

    p = Path(lora_path)
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if alpha is None:
        alpha = float(meta.get("alpha", 32.0))
    sd = load_file(str(p), device="cpu")
    prefixes = sorted({k[: -len(".lora_A")] for k in sd.keys() if k.endswith(".lora_A")})
    applied = 0
    for pref in prefixes:
        mod = model.get_submodule(pref)
        A = sd[f"{pref}.lora_A"].float()
        B = sd[f"{pref}.lora_B"].float()
        rank = A.shape[0]
        delta = (B @ A) * (float(alpha) / float(rank)) * float(scale_mult)
        w = mod.weight.data
        mod.weight.data = (w.float() + delta.to(device=w.device, dtype=torch.float32)).to(
            dtype=w.dtype
        )
        applied += 1
    return applied


def sample_shifted_logit_normal_sigmas(
    batch_size: int,
    device: torch.device,
    flow_shift: float = 3.0,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    min_sigma: float = 0.02,
    max_sigma: float = 0.998,
) -> torch.Tensor:
    """Match InternVL-U's `weighting_scheme=logit_normal` + `flow_shift=3.0`."""
    u = torch.sigmoid(torch.randn(batch_size, device=device) * logit_std + logit_mean)
    s = (flow_shift * u) / (1.0 + (flow_shift - 1.0) * u)
    return s.clamp(min=min_sigma, max=max_sigma)


def enable_vlm_sdpa_if_needed(pipe) -> str:
    """Switch Qwen3-1.7B LLM backbone from `eager` fallback to PyTorch `sdpa` when flash_attn is absent."""
    llm_cfg = getattr(pipe.vlm.language_model, "config", None)
    cur = getattr(llm_cfg, "_attn_implementation", None)
    if cur == "eager":
        try:
            pipe.vlm.language_model.config._attn_implementation = "sdpa"
            for layer in getattr(pipe.vlm.language_model.model, "layers", []):
                if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "config"):
                    layer.self_attn.config._attn_implementation = "sdpa"
            return "sdpa"
        except Exception:
            return "eager"
    return str(cur)


def enable_fast_sdpa_for_decoder(decoder: nn.Module) -> int:
    """Patch `InternVLUDoubleStreamTorchAttnProcessor._torch_attention_forward_pad`
    so PyTorch 2.11 uses native FlashAttention SDP when mask is all-valid and a compact
    boolean mask otherwise (instead of allocating a huge float [B,1,Sq,Sk] matrix)."""
    import types

    def _fast_pad(self, query_states, key_states, value_states, attention_mask, query_length, dropout=0.0, training=False):
        q = query_states.transpose(1, 2)  # [B, H, Sq, D]
        k = key_states.transpose(1, 2)    # [B, H, Sk, D]
        v = value_states.transpose(1, 2)  # [B, H, Sk, D]
        attn_mask = None
        if attention_mask is not None:
            if attention_mask.shape[-1] != k.shape[-2]:
                attention_mask = attention_mask[:, -k.shape[-2]:]
            valid_k = attention_mask.to(torch.bool)
            if not bool(valid_k.all()):
                attn_mask = valid_k[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=dropout if training else 0.0,
            is_causal=self.is_causal,
        )
        return out.transpose(1, 2).contiguous()

    patched = 0
    seen = set()
    for block in getattr(decoder, "transformer_blocks", []):
        proc = getattr(getattr(block, "attn", None), "processor", None)
        if proc is None or not hasattr(proc, "_torch_attention_forward_pad"):
            continue
        if id(proc) not in seen:
            proc._torch_attention_forward_pad = types.MethodType(_fast_pad, proc)
            seen.add(id(proc))
        patched += 1
    return patched
