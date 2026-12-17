"""P1 AR-only LoRA and spatial MaskAdapter for UniHIR."""

import math
from pathlib import Path
from typing import Iterable

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

TARGET_GEN_MODULES = ("q_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen")


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, adapter_device: torch.device | None = None):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        device = adapter_device or base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora_a = self.lora_A if self.lora_A.device == x.device else self.lora_A.to(x.device)
        lora_b = self.lora_B if self.lora_B.device == x.device else self.lora_B.to(x.device)
        lora_out = F.linear(F.linear(x, lora_a), lora_b) * self.scaling
        return out + lora_out


class MaskAdapter(nn.Module):
    """Zero-initialized spatial mask embedding added to Flow latent tokens."""

    def __init__(self, hidden_size: int, bottleneck: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(1, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, hidden_size),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        return self.proj(mask)


def attach_p1_adapters(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    target_names: Iterable[str] = TARGET_GEN_MODULES,
    mask_adapter_only: bool = False,
) -> list[nn.Parameter]:
    """Freeze base model, optionally wrap GEN attention projections with LoRA, and attach MaskAdapter."""
    for param in model.parameters():
        param.requires_grad_(False)

    ref_param = next(model.vae2llm.parameters())
    if not mask_adapter_only:
        targets = set(target_names)
        replaced = 0
        for layer in model.language_model.model.layers:
            attn = layer.self_attn
            for name in targets:
                mod = getattr(attn, name, None)
                if isinstance(mod, nn.Linear):
                    setattr(attn, name, LoRALinear(mod, rank=rank, alpha=alpha, adapter_device=ref_param.device))
                    replaced += 1
        if replaced == 0:
            raise RuntimeError("No target GEN modules found to wrap with LoRA")

    model.mask_adapter = MaskAdapter(model.hidden_size).to(
        device=ref_param.device, dtype=ref_param.dtype
    )
    return trainable_parameters(model)


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def p1_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def save_p1_adapters(model: nn.Module, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(p1_state_dict(model), str(out))
    return out


def load_p1_adapters(model: nn.Module, path: str | Path, rank: int = 16, alpha: float = 32.0):
    if getattr(model, "mask_adapter", None) is None:
        attach_p1_adapters(model, rank=rank, alpha=alpha)
    weights = load_file(str(path))
    model_params = dict(model.named_parameters())
    loaded = 0
    for name, tensor in weights.items():
        if name not in model_params:
            raise KeyError(f"Adapter parameter {name!r} not found in model")
        with torch.no_grad():
            model_params[name].copy_(tensor.to(device=model_params[name].device, dtype=model_params[name].dtype))
        loaded += 1
    if loaded == 0:
        raise RuntimeError(f"No adapter weights loaded from {path}")
    return loaded
