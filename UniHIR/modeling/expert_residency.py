"""Expert-level weight residency for single-GPU UniHIR inference.

The MoT transformer has two experts per layer (understanding and generation)
with roughly equal BF16 size (~13 GB each for the 28-layer model).  Layer-level
CPU offload moves both experts on every forward, which dominates runtime.

This module instead keeps the expert needed by the current phase resident:

* ``und`` mode -- understanding experts (BF16), embedding and LM head on GPU;
  generation experts on CPU.  Used for text prompts, ViT prefill and
  autoregressive text decoding, during which ``*_moe_gen`` weights are never
  touched.
* ``gen`` mode -- generation experts (BF16) on GPU; understanding experts are
  present only as NF4-quantized linears.  In generation only the two text
  boundary tokens (start/end of image) flow through the understanding expert,
  while every image latent token uses the generation expert, so quantizing
  the understanding path trades a small amount of boundary-token accuracy for
  full residency of the generation path during flow sampling.

Original BF16 understanding linears stay on CPU as master weights and are
swapped back in for ``und`` mode; nothing in the checkpoint is modified.
Mode switches happen once per phase (prefill / decode / flow), never per
token or per sampling step.
"""

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

# NF4 codebook (Dettmers et al.), ascending normalized levels.
NF4_LEVELS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.0910500362519544,
    0.0,
    0.07958029955618634,
    0.16093020141124725,
    0.24611230175781299,
    0.33791524171829224,
    0.44070982933044434,
    0.53975232361895704,
    0.6339784953923133,
    1.0,
)

_UND_ATTENTION = {"q_proj", "k_proj", "v_proj", "o_proj"}
_UND_MLP = {"gate_proj", "up_proj", "down_proj"}
_ALWAYS_GPU = (
    "language_model.model.embed_tokens",
    "time_embedder",
    "vae2llm",
    "llm2vae",
    "latent_pos_embed",
)
_UND_ONLY_GPU = (
    "language_model.lm_head",
    "vit_model",
    "connector",
    "vit_pos_embed",
)


def _nf4_midpoints() -> torch.Tensor:
    levels = torch.tensor(NF4_LEVELS, dtype=torch.float32)
    return (levels[:-1] + levels[1:]) / 2.0


class QuantizedLinear4Bit(nn.Module):
    """Grouped NF4 linear layer with on-the-fly dequantization."""

    def __init__(
        self,
        packed_weight: torch.Tensor,
        scales: torch.Tensor,
        in_features: int,
        out_features: int,
        group_size: int,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if packed_weight.shape != (out_features, in_features // 2):
            raise ValueError(
                f"packed_weight shape {tuple(packed_weight.shape)} does not match "
                f"({out_features}, {in_features // 2})"
            )
        if in_features % group_size != 0:
            raise ValueError(f"in_features ({in_features}) must divide group_size ({group_size})")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("packed_weight", packed_weight.to(torch.uint8).contiguous())
        self.register_buffer("scales", scales.to(torch.bfloat16).contiguous())
        self.register_buffer("_levels", torch.tensor(NF4_LEVELS, dtype=torch.float32))
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().clone())

    @torch.no_grad()
    def dequantize_weight(self) -> torch.Tensor:
        out_features, in_features = self.out_features, self.in_features
        packed = self.packed_weight
        idx = torch.empty((out_features, in_features), dtype=torch.uint8, device=packed.device)
        idx[:, 0::2] = packed >> 4
        idx[:, 1::2] = packed & 0x0F
        values = self._levels[idx.long()]
        values = values.view(out_features, in_features // self.group_size, self.group_size)
        values = values * self.scales.float().unsqueeze(-1)
        return values.reshape(out_features, in_features).to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantize_weight().to(x.dtype)
        return F.linear(x, weight, self.bias)


@torch.no_grad()
def quantize_linear(linear: nn.Linear, group_size: int = 64, device=None) -> QuantizedLinear4Bit:
    """Quantize a BF16/FP32 linear weight into a grouped NF4 linear."""
    if not isinstance(linear, nn.Linear):
        raise TypeError(f"expected nn.Linear, got {type(linear).__name__}")
    out_features, in_features = linear.weight.shape
    if in_features % 2 != 0 or in_features % group_size != 0:
        raise ValueError(
            f"quantization requires in_features divisible by 2 and group_size; "
            f"got in_features={in_features}, group_size={group_size}"
        )
    dev = torch.device(device) if device is not None else linear.weight.device
    w = linear.weight.detach().to(dev, dtype=torch.float32)
    grouped = w.view(out_features, in_features // group_size, group_size)
    scales = grouped.abs().amax(dim=-1).clamp(min=1e-8)
    normalized = grouped / scales.unsqueeze(-1)
    midpoints = _nf4_midpoints().to(dev)
    idx = torch.bucketize(normalized, midpoints).to(torch.uint8)
    idx = idx.view(out_features, in_features)
    packed = (idx[:, 0::2] << 4) | idx[:, 1::2]
    bias = None
    if linear.bias is not None:
        bias = linear.bias.detach().to(dev)
    return QuantizedLinear4Bit(packed, scales, in_features, out_features, group_size, bias)


def _transfer_tensor(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Copy a weight tensor to ``device``.

    GPU->CPU copies go into *pinned* host memory: pageable D2H measured only
    ~1.2 GiB/s on the RTX 4090 host, while pinned destinations reach
    ~22 GiB/s (and pinned sources give the same speed back to the GPU), so
    evicted CPU weights are kept pinned for the next load.
    """
    if tensor.device == device:
        return tensor
    if device.type == "cpu":
        pinned = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
        pinned.copy_(tensor, non_blocking=False)
        return pinned
    return tensor.to(device, non_blocking=False)


def _move_module(module: nn.Module, device: torch.device) -> None:
    for submodule in module.modules():
        for param in submodule._parameters.values():
            if param is not None:
                param.data = _transfer_tensor(param.data, device)
        for buffer in submodule._buffers.values():
            if buffer is not None:
                buffer.data = _transfer_tensor(buffer.data, device)


def _module_bytes(module: nn.Module) -> int:
    total = 0
    for p in module.parameters(recurse=True):
        total += p.numel() * p.element_size()
    for b in module.buffers():
        total += b.numel() * b.element_size()
    return total


class ExpertResidencyManager:
    """Swap understanding/generation expert weights by inference phase."""

    def __init__(self, model: nn.Module, device="cuda:0", group_size: int = 64):
        self.model = model
        self.device = torch.device(device)
        self.group_size = group_size
        self.current_mode: Optional[str] = None

        named = dict(model.named_modules())
        # path -> (parent module, attribute name, bf16 linear, quantized linear)
        self._und_entries: List[Tuple[nn.Module, str, nn.Linear, QuantizedLinear4Bit]] = []
        self._gen_linears: List[nn.Linear] = []

        for path, module in named.items():
            if not isinstance(module, nn.Linear):
                continue
            parts = path.split(".")
            parent = named[".".join(parts[:-1])] if len(parts) > 1 else model
            attr = parts[-1]
            is_und = (len(parts) >= 2 and parts[-2] == "self_attn" and attr in _UND_ATTENTION) or (
                len(parts) >= 2 and parts[-2] == "mlp" and attr in _UND_MLP
            )
            is_gen = attr.endswith("_moe_gen") or (len(parts) >= 2 and parts[-2] == "mlp_moe_gen")
            if is_und:
                quantized = quantize_linear(module, group_size=group_size, device=self.device)
                self._und_entries.append((parent, attr, module, quantized))
            elif is_gen:
                self._gen_linears.append(module)

        if not self._und_entries:
            raise ValueError("no understanding-expert nn.Linear modules found in model")
        if not self._gen_linears:
            raise ValueError("no generation-expert nn.Linear modules found in model")

        self._und_only_gpu: List[nn.Module] = [named[p] for p in _UND_ONLY_GPU if p in named]

        # Shared modules (RMSNorms, q/k norms, rotary buffers, embedding and
        # the small gen-side projections) hold direct parameters/buffers and
        # are used by both experts, so they stay resident in both modes.
        # Expert linears and the und-only subtrees are handled separately.
        expert_ids = {id(m) for _, _, bf16, quant in self._und_entries for m in (bf16, quant)}
        expert_ids.update(id(m) for m in self._gen_linears)
        und_only_ids = set()
        for root_path in _UND_ONLY_GPU:
            for path, module in named.items():
                if path == root_path or path.startswith(root_path + "."):
                    und_only_ids.add(id(module))
        self._always_gpu: List[nn.Module] = []
        seen_always = set()
        for module in [named[p] for p in _ALWAYS_GPU if p in named]:
            if id(module) not in seen_always:
                self._always_gpu.append(module)
                seen_always.add(id(module))
        for module in named.values():
            if id(module) in expert_ids or id(module) in und_only_ids or id(module) in seen_always:
                continue
            has_direct = any(p is not None for p in module._parameters.values()) or any(
                b is not None for b in module._buffers.values()
            )
            if has_direct:
                self._always_gpu.append(module)
                seen_always.add(id(module))

    # -- residency control -------------------------------------------------
    def set_mode(self, mode: str) -> None:
        if mode not in ("und", "gen", "off"):
            raise ValueError(f"mode must be 'und', 'gen' or 'off', got {mode!r}")
        if mode == self.current_mode:
            return
        cpu = torch.device("cpu")
        if mode == "off":
            # Pure VAE encode/decode phases: no transformer weights resident.
            for _, _, bf16_linear, quantized in self._und_entries:
                _move_module(bf16_linear, cpu)
                _move_module(quantized, cpu)
            for linear in self._gen_linears:
                _move_module(linear, cpu)
            for module in self._und_only_gpu:
                _move_module(module, cpu)
            for module in self._always_gpu:
                _move_module(module, cpu)
            self.current_mode = mode
            return
        # Two passes: evict the outgoing group entirely before loading the
        # incoming one, so peak VRAM never holds both expert copies at once.
        if mode == "und":
            for linear in self._gen_linears:
                _move_module(linear, cpu)
            for _, _, _, quantized in self._und_entries:
                _move_module(quantized, cpu)
            for parent, attr, bf16_linear, _ in self._und_entries:
                setattr(parent, attr, bf16_linear)
                _move_module(bf16_linear, self.device)
            for module in self._und_only_gpu:
                _move_module(module, self.device)
        else:  # gen
            for module in self._und_only_gpu:
                _move_module(module, cpu)
            for _, _, bf16_linear, _ in self._und_entries:
                _move_module(bf16_linear, cpu)
            for parent, attr, _, quantized in self._und_entries:
                setattr(parent, attr, quantized)
                _move_module(quantized, self.device)
            for linear in self._gen_linears:
                _move_module(linear, self.device)
        for module in self._always_gpu:
            _move_module(module, self.device)
        self.current_mode = mode

    # -- reporting ---------------------------------------------------------
    def residency_report(self) -> Dict[str, float]:
        """Estimated resident bytes (GiB) of each group in the current mode."""
        und_bf16 = sum(_module_bytes(b) for _, _, b, _ in self._und_entries)
        und_quant = sum(_module_bytes(q) for _, _, _, q in self._und_entries)
        gen = sum(_module_bytes(m) for m in self._gen_linears)
        always = sum(_module_bytes(m) for m in self._always_gpu)
        und_only = sum(_module_bytes(m) for m in self._und_only_gpu)
        gib = 1 << 30
        if self.current_mode == "gen":
            gpu_total = und_quant + gen + always
        elif self.current_mode == "und":
            gpu_total = und_bf16 + gen * 0 + always + und_only
        else:
            gpu_total = 0
        return {
            "und_bf16_gib": und_bf16 / gib,
            "und_nf4_gib": und_quant / gib,
            "gen_bf16_gib": gen / gib,
            "always_gpu_gib": always / gib,
            "und_only_gib": und_only / gib,
            "resident_weights_gib": gpu_total / gib,
        }
