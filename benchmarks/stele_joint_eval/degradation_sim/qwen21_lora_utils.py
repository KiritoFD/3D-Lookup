"""Shared helpers for Qwen-Image-2.1-Turbo LoRA fine-tuning:
  1) Chinese restoration prompt builder (explicitly includes target character 「字」,
     damage appearance form, severity tier/ratio, bbox region, and optional 3D depth).
  2) Pure-PyTorch INT8 weight-only base + BF16 LoRA wrapper (zero peft/bitsandbytes deps).
     Shrinks the 14GB bf16 QwenImage21Transformer2DModel to ~7.2GB VRAM so LoRA training
     fits comfortably inside 16.8GB free VRAM on 4094 GPU 0.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

APP_ZH = {
    "block": "大片块状白斑覆盖",
    "granular": "颗粒状风化麻点",
    "linear": "裂纹状断裂",
    "faded": "笔画磨蚀变淡",
}
PHYS_ZH = {
    "rubbing_artifact": "拓印失墨白斑（石面完整）",
    "erosion": "浅层风化磨蚀",
    "spalling": "石材剥落缺损",
    "crack": "石碑裂隙",
    "granular_decay": "颗粒状崩解风化",
}
TIER_ZH = {
    "none": "完好无损",
    "light": "轻度损伤（约10%）",
    "medium": "中度损伤（约30%）",
    "severe": "重度损伤（约60%）",
}
DEFAULT_LORA_SUFFIXES = (".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0")


def build_stele_prompt(meta: dict, rng: random.Random | None = None, is_train: bool = False,
                       override: dict | None = None) -> str:
    """Explicitly inject target character 「字」, damage form, severity tier/ratio,
    location bbox, and optional 3D depth (dropped 35% of the time in train)."""
    char = meta.get("character", "")
    tier = meta.get("damage_bin", "none")
    app = list(meta.get("appearance_types_cond", meta.get("appearance_types", [])))
    phys = list(meta.get("physical_damage_types", meta.get("damage_types", [])))
    ratio = float(meta.get("severity", {}).get("effective_stroke_loss_ratio",
                  meta.get("severity", {}).get("affected_stroke_ratio", 0.0)))
    depth_lvl = meta.get("geometry", {}).get("depth_level", "unknown")
    r_d = float(meta.get("geometry", {}).get("residual_depth_ratio", 1.0))

    if override:
        char = override.get("character", char)
        tier = override.get("damage_bin", tier)
        if "appearance_types" in override:
            app = list(override["appearance_types"])
        if "physical_damage_types" in override:
            phys = list(override["physical_damage_types"])
        if "ratio" in override:
            ratio = float(override["ratio"])
        if "depth_level" in override:
            depth_lvl = override["depth_level"]
        if "residual_depth" in override:
            r_d = float(override["residual_depth"])

    if tier == "none" or meta.get("damage_group") == "intact":
        return f"这是一张完好的中国古代石碑拓片，目标汉字是「{char}」。保持黑底白字的拓片质感、笔画和周边文字完全不变。"

    res = float(meta.get("resolution", 256))
    bb = meta.get("layout", {}).get("target_bbox_xyxy_cond") or meta.get("layout", {}).get("target_bbox_xyxy")
    if bb and len(bb) == 4:
        b1000 = [int(round(max(0.0, min(res, float(v))) / max(1.0, res) * 1000.0)) for v in bb]
        loc_clause = f"位置在 [{b1000[0]},{b1000[1]},{b1000[2]},{b1000[3]}]"
    else:
        loc_clause = "位于画面中央"

    app_desc = "、".join(APP_ZH[a] for a in app if a in APP_ZH) or "局部缺损"
    use_phys = (not is_train) or (rng is None) or (rng.random() >= 0.45)
    phys_desc = "、".join(PHYS_ZH[p] for p in phys if p in PHYS_ZH) if use_phys else ""
    form_clause = f"{app_desc}（{phys_desc}）" if phys_desc else app_desc

    use_depth = depth_lvl not in ("", "unknown", None) and ((not is_train) or (rng is None) or (rng.random() >= 0.35))
    depth_clause = f"，三维残深等级 {depth_lvl}（残深比 {r_d:.2f}）" if use_depth else ""
    pct = int(round(max(0.0, min(1.0, ratio)) * 100.0))
    tier_desc = TIER_ZH.get(tier, f"受损约{pct}%")

    return (
        f"修复这张中国古代石碑拓片中的残损汉字。目标汉字是「{char}」，{loc_clause}。"
        f"当前损伤外观：{form_clause}，损坏程度：{tier_desc}（有效笔画损失约 {pct}%）{depth_clause}。"
        f"请去除白斑与风化裂损并还原符合周边石刻风格的清晰「{char}」字，"
        f"严格保持黑底白字真实拓片质感、未受损石面及相邻残字不变。"
    )


class Int8LoRALinear(nn.Module):
    """Frozen per-row symmetric INT8 base weight + trainable BF16 LoRA (A, B)."""
    def __init__(self, linear: nn.Linear, rank: int = 16, alpha: float = 16.0,
                 quantize_int8: bool = True, compute_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.quantize_int8 = bool(quantize_int8)
        self.compute_dtype = compute_dtype

        w = linear.weight.detach()
        if self.quantize_int8:
            wf = w.float()
            scale = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
            q = (wf / scale).round().clamp(-127, 127).to(torch.int8)
            self.register_buffer("weight_q", q)
            self.register_buffer("weight_scale", scale.to(compute_dtype))
        else:
            self.register_buffer("weight_bf16", w.to(compute_dtype))
        if linear.bias is not None:
            self.register_buffer("bias_buf", linear.bias.detach().to(compute_dtype))
        else:
            self.bias_buf = None

        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=compute_dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=compute_dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def _base_weight(self) -> torch.Tensor:
        if self.quantize_int8:
            return self.weight_q.to(self.compute_dtype) * self.weight_scale
        return self.weight_bf16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xd = x.to(self.compute_dtype)
        w = self._base_weight()
        out = F.linear(xd, w, self.bias_buf)
        lora_out = F.linear(F.linear(xd, self.lora_A), self.lora_B) * self.scaling
        return (out + lora_out).to(dtype=x.dtype)


class FrozenInt8Linear(nn.Module):
    """Frozen per-row INT8 linear (for non-LoRA transformer projections like img_mlp)."""
    def __init__(self, linear: nn.Linear, compute_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.compute_dtype = compute_dtype
        wf = linear.weight.detach().float()
        scale = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
        q = (wf / scale).round().clamp(-127, 127).to(torch.int8)
        self.register_buffer("weight_q", q)
        self.register_buffer("weight_scale", scale.to(compute_dtype))
        if linear.bias is not None:
            self.register_buffer("bias_buf", linear.bias.detach().to(compute_dtype))
        else:
            self.bias_buf = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_q.to(self.compute_dtype) * self.weight_scale
        return F.linear(x.to(self.compute_dtype), w, self.bias_buf).to(dtype=x.dtype)


def _set_submodule(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def inject_int8_lora(transformer: nn.Module, rank: int = 16, alpha: float = 16.0,
                     target_suffixes=DEFAULT_LORA_SUFFIXES,
                     quantize_other_linear: bool = True,
                     min_quant_numel: int = 65536) -> list[str]:
    """Freeze transformer, quantize large linear base weights to INT8, attach BF16 LoRA."""
    for p in transformer.parameters():
        p.requires_grad_(False)
    lora_names = []
    targets = list(transformer.named_modules())
    for name, mod in targets:
        if not isinstance(mod, nn.Linear):
            continue
        if any(name.endswith(suf) for suf in target_suffixes):
            rep = Int8LoRALinear(mod, rank=rank, alpha=alpha, quantize_int8=True)
            _set_submodule(transformer, name, rep)
            lora_names.append(name)
        elif quantize_other_linear and mod.weight.numel() >= min_quant_numel and "transformer_blocks." in name:
            rep = FrozenInt8Linear(mod)
            _set_submodule(transformer, name, rep)
    return lora_names


def save_lora_safetensors(transformer: nn.Module, path: Path, meta: dict | None = None) -> int:
    tensors = {}
    for name, mod in transformer.named_modules():
        if isinstance(mod, Int8LoRALinear):
            tensors[f"{name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.bfloat16).contiguous()
            tensors[f"{name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.bfloat16).contiguous()
    str_meta = {str(k): str(v) for k, v in (meta or {}).items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata=str_meta)
    return len(tensors)


def apply_lora_to_bf16_transformer(transformer: nn.Module, lora_path: Path,
                                   alpha: float = 16.0, scale_mult: float = 1.0) -> int:
    """Merge saved LoRA (A, B) directly into an unmodified BF16 transformer (zero overhead!)."""
    sd = load_file(str(lora_path), device="cpu")
    prefixes = sorted({k[:-len(".lora_A")] for k in sd.keys() if k.endswith(".lora_A")})
    applied = 0
    for pref in prefixes:
        mod = transformer.get_submodule(pref)
        A = sd[f"{pref}.lora_A"].float()
        B = sd[f"{pref}.lora_B"].float()
        rank = A.shape[0]
        delta = (B @ A) * (float(alpha) / float(rank)) * float(scale_mult)
        w = mod.weight.data
        mod.weight.data = (w.float() + delta.to(device=w.device, dtype=torch.float32)).to(dtype=w.dtype)
        applied += 1
    return applied
