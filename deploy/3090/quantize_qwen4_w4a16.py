#!/usr/bin/env python3
"""Quantize only Qwen4 routed experts to symmetric INT4 W4A16 RTN."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from safetensors.torch import load_file, save_file

GROUP_SIZE = 128
EXPERT_CHUNK = 16
CORE_EXPERT_RE = re.compile(
    r"^(model\.language_model\.layers\.\d+\.mlp\.experts)\.(gate_up_proj|down_proj)$"
)
MTP_EXPERT_RE = re.compile(
    r"^(mtp\.layers\.0\.mlp\.experts)\.(gate_up_proj|down_proj)$"
)


def quantize_experts(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    experts, outputs, inputs = weight.shape
    if weight.dtype != torch.bfloat16:
        raise TypeError(f"Expected BF16 expert weights, got {weight.dtype}")
    if inputs % GROUP_SIZE or inputs % 8:
        raise ValueError(f"Incompatible expert shape: {weight.shape}")
    packed = torch.empty((experts, outputs, inputs // 8), dtype=torch.int32)
    scales = torch.empty((experts, outputs, inputs // GROUP_SIZE), dtype=torch.bfloat16)
    for start in range(0, experts, EXPERT_CHUNK):
        end = min(start + EXPERT_CHUNK, experts)
        grouped = weight[start:end].to(device="cuda", dtype=torch.float32).view(
            end - start, outputs, inputs // GROUP_SIZE, GROUP_SIZE
        )
        scale = (grouped.abs().amax(dim=-1, keepdim=True) / 7).clamp_min(1e-12)
        scale = scale.to(torch.bfloat16)
        quantized = torch.round(grouped / scale.float()).clamp(-8, 7).to(torch.int8)
        quantized = quantized.view((end - start) * outputs, inputs)
        packed[start:end] = pack_to_int32(quantized, num_bits=4, packed_dim=1).view(
            end - start, outputs, inputs // 8
        )
        scales[start:end] = scale.squeeze(-1).cpu()
    return packed.contiguous(), scales.contiguous()


def convert_projection(
    output: dict[str, torch.Tensor], prefix: str, name: str, weight: torch.Tensor
) -> None:
    packed, scales = quantize_experts(weight)
    shape = torch.tensor(weight.shape[1:], dtype=torch.int32)
    for expert in range(weight.shape[0]):
        key = f"{prefix}.{expert}.{name}"
        output[f"{key}.weight_packed"] = packed[expert].clone()
        output[f"{key}.weight_scale"] = scales[expert].clone()
        output[f"{key}.weight_shape"] = shape.clone()


def convert_expert(
    output: dict[str, torch.Tensor], key: str, weight: torch.Tensor,
    experts: int, hidden: int, intermediate: int,
) -> None:
    match = CORE_EXPERT_RE.fullmatch(key) or MTP_EXPERT_RE.fullmatch(key)
    if match is None:
        raise ValueError(f"Not a Qwen4 routed-expert tensor: {key}")
    prefix, projection = match.groups()
    if weight.dtype != torch.bfloat16 or weight.shape[0] != experts:
        raise ValueError(f"Unexpected expert tensor: {key} {weight.shape} {weight.dtype}")
    if projection == "gate_up_proj":
        if weight.shape == (experts, hidden, 2 * intermediate):
            weight = weight.transpose(1, 2).contiguous()
        if weight.shape != (experts, 2 * intermediate, hidden):
            raise ValueError(f"Unexpected gate/up shape for {key}: {weight.shape}")
        gate, up = weight.chunk(2, dim=1)
        convert_projection(output, prefix, "gate_proj", gate.contiguous())
        convert_projection(output, prefix, "up_proj", up.contiguous())
    else:
        if weight.shape == (experts, intermediate, hidden):
            weight = weight.transpose(1, 2).contiguous()
        if weight.shape != (experts, hidden, intermediate):
            raise ValueError(f"Unexpected down-projection shape for {key}: {weight.shape}")
        convert_projection(output, prefix, "down_proj", weight.contiguous())


def main(source_dir: str, target_dir: str, quantize_mtp: bool) -> None:
    source = Path(source_dir).resolve()
    target = Path(target_dir).resolve()
    source_index_path = source / "model.safetensors.index.json"
    if not (source / "config.json").is_file() or not source_index_path.is_file():
        raise FileNotFoundError(f"Not a complete ModelScope snapshot: {source}")
    if target == source:
        raise ValueError("Source and output snapshots must differ")
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f"Target must be empty: {target}")

    config = json.loads((source / "config.json").read_text())
    text_config = config["text_config"]
    source_index = json.loads(source_index_path.read_text())
    shard_keys: dict[str, list[str]] = {}
    for key, shard in source_index["weight_map"].items():
        shard_keys.setdefault(shard, []).append(key)

    new_weight_map: dict[str, str] = {}
    quantized_core_bytes = 0
    quantized_mtp_bytes = 0
    for shard, keys in sorted(shard_keys.items()):
        quantized_keys = [
            key for key in keys
            if CORE_EXPERT_RE.fullmatch(key)
            or (quantize_mtp and MTP_EXPERT_RE.fullmatch(key))
        ]
        if not quantized_keys:
            os.link(source / shard, target / shard)
            new_weight_map.update({key: shard for key in keys})
            continue

        quantized: dict[str, torch.Tensor] = {}
        source_tensors = load_file(str(source / shard), device="cpu")
        preserved = {key: value for key, value in source_tensors.items() if key not in quantized_keys}
        preserved_keys = set(preserved)
        for key in quantized_keys:
            weight = source_tensors[key]
            if CORE_EXPERT_RE.match(key):
                quantized_core_bytes += weight.numel() * weight.element_size()
            else:
                quantized_mtp_bytes += weight.numel() * weight.element_size()
            convert_expert(
                quantized, key, weight,
                text_config["num_experts"],
                text_config["hidden_size"],
                text_config["moe_intermediate_size"],
            )

        if preserved:
            preserved_shard = f"preserved-{shard}"
            save_file(preserved, str(target / preserved_shard))
            new_weight_map.update({key: preserved_shard for key in preserved_keys})
        quantized_shard = f"w4a16-{shard}"
        save_file(quantized, str(target / quantized_shard))
        new_weight_map.update({key: quantized_shard for key in quantized})
        print(f"quantized routed experts in {shard} -> {quantized_shard}", flush=True)
        del source_tensors, preserved, quantized
        torch.cuda.empty_cache()

    # vLLM 0.34 implements this checkpoint as Qwen4Exp; translate the
    # official Qwen4Moe config names without changing any tensor weights.
    config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    config["model_type"] = "qwen4_exp"
    text_config["model_type"] = "qwen4_exp_text"
    config["vision_config"]["model_type"] = "qwen4_exp_vision"
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "ignore": [
            "lm_head",
            r"re:.*embed.*",
            r"re:.*visual.*",
            r"re:.*self_attn.*",
            r"re:.*linear_attn.*",
            r"re:.*shared_expert.*",
            r"re:.*mlp\.gate$",
            r"re:.*hyper_connection.*",
            r"re:.*ple.*",
            r"re:.*engram.*",
            r"re:.*ngram.*",
            r"re:^mtp\..*" if not quantize_mtp else r"re:^mtp\.(?!layers\.0\.mlp\.experts\.).*",
        ],
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": GROUP_SIZE,
                    "dynamic": False,
                },
                "input_activations": None,
                "output_activations": None,
            }
        },
    }
    (target / "config.json").write_text(json.dumps(config, indent=2))
    total_size = sum((target / shard).stat().st_size for shard in set(new_weight_map.values()))
    (target / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_weight_map}, indent=2)
    )
    for item in source.iterdir():
        if item.suffix == ".safetensors" or item.name in {"config.json", "model.safetensors.index.json"}:
            continue
        destination = target / item.name
        if item.is_dir():
            shutil.copytree(item, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(item, destination)
    (target / "quantization-report.json").write_text(json.dumps({
        "source": str(source),
        "method": "symmetric RTN W4A16",
        "group_size": GROUP_SIZE,
        "quantized": "all routed core experts" + (" and MTP routed experts" if quantize_mtp else ""),
        "preserved": "attention, dense, router, shared expert, vision and PLE weights remain BF16",
        "ple": "official BF16 source shards hard-linked and pinned in host RAM by vLLM Engram CPU offload",
        "quantized_core_source_bytes": quantized_core_bytes,
        "quantized_mtp_source_bytes": quantized_mtp_bytes,
        "snapshot_tensor_bytes": total_size,
    }, indent=2))
    print(json.dumps({"target": str(target), "safetensors_bytes": total_size,
                      "quantized_core_bytes": quantized_core_bytes,
                      "quantized_mtp_bytes": quantized_mtp_bytes,
                      "hardlinked_shards": sum((target / shard).stat().st_nlink > 1 for shard in set(new_weight_map.values()))}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or (len(sys.argv) == 4 and sys.argv[3] != "--mtp"):
        raise SystemExit("usage: quantize_qwen4_w4a16.py <source_dir> <empty_target_dir> [--mtp]")
    main(sys.argv[1], sys.argv[2], len(sys.argv) == 4)
