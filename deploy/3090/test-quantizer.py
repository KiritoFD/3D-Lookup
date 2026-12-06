#!/usr/bin/env python3
"""Fake-checkpoint acceptance test for W4A16 packing, key mapping and hardlinks."""

import importlib.util
import json
import os
import tempfile
from pathlib import Path

import torch
from compressed_tensors.compressors.pack_quantized.helpers import (
    pack_to_int32,
    unpack_from_int32,
)
from safetensors.torch import load_file, save_file

script = Path(__file__).with_name("quantize_qwen4_w4a16.py")
spec = importlib.util.spec_from_file_location("quantize_qwen4_w4a16", script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

torch.manual_seed(7)
probe = torch.randint(-8, 8, (8, 256), dtype=torch.int8, device="cuda")
packed = pack_to_int32(probe, num_bits=4, packed_dim=1)
assert torch.equal(unpack_from_int32(packed, 4, torch.Size(probe.shape)).cuda(), probe)

experts, hidden, intermediate = 4, 128, 128
with tempfile.TemporaryDirectory(prefix="qwen4-w4a16-test-") as work:
    source = Path(work) / "source"
    target = Path(work) / "target"
    source.mkdir()
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "num_experts": experts,
            "hidden_size": hidden,
            "moe_intermediate_size": intermediate,
        },
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }
    (source / "config.json").write_text(json.dumps(config))
    core = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(
            experts, 2 * intermediate, hidden, dtype=torch.bfloat16
        ),
        "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(
            experts, hidden, intermediate, dtype=torch.bfloat16
        ),
        "model.language_model.layers.0.mlp.gate.weight": torch.randn(
            experts, hidden, dtype=torch.bfloat16
        ),
    }
    mixed = {
        "model.language_model.layers.1.mlp.experts.gate_up_proj": torch.randn(
            experts, 2 * intermediate, hidden, dtype=torch.bfloat16
        ),
        "model.language_model.layers.1.ple.key_proj.weight": torch.randn(
            hidden, hidden, dtype=torch.bfloat16
        ),
    }
    ple = {"model.language_model.layers.2.ple.key_proj.weight": torch.randn(
        hidden, hidden, dtype=torch.bfloat16
    )}
    mtp = {"mtp.layers.0.mlp.experts.gate_up_proj": torch.randn(
        experts, 2 * intermediate, hidden, dtype=torch.bfloat16
    )}
    save_file(core, str(source / "core.safetensors"))
    save_file(mixed, str(source / "mixed.safetensors"))
    save_file(ple, str(source / "ple.safetensors"))
    save_file(mtp, str(source / "mtp.safetensors"))
    weights = {
        **{key: "core.safetensors" for key in core},
        **{key: "mixed.safetensors" for key in mixed},
        **{key: "ple.safetensors" for key in ple},
        **{key: "mtp.safetensors" for key in mtp},
    }
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))

    module.main(str(source), str(target), False)
    output_index = json.loads((target / "model.safetensors.index.json").read_text())
    output_config = json.loads((target / "config.json").read_text())
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" not in output_index["weight_map"]
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed" in output_index["weight_map"]
    assert "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale" in output_index["weight_map"]
    assert "model.language_model.layers.0.mlp.experts.0.down_proj.weight_shape" in output_index["weight_map"]
    assert output_index["weight_map"]["mtp.layers.0.mlp.experts.gate_up_proj"] == "mtp.safetensors"
    assert output_index["weight_map"]["model.language_model.layers.1.ple.key_proj.weight"].startswith("preserved-")
    assert os.stat(source / "ple.safetensors").st_ino == os.stat(target / "ple.safetensors").st_ino
    assert not (target / "core.safetensors").exists()
    assert (target / "preserved-core.safetensors").is_file()
    assert output_config["quantization_config"]["config_groups"]["group_0"]["targets"] == ["Linear"]
    assert output_config["quantization_config"]["ignore"][-1] == r"re:^mtp\..*"
    total = sum((target / name).stat().st_size for name in set(output_index["weight_map"].values()))
    assert total == output_index["metadata"]["total_size"]
    print("W4A16 fake checkpoint, quantized keys, MTP ignore, BF16 preservation, hardlinks and index bytes passed")
