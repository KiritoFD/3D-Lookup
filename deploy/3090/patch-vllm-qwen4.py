#!/usr/bin/env python3
"""Backport the Qwen4Moe-to-Qwen4Exp config/architecture aliases to vLLM."""

import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("vllm")
if spec is None or spec.origin is None:
    raise ModuleNotFoundError("Install the Qwen4 vLLM environment first")

root = Path(spec.origin).parent
config_path = root / "transformers_utils/config.py"
config_source = config_path.read_text()
config_anchor = '        elif model_type in _ARCHITECTURE_TO_MODEL_TYPE.values():\n'
config_patch = '''        elif model_type == "qwen4_moe":
            from transformers import Qwen4ExpConfig

            for section in ("text", "vision"):
                if f"{section}_config" in config_dict:
                    config_dict[f"{section}_config"]["model_type"] = f"qwen4_exp_{section}"
            config_dict["model_type"] = "qwen4_exp"
            kwargs.setdefault("name_or_path", str(model))
            config = Qwen4ExpConfig.from_dict(config_dict, **kwargs)
'''
if "model_type == \"qwen4_moe\"" not in config_source:
    if config_source.count(config_anchor) != 1:
        raise RuntimeError(f"Unexpected vLLM config layout in {config_path}")
    config_path.write_text(config_source.replace(config_anchor, config_patch + config_anchor))

registry_path = root / "model_executor/models/registry.py"
registry_source = registry_path.read_text()
registry_anchor = '    "Qwen4ExpForConditionalGeneration": (\n'
registry_patch = '''    "Qwen4MoeForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),
'''
if '"Qwen4MoeForConditionalGeneration"' not in registry_source:
    if registry_source.count(registry_anchor) != 1:
        raise RuntimeError(f"Unexpected vLLM model registry layout in {registry_path}")
    registry_path.write_text(registry_source.replace(registry_anchor, registry_patch + registry_anchor))

auto_config_path = Path(transformers.__file__).parent / "models/auto/auto_mappings.py"
auto_config_source = auto_config_path.read_text()
for config_type, config_class in (
    ("qwen4_moe", "Qwen4ExpConfig"),
    ("qwen4_moe_text", "Qwen4ExpTextConfig"),
    ("qwen4_moe_vision", "Qwen4ExpVisionConfig"),
):
    mapping = f'        ("{config_type}", "{config_class}"),\n'
    if mapping not in auto_config_source:
        anchor = f'        ("{config_type.replace("moe", "exp")}", "{config_class}"),\n'
        if auto_config_source.count(anchor) != 1:
            raise RuntimeError(f"Unexpected Transformers config registry: {auto_config_path}")
        auto_config_source = auto_config_source.replace(anchor, anchor + mapping)
auto_config_path.write_text(auto_config_source)

print(f"Qwen4Moe compatibility aliases installed in vLLM {root} and Transformers")
