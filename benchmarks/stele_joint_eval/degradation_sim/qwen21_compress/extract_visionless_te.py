"""Extract standalone visionless Qwen3-VL text encoder weights (no ViT, no DeepStack, no lm_head).

Saves a clean single-file safetensors + config + tokenizer/processor to
`/root/models/Qwen3-VL-NoViT` for fast loading and deployment alongside Qwen-Image-2.1-Turbo.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/bagel_exp/qimg21-pkgs")
sys.path.insert(0, "/root/Test")

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration


def main():
    src = Path("/root/models/Qwen-Image-2.1-Turbo/text_encoder")
    dst = Path("/root/models/Qwen3-VL-NoViT")
    dst.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"Loading original TE from {src} ...", flush=True)
    te = Qwen3VLForConditionalGeneration.from_pretrained(str(src), dtype=torch.bfloat16)
    lm = te.model.language_model

    n_all = sum(p.numel() for p in te.parameters()) / 1e6
    n_vis = sum(p.numel() for p in te.model.visual.parameters()) / 1e6
    n_lm_head = sum(p.numel() for p in te.lm_head.parameters()) / 1e6
    n_lm = sum(p.numel() for p in lm.parameters()) / 1e6
    print(f"Params: total={n_all:.1f}M | visual(DROP)={n_vis:.1f}M | lm_head(DROP)={n_lm_head:.1f}M | lm_only(KEEP)={n_lm:.1f}M", flush=True)

    sd = {k: v.detach().contiguous().cpu().to(torch.bfloat16) for k, v in lm.state_dict().items()}
    out_st = dst / "model_novit.safetensors"
    save_file(sd, str(out_st), metadata={"format": "pt", "source": str(src), "stripped": "visual,deepstack,lm_head"})
    sz_gb = out_st.stat().st_size / 1e9

    # Save exact text_config + metadata needed to instantiate Qwen3VLTextModel cleanly!
    orig_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    meta = {
        "architecture": "Qwen3VLTextModel",
        "text_config": orig_cfg["text_config"],
        "image_token_id": orig_cfg.get("image_token_id", 151655),
        "vision_start_token_id": orig_cfg.get("vision_start_token_id", 151652),
        "vision_end_token_id": orig_cfg.get("vision_end_token_id", 151653),
        "drop_idx": 64,
        "hidden_size": orig_cfg["text_config"]["hidden_size"],
        "params_m": round(n_lm, 2),
        "dropped_visual_params_m": round(n_vis, 2),
        "dropped_lm_head_params_m": round(n_lm_head, 2),
        "source_bytes_gb": round((src / "model.safetensors").stat().st_size / 1e9, 2),
        "saved_bytes_gb": round(sz_gb, 2),
        "note": "Exact pre-norm hidden_states[-1] with zero vectors at image_pad positions (verified V4!).",
    }
    (dst / "config_novit.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Copy tokenizer files from processor dir so zero runtime dependency on original 17GB dir!
    proc_src = Path("/root/models/Qwen-Image-2.1-Turbo/processor")
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if (proc_src / fn).exists():
            (dst / fn).write_bytes((proc_src / fn).read_bytes())

    # Verify fast reload + exact bit-parity vs original V4 skip-ViT!
    t_r0 = time.perf_counter()
    from safetensors.torch import load_file
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    tcfg = Qwen3VLTextConfig(**orig_cfg["text_config"])
    lm_reload = Qwen3VLTextModel(tcfg).to(dtype=torch.bfloat16)
    lm_reload.load_state_dict(load_file(str(out_st)), strict=True)
    t_reload = time.perf_counter() - t_r0

    # Check exact forward parity on dummy ids with image_pad zeros
    ids = torch.randint(100, 1000, (1, 96))
    ids[0, 10:74] = meta["image_token_id"]
    msk = torch.ones_like(ids)
    with torch.no_grad():
        for mod in (lm, lm_reload):
            mod.eval()
        def fwd_prenorm(mod):
            h = mod.embed_tokens(ids)
            h = h.masked_fill((ids == meta["image_token_id"]).unsqueeze(-1), 0.0)
            hd = mod.norm.register_forward_hook(lambda _m, a, _o: a[0])
            try:
                return mod(inputs_embeds=h, attention_mask=msk, use_cache=False, output_hidden_states=True).hidden_states[-1]
            finally:
                hd.remove()
        y0 = fwd_prenorm(lm)
        y1 = fwd_prenorm(lm_reload)
    max_diff = float((y0 - y1).abs().max().item())
    print(f"SAVED {out_st} ({sz_gb:.2f} GB vs {meta['source_bytes_gb']:.2f} GB orig) | reload={t_reload:.2f}s | parity_max_abs_diff={max_diff:.6f}", flush=True)
    assert max_diff == 0.0, f"Parity mismatch: {max_diff}"
    print(f"EXTRACT_NOVIT_OK in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
