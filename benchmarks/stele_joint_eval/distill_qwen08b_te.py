"""Track 3.3: Distill Qwen3.5-0.8B (1.53 GB) Text Encoder to Replace 15.1 GB Qwen3-VL-NoViT.

Motivation:
  Qwen3-VL-NoViT (15.1 GB) forces CPU-GPU weight swapping on 24 GB GPUs.
  Using the precomputed NoViT teacher hidden states (`suf_pe [L_t, 4096]`) already
  cached in `cache_256_128k_bf16_p0` (102,400 train / 256 val across 27,440 CJK chars),
  we distill Qwen3.5-0.8B `language_model` (752M, 1.53 GB BF16) + LoRA (r=32) +
  a 2-layer Cross-Attention Projection Bridge (d=1024 -> 4096, ~28M params) with
  ZERO teacher VRAM (~3.2 GB total VRAM -> runs directly on idle 4094 GPU 1!).

Gate:
  - Held-out val cosine similarity >= 0.980 on BOTH seen and unseen Chinese characters,
  - Zero-retrain drop-in replacement inside frozen Qwen-Image 256^2 BF16 on HSR50 (< 0.5 pp drop),
  - Cuts TE VRAM 9.5x (15.1 GB -> ~1.59 GB), enabling single-24GB-card zero-swap serving!
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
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
from transformers import AutoModelForImageTextToText, AutoTokenizer

from benchmarks.stele_joint_eval.degradation_sim.qwen21_lora_utils import build_stele_prompt


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f, out_f = base.in_features, base.out_features
        self.scale = float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty(r, in_f, dtype=torch.bfloat16))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def inject_lora_lm(lm: nn.Module, r: int = 32, alpha: float = 32.0) -> list[str]:
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj")
    replaced = []
    for name, mod in list(lm.named_modules()):
        if isinstance(mod, nn.Linear) and any(name.endswith("." + t) for t in targets):
            parent_name, attr = name.rsplit(".", 1)
            parent = lm.get_submodule(parent_name)
            setattr(parent, attr, LoRALinear(mod, r=r, alpha=alpha))
            replaced.append(name)
    return replaced


class CrossAttnBlock(nn.Module):
    def __init__(self, dim: int = 1024, n_heads: int = 8, mlp_mult: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm_self = nn.LayerNorm(dim)
        self.sq_proj = nn.Linear(dim, dim, bias=False)
        self.sk_proj = nn.Linear(dim, dim, bias=False)
        self.sv_proj = nn.Linear(dim, dim, bias=False)
        self.so_proj = nn.Linear(dim, dim, bias=False)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_mult),
            nn.SiLU(),
            nn.Linear(dim * mlp_mult, dim),
        )

    def _mha(self, q, k, v, attn_mask=None):
        B, Lq, D = q.shape
        Lk = k.shape[1]
        q = q.view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return out.transpose(1, 2).contiguous().view(B, Lq, D)

    def forward(self, x: torch.Tensor, kv: torch.Tensor, kv_mask: torch.Tensor, q_mask: torch.Tensor) -> torch.Tensor:
        # Cross-attention from target-length queries to student hidden states
        # attn_mask True = attend; shape [B, 1, 1, Lk]
        cmask = kv_mask[:, None, None, :].bool()
        qn = self.norm_q(x)
        kvn = self.norm_kv(kv)
        x = x + self.o_proj(self._mha(self.q_proj(qn), self.k_proj(kvn), self.v_proj(kvn), attn_mask=cmask))
        # Bidirectional self-attention across target slots (masked to valid target tokens)
        smask = q_mask[:, None, None, :].bool()
        xn = self.norm_self(x)
        x = x + self.so_proj(self._mha(self.sq_proj(xn), self.sk_proj(xn), self.sv_proj(xn), attn_mask=smask))
        x = x + self.mlp(self.norm_mlp(x))
        return x


class CrossAttnBridge(nn.Module):
    """Maps Qwen3.5-0.8B hidden states [B, L_s, 1024] -> exact NoViT suf_pe [B, L_t, 4096].

    Uses per-channel empirical teacher standardization (ch_mean, ch_std) so massive pre-norm
    outlier channels (ch_rms up to 303 vs median 8.3) train at clean O(1) variance without
    weight-decay shrinkage!
    """

    def __init__(self, d_in: int = 1024, d_out: int = 4096, max_len: int = 256, n_layers: int = 2):
        super().__init__()
        self.pos_q = nn.Parameter(torch.randn(1, max_len, d_in) * 0.02)
        self.pos_kv = nn.Parameter(torch.randn(1, max_len, d_in) * 0.02)
        self.in_norm = nn.LayerNorm(d_in)
        self.blocks = nn.ModuleList([CrossAttnBlock(dim=d_in, n_heads=8, mlp_mult=2) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_in)
        self.out_proj = nn.Linear(d_in, d_out)
        self.register_buffer("ch_mean", torch.zeros(1, 1, d_out, dtype=torch.float32))
        self.register_buffer("ch_std", torch.ones(1, 1, d_out, dtype=torch.float32))

    def set_teacher_stats(self, ch_mean: torch.Tensor, ch_std: torch.Tensor) -> None:
        self.ch_mean.copy_(ch_mean.view(1, 1, -1).float())
        self.ch_std.copy_(ch_std.view(1, 1, -1).float().clamp_min(1e-2))

    def forward(
        self,
        h_s: torch.Tensor,
        s_lens: list[int],
        t_lens: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, Ls_max, D = h_s.shape
        Lt_max = max(t_lens)
        h_s = self.in_norm(h_s)
        kv_mask = torch.zeros((B, Ls_max), dtype=torch.bool, device=h_s.device)
        q_mask = torch.zeros((B, Lt_max), dtype=torch.bool, device=h_s.device)
        q_init = torch.zeros((B, Lt_max, D), dtype=h_s.dtype, device=h_s.device)

        for i in range(B):
            ls, lt = s_lens[i], t_lens[i]
            kv_mask[i, :ls] = True
            q_mask[i, :lt] = True
            src = h_s[i : i + 1, :ls, :].transpose(1, 2)
            interp = F.interpolate(src.float(), size=lt, mode="linear", align_corners=False).transpose(1, 2).to(h_s.dtype)
            q_init[i, :lt, :] = interp[0]

        kv = h_s + self.pos_kv[:, :Ls_max, :].to(h_s.dtype)
        x = q_init + self.pos_q[:, :Lt_max, :].to(h_s.dtype)
        for blk in self.blocks:
            x = blk(x, kv, kv_mask, q_mask)
        pred_norm = self.out_proj(self.out_norm(x)).float()
        pred = pred_norm * self.ch_std + self.ch_mean
        return pred, q_mask


def reconstruct_prompts(cache_dir: Path, seed: int = 20261224) -> tuple[dict[str, str], dict[str, dict]]:
    """Deterministically reconstruct exact prompt + tail_str for every train & val sample_id."""
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    data_root = Path(manifest["data_root"])
    sp = torch.load(cache_dir / "shared_prefix.pt", map_location="cpu", weights_only=False)
    tail_str = sp["tail_str"]
    n_val = int(manifest["n_val"])

    tr_rows = [json.loads(l) for l in open(data_root / "index_train.jsonl", encoding="utf-8") if l.strip()]
    va_rows = [json.loads(l) for l in open(data_root / "index_val.jsonl", encoding="utf-8") if l.strip()]
    rng = random.Random(seed)
    rng.shuffle(tr_rows)
    if int(manifest["n_train"]) > 0:
        tr_rows = tr_rows[: int(manifest["n_train"])]

    rng_v = random.Random(seed + 1)
    by_b: dict[tuple, list[dict]] = {}
    for r in va_rows:
        by_b.setdefault((r.get("damage_bin", "medium"), int(bool(r.get("char_seen_in_train", True)))), []).append(r)
    for v in by_b.values():
        rng_v.shuffle(v)
    va_sel = []
    keys = sorted(by_b.keys())
    while len(va_sel) < min(n_val, len(va_rows)):
        progressed = False
        for k in keys:
            if by_b[k] and len(va_sel) < n_val:
                va_sel.append(by_b[k].pop())
                progressed = True
        if not progressed:
            break

    prompt_by_id: dict[str, str] = {}
    meta_by_id: dict[str, dict] = {}
    for split, rows in (("val", va_sel), ("train", tr_rows)):
        for i, m in enumerate(rows):
            sr = random.Random(seed + i * 131 + (0 if split == "train" else 999999))
            if split == "train" and sr.random() < 0.05:
                p = build_stele_prompt(m, rng=sr, is_train=True, override={"character": "待辨识"})
            else:
                p = build_stele_prompt(m, rng=sr, is_train=(split == "train"))
            sid = m["sample_id"]
            prompt_by_id[sid] = p + tail_str
            meta_by_id[sid] = m
    return prompt_by_id, meta_by_id


def distill_loss(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor, ch_std: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    pf = pred.float()
    tf = tgt.float()
    m = mask.float()  # [B, Lt]
    denom = m.sum().clamp_min(1.0)

    cos = F.cosine_similarity(pf, tf, dim=-1)  # [B, Lt]
    loss_cos = ((1.0 - cos) * m).sum() / denom

    # Standardized per-channel Smooth-L1 (equal weight across all 4096 channels!) + direct relative L2
    loss_std_l1 = (F.smooth_l1_loss(pf / ch_std, tf / ch_std, reduction="none").mean(dim=-1) * m).sum() / denom
    t_norm = tf.norm(dim=-1).clamp_min(1e-3)
    rel_l2_tok = (pf - tf).norm(dim=-1) / t_norm
    loss_rel_l2 = (rel_l2_tok * m).sum() / denom

    total = 1.0 * loss_cos + 0.5 * loss_std_l1 + 1.0 * loss_rel_l2
    return total, {
        "cos": float((cos * m).sum().item() / denom.item()),
        "rel_l2": float(loss_rel_l2.item()),
        "l1": float(loss_std_l1.item()),
    }


@torch.no_grad()
def evaluate_val(
    lm: nn.Module,
    bridge: nn.Module,
    tok_s,
    val_items: list[dict],
    prompt_by_id: dict[str, str],
    meta_by_id: dict[str, dict],
    device: torch.device,
    bs: int = 16,
) -> dict[str, float]:
    lm.eval()
    bridge.eval()
    pad_id = tok_s.pad_token_id if tok_s.pad_token_id is not None else tok_s.eos_token_id
    cos_all, cos_seen, cos_unseen, rel_all = [], [], [], []
    for st in range(0, len(val_items), bs):
        batch = val_items[st : st + bs]
        s_ids_list = [tok_s.encode(prompt_by_id[x["sample_id"]], add_special_tokens=False) for x in batch]
        s_lens = [len(s) for s in s_ids_list]
        t_lens = [int(x["suf_pe"].shape[0]) for x in batch]
        Ls_max = max(s_lens)
        Lt_max = max(t_lens)
        inp = torch.full((len(batch), Ls_max), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(batch), Ls_max), dtype=torch.long, device=device)
        tgt = torch.zeros((len(batch), Lt_max, 4096), dtype=torch.bfloat16, device=device)
        for i, (s, x) in enumerate(zip(s_ids_list, batch)):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[i, : len(s)] = 1
            tgt[i, : t_lens[i]] = x["suf_pe"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_s = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
            pred, qm = bridge(h_s, s_lens, t_lens)
        pf, tf = pred.float(), tgt.float()
        for i, x in enumerate(batch):
            lt = t_lens[i]
            c = float(F.cosine_similarity(pf[i, :lt], tf[i, :lt], dim=-1).mean().item())
            rl = float(((pf[i, :lt] - tf[i, :lt]).norm(dim=-1) / tf[i, :lt].norm(dim=-1).clamp_min(1e-3)).mean().item())
            cos_all.append(c)
            rel_all.append(rl)
            seen = bool(meta_by_id[x["sample_id"]].get("char_seen_in_train", True))
            (cos_seen if seen else cos_unseen).append(c)
    return {
        "val_cos_all": round(float(np.mean(cos_all)), 5),
        "val_cos_seen": round(float(np.mean(cos_seen)), 5) if cos_seen else 0.0,
        "val_cos_unseen": round(float(np.mean(cos_unseen)), 5) if cos_unseen else 0.0,
        "val_rel_l2": round(float(np.mean(rel_all)), 5),
    }


def save_student_ckpt(path: Path, lm: nn.Module, bridge: nn.Module, meta: dict) -> None:
    # CRITICAL FIX (2026-12-26): inject_lora_lm leaves embed_tokens/conv1d/A_log/dt_bias/norm
    # trainable (311.8M total vs ~18M LoRA). Save EVERY trainable parameter so reload reproduces
    # exact val_cos=0.9900 (previous lora-only save dropped to 0.8232 on reload!).
    trainable_lm = {k: v.detach().cpu() for k, v in lm.named_parameters() if v.requires_grad}
    lora_sd = {k: v for k, v in trainable_lm.items() if "lora_A" in k or "lora_B" in k}
    torch.save(
        {
            "trainable_lm": trainable_lm,
            "lora": lora_sd,
            "bridge": {k: v.detach().cpu() for k, v in bridge.state_dict().items()},
            "meta": meta,
            "n_trainable_lm_keys": len(trainable_lm),
        },
        path,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/root/bagel_exp/qwen21_compress/cache_256_128k_bf16_p0"))
    ap.add_argument("--student-dir", type=Path, default=Path("/root/models/Qwen3.5-0.8B"))
    ap.add_argument("--teacher-tok-dir", type=Path, default=Path("/root/models/Qwen3-VL-NoViT"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/bagel_exp/qwen21_compress/te_distill_08b"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--eval-every-shards", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")

    print("[0.8B-TE] Reconstructing exact prompts from manifest...", flush=True)
    prompt_by_id, meta_by_id = reconstruct_prompts(args.cache_dir)
    tok_t = AutoTokenizer.from_pretrained(str(args.teacher_tok_dir))
    tok_s = AutoTokenizer.from_pretrained(str(args.student_dir))
    pad_id = tok_s.pad_token_id if tok_s.pad_token_id is not None else tok_s.eos_token_id

    val_items = torch.load(args.cache_dir / "val" / "shard_0000.pt", map_location="cpu", weights_only=False)
    # Strict 100% parity check: reconstructed teacher token count == cached suf_pe length!
    mismatches = 0
    for x in val_items:
        p = prompt_by_id[x["sample_id"]]
        tl = len(tok_t.encode(p, add_special_tokens=False))
        if tl != int(x["suf_pe"].shape[0]):
            mismatches += 1
    print(f"[0.8B-TE] Val parity check: {len(val_items) - mismatches}/{len(val_items)} exact token-length matches!", flush=True)
    if mismatches > 0:
        raise RuntimeError(f"Prompt reconstruction mismatch on {mismatches}/{len(val_items)} val items!")

    print("[0.8B-TE] Loading Qwen3.5-0.8B language_model (BF16) + LoRA + CrossAttnBridge...", flush=True)
    full_m = AutoModelForImageTextToText.from_pretrained(str(args.student_dir), dtype=torch.bfloat16)
    lm = full_m.model.language_model
    del full_m
    lm.gradient_checkpointing_enable()
    replaced = inject_lora_lm(lm, r=args.lora_r, alpha=float(args.lora_r))
    lm = lm.to(device)
    bridge = CrossAttnBridge(d_in=1024, d_out=4096, max_len=256, n_layers=2).to(device=device, dtype=torch.bfloat16)

    n_lora = sum(p.numel() for p in lm.parameters() if p.requires_grad)
    n_br = sum(p.numel() for p in bridge.parameters() if p.requires_grad)
    print(
        f"[0.8B-TE] LoRA modules={len(replaced)} ({n_lora/1e6:.2f}M) | Bridge={n_br/1e6:.2f}M | "
        f"Init VRAM={torch.cuda.memory_allocated(device)/1e6:.1f} MB",
        flush=True,
    )

    train_shards = sorted(glob.glob(str(args.cache_dir / "train" / "shard_*.pt")))
    # Compute empirical per-channel (ch_mean, ch_std) strictly from train shards 0..3 (zero val leak!)
    stat_chunks = []
    for sp_path in train_shards[:4]:
        for x in torch.load(sp_path, map_location="cpu", weights_only=False)[:64]:
            stat_chunks.append(x["suf_pe"].float())
    stat_all = torch.cat(stat_chunks, dim=0)
    bridge.set_teacher_stats(stat_all.mean(dim=0), stat_all.std(dim=0))
    print(
        f"[0.8B-TE] Fitted train teacher stats on {len(stat_all)} tokens: "
        f"ch_std med={bridge.ch_std.median().item():.2f}, max={bridge.ch_std.max().item():.2f}",
        flush=True,
    )
    del stat_chunks, stat_all

    total_opt_steps = math.ceil((len(train_shards) * 512 * args.epochs) / (args.batch_size * args.grad_accum))
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in lm.parameters() if p.requires_grad], "weight_decay": 1e-2},
            {"params": [p for n, p in bridge.named_parameters() if "out_proj" not in n], "weight_decay": 1e-2},
            {"params": list(bridge.out_proj.parameters()), "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    warmup = min(200, total_opt_steps // 10)

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = (step - warmup) / float(max(1, total_opt_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    best_cos = -1.0
    opt_step = 0
    micro = 0
    t0 = time.time()
    history = []

    for ep in range(1, args.epochs + 1):
        order = list(train_shards)
        random.Random(args.seed + ep).shuffle(order)
        for sh_idx, sh_path in enumerate(order, start=1):
            items = torch.load(sh_path, map_location="cpu", weights_only=False)
            random.Random(args.seed + ep * 1000 + sh_idx).shuffle(items)
            lm.train()
            bridge.train()
            sh_cos, sh_rl2 = [], []

            for st in range(0, len(items), args.batch_size):
                batch = items[st : st + args.batch_size]
                s_ids_list = [tok_s.encode(prompt_by_id[x["sample_id"]], add_special_tokens=False) for x in batch]
                s_lens = [len(s) for s in s_ids_list]
                t_lens = [int(x["suf_pe"].shape[0]) for x in batch]
                Ls_max = max(s_lens)
                Lt_max = max(t_lens)
                inp = torch.full((len(batch), Ls_max), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((len(batch), Ls_max), dtype=torch.long, device=device)
                tgt = torch.zeros((len(batch), Lt_max, 4096), dtype=torch.bfloat16, device=device)
                for i, (s, x) in enumerate(zip(s_ids_list, batch)):
                    inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    am[i, : len(s)] = 1
                    tgt[i, : t_lens[i]] = x["suf_pe"].to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_s = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                    pred, qm = bridge(h_s, s_lens, t_lens)
                    loss, stats = distill_loss(pred, tgt, qm, bridge.ch_std)

                (loss / args.grad_accum).backward()
                micro += 1
                sh_cos.append(stats["cos"])
                sh_rl2.append(stats["rel_l2"])
                if micro % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in lm.parameters() if p.requires_grad] + list(bridge.parameters()), 1.0
                    )
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    opt_step += 1

            if sh_idx in (1, 5, 10) or sh_idx % args.eval_every_shards == 0 or sh_idx == len(order):
                vm = evaluate_val(lm, bridge, tok_s, val_items, prompt_by_id, meta_by_id, device, bs=16)
                peak_mb = torch.cuda.max_memory_allocated(device) / 1e6
                elapsed = time.time() - t0
                row = {
                    "epoch": ep, "shard": sh_idx, "opt_step": opt_step,
                    "tr_cos": round(float(np.mean(sh_cos)), 5),
                    "tr_rel_l2": round(float(np.mean(sh_rl2)), 5),
                    **vm, "peak_mb": round(peak_mb, 1), "elapsed_s": round(elapsed, 1),
                }
                history.append(row)
                print(
                    f"[0.8B-TE] ep={ep}/{args.epochs} shard={sh_idx:03d}/{len(order)} step={opt_step} | "
                    f"tr_cos={row['tr_cos']:.4f} | val_cos={vm['val_cos_all']:.4f} "
                    f"(seen={vm['val_cos_seen']:.4f} unseen={vm['val_cos_unseen']:.4f}) "
                    f"rel_l2={vm['val_rel_l2']:.4f} | peak={peak_mb:.0f}MB {elapsed:.0f}s",
                    flush=True,
                )
                if vm["val_cos_all"] > best_cos:
                    best_cos = vm["val_cos_all"]
                    save_student_ckpt(args.out_dir / "best_08b_te.pt", lm, bridge, row)
                (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"[0.8B-TE] DONE! best_val_cos={best_cos:.5f}", flush=True)


if __name__ == "__main__":
    main()
