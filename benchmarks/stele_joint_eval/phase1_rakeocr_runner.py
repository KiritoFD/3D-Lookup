"""Phase-1 24H (4094 GPU 2): RakeOCR Controlled Depth / Lighting / Multi-View Benchmark.

Implements docs/exp/1226-phase1-24h.md §4 strictly on the unified P5 YD cache:
  - Fixed 4,524-class vocab (copied from stele3d_ocr_exp/vocab.json), 96x96 input, BS=256, BF16
  - Strict model selection on `0.6 * val2_dmg + 0.4 * val2_all` (test21 & HSR50 deferred to frozen eval!)
  - Single-view 16-epoch controlled arms (same base init, seed=42):
      O0_2D_Y       : [Y]                                          (1 ch)
      P5_O1_Raking4 : [Y, D_rel, R0, R90, R180, R270, Prv, Drw]    (8 ch)
      P5_NoLight    : [Y, D_rel, Prv, Drw]                         (4 ch — isolates depth without lighting)
      P5_DupD4      : [Y, D_rel, D_rel, D_rel, D_rel, D_rel, Prv, Drw] (8 ch — param-matched vs Raking4!)
  - Equal-compute multi-view 8-epoch finetune from P5_O1_Raking4:
      MV_3xFrontal  : 3 copies of 0 deg orthographic view (shared encoder, mean-pooled features)
      MV_3View_15   : -15 deg, 0 deg, +15 deg yaw orthographic projections with depth-ordered visibility mask!
  - Includes plane/ramp geometric identity assertions & 2,000-bootstrap paired page CIs!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/bagel_exp/ggl_exp")
import stele3d_ocr as s3o

REAL_BANK = Path("/root/bagel_exp/stele_v71/release/runs/v61/real_full_fphdr")
LABELS_DIR = Path("/root/Downloads/FPHDR_ACL2025/FPHDR/labels")
IMG_DIR = Path("/root/Downloads/FPHDR_ACL2025/FPHDR/images")
HSR_ROOT = Path("/root/bagel_exp/hsr50_bf16_1224")
OLD_OCR_DIR = Path("/root/bagel_exp/ggl_exp/stele3d_ocr_exp")
DEFAULT_CACHE = Path("/root/bagel_exp/ggl_exp/phase1_24h/yd_cache_p5")
DEFAULT_OUT = Path("/root/bagel_exp/ggl_exp/phase1_24h/rakeocr")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_rake_input_gpu(raw4: torch.Tensor, arm: str) -> torch.Tensor:
    y = raw4[:, 0:1].float()
    if arm == "O0_2D_Y":
        return (y - 0.5) / 0.5
    d_rel = raw4[:, 1:2].float()
    prv = raw4[:, 2:3].float()
    drw = raw4[:, 3:4].float()
    if arm == "P5_NoLight":
        return (torch.cat([y, d_rel, prv, drw], dim=1) - 0.5) / 0.5
    if arm == "P5_DupD4":
        return (torch.cat([y, d_rel, d_rel, d_rel, d_rel, d_rel, prv, drw], dim=1) - 0.5) / 0.5
    # P5_O1_Raking4 / MV arms
    r4 = s3o._compute_raking4_gpu(d_rel, elevation_deg=22.0, relief_gain=6.0)
    return (torch.cat([y, d_rel, r4, prv, drw], dim=1) - 0.5) / 0.5


def project_ortho_yaw_gpu(
    feats: torch.Tensor, d_rel: torch.Tensor, yaw_deg: float, relief_scale: float = 0.22
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rasterize horizontal height-field segments under orthographic yaw.

    The features and depth share a pixel grid. Depth is normalized to [0, 1].
    Lighting is baked in object space, so only the camera rotates.
    """
    if yaw_deg == 0:
        return feats, torch.ones_like(d_rel)
    if not 0 < abs(yaw_deg) < 90 or not 0 < relief_scale <= 1:
        raise ValueError("invalid projection parameters")
    b, _, h, w = feats.shape
    angle = math.radians(yaw_deg)
    ct, st = math.cos(angle), math.sin(angle)
    mid = (w - 1) / 2
    x = torch.arange(w, device=feats.device, dtype=torch.float32)
    projected = mid + (x - mid) * ct - st * mid * relief_scale * d_rel[:, 0].float().clamp(0, 1)
    left, right = projected[..., :-1], projected[..., 1:]
    delta = right - left
    start = torch.minimum(left, right).ceil()
    # At fixed screen coordinate q, camera depth is (cos(yaw)*q - x)/sin(yaw).
    # The nearest intersection thus has the smallest x at positive yaw, largest at negative.
    positive = st > 0
    sentinel = float("inf") if positive else -float("inf")
    source = torch.full_like(projected, sentinel)
    valid = delta.abs() > 1e-6
    inv = torch.where(valid, delta, 1.0).reciprocal()
    max_span = ct + abs(st) * mid * relief_scale
    for k in range(math.floor(max_span) + 1):
        q = start + k
        t = (q - left) * inv
        keep = valid & (t >= -1e-6) & (t <= 1.000001) & (q >= 0) & (q < w)
        src = torch.where(keep, x[:-1] + t.clamp(0, 1), sentinel)
        source.scatter_reduce_(2, q.long().clamp_(0, w - 1), src, reduce="amin" if positive else "amax")
    visible = torch.isfinite(source)
    v = torch.linspace(-1, 1, h, device=feats.device).view(1, h, 1).expand(b, h, w)
    grid = torch.stack((source.masked_fill(~visible, 0) / mid - 1, v), dim=-1)
    mask = visible[:, None].float()
    return F.grid_sample(feats.float(), grid, align_corners=True) * mask, mask


def verify_ortho_projection(device: torch.device) -> None:
    """Check direction and occlusion against an independent scalar z-buffer."""
    width = 96
    axis = np.linspace(-1, 1, width)
    profiles = np.stack([np.zeros(width), (axis + 1) / 2, (axis > 0).astype(float)])
    d = torch.tensor(profiles, dtype=torch.float32, device=device)[:, None, None].expand(-1, 1, 3, -1)
    x = torch.linspace(-1, 1, width, device=device).expand_as(d)
    y0, m0 = project_ortho_yaw_gpu(x, d, 0.0)
    torch.testing.assert_close(y0, x, rtol=0, atol=0)
    assert m0.all()
    overlaps = 0
    for yaw in (-15.0, 15.0):
        warped, mask = project_ortho_yaw_gpu(x, d, yaw)
        ct, st = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        target = np.zeros_like(profiles)
        seen = np.zeros_like(profiles, dtype=bool)
        for i, depth in enumerate(profiles):
            screen = ct * axis - st * 0.22 * depth
            z = -st * axis - ct * 0.22 * depth
            for j, q in enumerate(axis):
                indices = np.flatnonzero((screen[:-1] - q) * (screen[1:] - q) <= 0)
                if not len(indices):
                    continue
                overlaps += int(len(indices) > 1)
                f = (q - screen[indices]) / np.diff(screen)[indices]
                z_hits = z[indices] + f * np.diff(z)[indices]
                target[i, j] = (axis[indices] + f * np.diff(axis)[indices])[z_hits.argmax()]
                seen[i, j] = True
        np.testing.assert_array_equal(mask[:, 0, 1].cpu().numpy(), seen)
        np.testing.assert_allclose(warped[:, 0, 1].cpu().numpy(), target, atol=2e-5)
    assert overlaps > 0
    print(f"[RakeOCR] projection PASS: identity, plane, ramp, {overlaps} overlapping rays", flush=True)


class MultiViewSteleOCR(s3o.Stele3DOCRNet):
    """Share the single-view state dict and pool only visible feature cells."""

    def encode_one(self, x: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for i, stage in enumerate(self.stages):
            h = stage(h)
            if i < len(self.downs):
                h = self.downs[i](h)
        weight = F.adaptive_avg_pool2d(visible, h.shape[-2:])
        return (h.float() * weight).sum((-2, -1)) / weight.sum((-2, -1)).clamp_min(1e-6)

    def forward_views(self, views: list[torch.Tensor], masks: list[torch.Tensor]):
        weights = torch.stack([m.mean((-2, -1)) for m in masks])
        weights = weights / weights.sum(0).clamp_min(1e-6)
        encoded = [self.head_norm(self.encode_one(x, m)) for x, m in zip(views, masks, strict=True)]
        fd = self.drop((torch.stack(encoded) * weights).sum(0))
        return self.fc(fd), self.dmg_head(fd)


@torch.no_grad()
def eval_split(model: nn.Module, loader, arm: str, device: torch.device, multiview: bool = False, yaws=(0.0, 0.0, 0.0), shuffle_geom: bool = False) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    hits1, hits5, grades, confs = [], [], [], []
    t0 = time.perf_counter()
    for xb, cls_t, g_t in loader:
        xb = xb.to(device, dtype=torch.float32)
        if shuffle_geom:
            perm = torch.randperm(xb.shape[0], device=device)
            xb = xb.clone()
            xb[:, 1:] = xb[perm, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if multiview:
                xin = build_rake_input_gpu(xb, "P5_O1_Raking4")
                d_rel = xb[:, 1:2].float()
                vs, ws = [], []
                for yw in yaws:
                    xv, mv = project_ortho_yaw_gpu(xin, d_rel, yw)
                    vs.append(xv)
                    ws.append(mv)
                logits, _ = model.forward_views(vs, ws)
            else:
                xin = build_rake_input_gpu(xb, arm)
                logits, _ = model(xin)
        pr = torch.softmax(logits.float(), dim=-1)
        conf_v, top5 = torch.topk(pr, k=5, dim=-1)
        gt = cls_t.to(device)
        hits1.append((top5[:, 0] == gt).cpu().numpy())
        hits5.append((top5 == gt.unsqueeze(1)).any(dim=1).cpu().numpy())
        grades.append(g_t.numpy())
        confs.append(conf_v[:, 0].cpu().numpy())
    dt = time.perf_counter() - t0
    h1 = np.concatenate(hits1)
    h5 = np.concatenate(hits5)
    gr = np.concatenate(grades)
    cf = np.concatenate(confs)
    dmg = gr > 0
    sev = gr == 3
    med = gr == 2
    lgt = gr == 1
    out = {
        "n": int(len(h1)),
        "all": round(100.0 * float(h1.mean()), 3),
        "all_top5": round(100.0 * float(h5.mean()), 3),
        "dmg": round(100.0 * float(h1[dmg].mean()), 3),
        "light": round(100.0 * float(h1[lgt].mean()), 3),
        "med": round(100.0 * float(h1[med].mean()), 3),
        "severe": round(100.0 * float(h1[sev].mean()), 3),
        "dmg_top5": round(100.0 * float(h5[dmg].mean()), 3),
        "aurc_dmg": round(s3o._aurc(h1[dmg].astype(np.float32), cf[dmg]), 5),
        "sel_score": round(100.0 * (0.6 * float(h1[dmg].mean()) + 0.4 * float(h1.mean())), 4),
        "ms_per_1k": round(1000.0 * dt / max(1, len(h1)) * 1000.0, 1),
    }
    return out, h1, gr, cf


def bootstrap_delta(h_a: np.ndarray, h_b: np.ndarray, page_ids: np.ndarray, mask: np.ndarray, n_boot: int = 2000) -> dict:
    rng = np.random.default_rng(42)
    uniq = np.unique(page_ids[mask])
    by_p = {p: (h_a[mask & (page_ids == p)].sum(), h_b[mask & (page_ids == p)].sum(), int((mask & (page_ids == p)).sum())) for p in uniq}
    arr = np.array([by_p[p] for p in uniq], dtype=np.float64)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(arr), size=len(arr))
        s = arr[idx].sum(0)
        deltas.append(100.0 * (s[0] - s[1]) / max(1.0, s[2]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    obs = 100.0 * float(h_a[mask].mean() - h_b[mask].mean())
    wins = int((h_a[mask] & (~h_b[mask])).sum())
    losses = int(((~h_a[mask]) & h_b[mask]).sum())
    return {"delta_pp": round(obs, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)], "wins": wins, "losses": losses}


def train_single_view(
    arm: str,
    in_ch: int,
    train_dl,
    val_dl,
    vocab: list[str],
    out_dir: Path,
    device: torch.device,
    epochs: int = 16,
    base_state: dict | None = None,
) -> tuple[dict, Path]:
    set_seed(42)
    model = s3o.Stele3DOCRNet(in_ch=in_ch, num_classes=len(vocab)).to(device)
    if base_state is not None:
        sd = model.state_dict()
        copied = 0
        for k, v in base_state.items():
            if k in sd and sd[k].shape == v.shape:
                sd[k] = v.clone()
                copied += 1
        model.load_state_dict(sd)
        print(f"  [{arm}] Copied {copied} matching layers from shared base init", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_dl), eta_min=1e-5)
    t0 = time.perf_counter()
    best_sel = -1.0
    best_ep = 0
    best_val = {}
    ckpt_path = out_dir / f"{arm}_best.pt"
    log = []
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for xb, cls_t, g_t in train_dl:
            xb = xb.to(device, dtype=torch.float32, non_blocking=True)
            gt = cls_t.to(device, non_blocking=True)
            gg = g_t.to(device, non_blocking=True)
            xin = build_rake_input_gpu(xb, arm)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, dg = model(xin)
                loss = F.cross_entropy(lg, gt, label_smoothing=0.05) + 0.15 * F.cross_entropy(dg, gg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.detach().item())
            n_b += 1
        vm, _, _, _ = eval_split(model, val_dl, arm, device)
        el = time.perf_counter() - t0
        log.append({"ep": ep, "loss": round(tot_loss / max(1, n_b), 4), **vm})
        if vm["sel_score"] > best_sel:
            best_sel = vm["sel_score"]
            best_ep = ep
            best_val = vm
            torch.save({"model": model.state_dict(), "arm": arm, "in_ch": in_ch, "epoch": ep, "val": vm}, ckpt_path)
        print(f"  [{arm}] ep={ep:2d}/{epochs} ({el:.0f}s) | loss={tot_loss/max(1,n_b):.4f} | val2 all={vm['all']:.2f}% dmg={vm['dmg']:.2f}% sev={vm['severe']:.2f}% sel={vm['sel_score']:.2f}%{' *' if ep==best_ep else ''}", flush=True)
    return {"arm": arm, "in_ch": in_ch, "epochs": epochs, "best_ep": best_ep, "best_val2": best_val, "train_s": round(time.perf_counter() - t0, 1), "history": log}, ckpt_path


def train_multiview(
    arm: str,
    yaws: tuple[float, float, float],
    init_ckpt: Path,
    train_dl,
    val_dl,
    vocab: list[str],
    out_dir: Path,
    device: torch.device,
    epochs: int = 8,
) -> tuple[dict, Path]:
    set_seed(42)
    ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    model = MultiViewSteleOCR(in_ch=8, num_classes=len(vocab)).to(device)
    model.load_state_dict(ck["model"])

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_dl), eta_min=1e-5)
    t0 = time.perf_counter()
    best_sel = -1.0
    best_ep = 0
    best_val = {}
    ckpt_path = out_dir / f"{arm}_best.pt"
    log = []
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for xb, cls_t, g_t in train_dl:
            xb = xb.to(device, dtype=torch.float32, non_blocking=True)
            gt = cls_t.to(device, non_blocking=True)
            gg = g_t.to(device, non_blocking=True)
            xin = build_rake_input_gpu(xb, "P5_O1_Raking4")
            d_rel = xb[:, 1:2].float()
            vs, ws = [], []
            for yw in yaws:
                xv, mv = project_ortho_yaw_gpu(xin, d_rel, yw)
                vs.append(xv)
                ws.append(mv)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, dg = model.forward_views(vs, ws)
                loss = F.cross_entropy(lg, gt, label_smoothing=0.05) + 0.15 * F.cross_entropy(dg, gg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.detach().item())
            n_b += 1
        vm, _, _, _ = eval_split(model, val_dl, arm, device, multiview=True, yaws=yaws)
        el = time.perf_counter() - t0
        log.append({"ep": ep, "loss": round(tot_loss / max(1, n_b), 4), **vm})
        if vm["sel_score"] > best_sel:
            best_sel = vm["sel_score"]
            best_ep = ep
            best_val = vm
            torch.save({"model": model.state_dict(), "arm": arm, "yaws": list(yaws), "epoch": ep, "val": vm}, ckpt_path)
        print(f"  [{arm}] ep={ep:2d}/{epochs} ({el:.0f}s) | loss={tot_loss/max(1,n_b):.4f} | val2 all={vm['all']:.2f}% dmg={vm['dmg']:.2f}% sev={vm['severe']:.2f}% sel={vm['sel_score']:.2f}%{' *' if ep==best_ep else ''}", flush=True)
    return {"arm": arm, "yaws": list(yaws), "epochs": epochs, "best_ep": best_ep, "best_val2": best_val, "train_s": round(time.perf_counter() - t0, 1), "history": log}, ckpt_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--mode", choices=["m0_and_sv", "multiview", "frozen_eval"], default="m0_and_sv")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--mv-epochs", type=int, default=8)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((OLD_OCR_DIR / "vocab.json").read_text(encoding="utf-8"))
    c2i = {c: i for i, c in enumerate(vocab)}

    pages_meta = json.loads((REAL_BANK / "pages.json").read_text(encoding="utf-8"))
    tr_stems = [r["stem"] for r in pages_meta if r["split"] == "train"]
    va_stems = [r["stem"] for r in pages_meta if r["split"] == "val"]
    te_stems = [r["stem"] for r in pages_meta if r["split"] == "test"]
    hsr_stems = [r["page_id"] for r in json.loads((HSR_ROOT / "inputs.json").read_text(encoding="utf-8"))]

    print(f"[RakeOCR] mode={args.mode} cache={args.cache_dir} | tr={len(tr_stems)} va={len(va_stems)} te={len(te_stems)} hsr={len(hsr_stems)}", flush=True)

    va_pages, va_samp = s3o.preload_pages_and_samples(va_stems, IMG_DIR, args.cache_dir / "val", LABELS_DIR, c2i)
    va_ds = s3o.MultiLightCharDataset(va_pages, va_samp, img_size=96, train=False)
    va_dl = torch.utils.data.DataLoader(va_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
    va_pids = np.array([s[0] for s in va_samp])

    if args.mode == "m0_and_sv":
        # M0 diagnostic: evaluate old frozen O1 on NEW unified P5 val2 cache (zero retraining!)
        ck_old = torch.load(OLD_OCR_DIR / "O1_3D_Raking4_best.pt", map_location="cpu", weights_only=False)
        m_old = s3o.Stele3DOCRNet(in_ch=8, num_classes=len(vocab)).to(device).eval()
        m_old.load_state_dict(ck_old["model"])
        m0_norm, h_m0, gr_m0, _ = eval_split(m_old, va_dl, "P5_O1_Raking4", device)
        m0_shuf, _, _, _ = eval_split(m_old, va_dl, "P5_O1_Raking4", device, shuffle_geom=True)
        print(f"=== [M0 Frozen O1 on unified P5 val2] all={m0_norm['all']:.2f}% dmg={m0_norm['dmg']:.2f}% sev={m0_norm['severe']:.2f}% | geom_shuffled all={m0_shuf['all']:.2f}% dmg={m0_shuf['dmg']:.2f}% sev={m0_shuf['severe']:.2f}% ===", flush=True)
        del m_old
        torch.cuda.empty_cache()

        tr_pages, tr_samp = s3o.preload_pages_and_samples(tr_stems, IMG_DIR, args.cache_dir / "train", LABELS_DIR, c2i)
        tr_samp = [s for s in tr_samp if s[5] >= 0]
        print(f"[RakeOCR] Train samples (in-vocab): {len(tr_samp)}", flush=True)
        tr_ds = s3o.MultiLightCharDataset(tr_pages, tr_samp, img_size=96, train=True)
        tr_dl = torch.utils.data.DataLoader(tr_ds, batch_size=256, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

        # Shared base init across matching ConvNeXt layers
        set_seed(42)
        base_init = s3o.Stele3DOCRNet(in_ch=8, num_classes=len(vocab)).state_dict()
        results = {"M0_frozen_O1_p5_val2": m0_norm, "M0_frozen_O1_p5_geom_shuffled": m0_shuf, "arms": {}}
        hits_by_arm = {}
        for arm, in_ch in (("O0_2D_Y", 1), ("P5_O1_Raking4", 8), ("P5_NoLight", 4), ("P5_DupD4", 8)):
            rec, ck = train_single_view(arm, in_ch, tr_dl, va_dl, vocab, args.out_dir, device, epochs=args.epochs, base_state=base_init)
            m = s3o.Stele3DOCRNet(in_ch=in_ch, num_classes=len(vocab)).to(device).eval()
            m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"])
            vm, hv, grv, _ = eval_split(m, va_dl, arm, device)
            if in_ch > 1:
                v_sh, _, _, _ = eval_split(m, va_dl, arm, device, shuffle_geom=True)
                rec["val2_geom_shuffled"] = v_sh
            hits_by_arm[arm] = hv
            results["arms"][arm] = rec
            del m
            torch.cuda.empty_cache()

        # Paired 2,000-bootstrap CIs on val2
        dmg_m = gr_m0 > 0
        sev_m = gr_m0 == 3
        results["bootstrap_val2"] = {
            "P5_O1_vs_O0_sev": bootstrap_delta(hits_by_arm["P5_O1_Raking4"], hits_by_arm["O0_2D_Y"], va_pids, sev_m),
            "P5_O1_vs_O0_dmg": bootstrap_delta(hits_by_arm["P5_O1_Raking4"], hits_by_arm["O0_2D_Y"], va_pids, dmg_m),
            "P5_O1_vs_DupD4_sev": bootstrap_delta(hits_by_arm["P5_O1_Raking4"], hits_by_arm["P5_DupD4"], va_pids, sev_m),
            "P5_NoLight_vs_O0_sev": bootstrap_delta(hits_by_arm["P5_NoLight"], hits_by_arm["O0_2D_Y"], va_pids, sev_m),
        }
        (args.out_dir / "sv_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("=== [RakeOCR SV DONE] ===", json.dumps(results["bootstrap_val2"]), flush=True)

    elif args.mode == "multiview":
        verify_ortho_projection(device)
        tr_pages, tr_samp = s3o.preload_pages_and_samples(tr_stems, IMG_DIR, args.cache_dir / "train", LABELS_DIR, c2i)
        tr_samp = [s for s in tr_samp if s[5] >= 0]
        tr_ds = s3o.MultiLightCharDataset(tr_pages, tr_samp, img_size=96, train=True)
        tr_dl = torch.utils.data.DataLoader(tr_ds, batch_size=128, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
        init_ck = args.out_dir / "P5_O1_Raking4_best.pt"
        out = {}
        hits = {}
        for arm, yaws in (("MV_3xFrontal", (0.0, 0.0, 0.0)), ("MV_3View_15", (-15.0, 0.0, 15.0))):
            rec, ck = train_multiview(arm, yaws, init_ck, tr_dl, va_dl, vocab, args.out_dir, device, epochs=args.mv_epochs)
            m = MultiViewSteleOCR(in_ch=8, num_classes=len(vocab)).to(device).eval()
            m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"])
            _, hv, grv, _ = eval_split(m, va_dl, arm, device, multiview=True, yaws=yaws)
            hits[arm] = hv
            out[arm] = rec
        out["bootstrap_val2_3View_vs_3xFrontal_sev"] = bootstrap_delta(hits["MV_3View_15"], hits["MV_3xFrontal"], va_pids, grv == 3)
        out["bootstrap_val2_3View_vs_3xFrontal_dmg"] = bootstrap_delta(hits["MV_3View_15"], hits["MV_3xFrontal"], va_pids, grv > 0)
        (args.out_dir / "mv_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("=== [RakeOCR MV DONE] ===", json.dumps(out["bootstrap_val2_3View_vs_3xFrontal_sev"]), flush=True)

    elif args.mode == "frozen_eval":
        te_pages, te_samp = s3o.preload_pages_and_samples(te_stems, IMG_DIR, args.cache_dir / "test", LABELS_DIR, c2i)
        te_ds = s3o.MultiLightCharDataset(te_pages, te_samp, img_size=96, train=False)
        te_dl = torch.utils.data.DataLoader(te_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
        hsr_pages, hsr_samp = s3o.preload_pages_and_samples(hsr_stems, HSR_ROOT / "image_inputs", args.cache_dir / "hsr50", LABELS_DIR, c2i, is_hsr_png=True)
        hsr_ds = s3o.MultiLightCharDataset(hsr_pages, hsr_samp, img_size=96, train=False)
        hsr_dl = torch.utils.data.DataLoader(hsr_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
        out = {}
        for arm, in_ch, mv, yaws in (
            ("O0_2D_Y", 1, False, ()),
            ("P5_O1_Raking4", 8, False, ()),
            ("P5_NoLight", 4, False, ()),
            ("P5_DupD4", 8, False, ()),
            ("MV_3xFrontal", 8, True, (0.0, 0.0, 0.0)),
            ("MV_3View_15", 8, True, (-15.0, 0.0, 15.0)),
        ):
            ck_p = args.out_dir / f"{arm}_best.pt"
            if not ck_p.exists():
                continue
            cls = MultiViewSteleOCR if mv else s3o.Stele3DOCRNet
            m = cls(in_ch=in_ch, num_classes=len(vocab)).to(device).eval()
            m.load_state_dict(torch.load(ck_p, map_location="cpu", weights_only=False)["model"])
            te_m, _, _, _ = eval_split(m, te_dl, arm, device, multiview=mv, yaws=yaws)
            hsr_m, _, _, _ = eval_split(m, hsr_dl, arm, device, multiview=mv, yaws=yaws)
            out[arm] = {"test21": te_m, "hsr50": hsr_m}
            print(f"[FROZEN EVAL {arm:14s}] test21 all={te_m['all']:.2f}% dmg={te_m['dmg']:.2f}% S={te_m['severe']:.2f}% | hsr50 all={hsr_m['all']:.2f}% dmg={hsr_m['dmg']:.2f}% S={hsr_m['severe']:.2f}%", flush=True)
        (args.out_dir / "frozen_test_hsr_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
