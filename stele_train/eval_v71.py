"""V7.1 Evaluation suite: fixed_sim, OOD holdout, non-text phantoms, multi-ink, and real galleries.

The locked 490-page reader requires a frozen checkpoint and refuses smoke runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .common import digest, dump, key, read
from .damage import shade
from .geometry import scene, scene_native_sheet
from .kai_bank import KaiBank
from .real_full_bank import RealFullBank
from .rubbing_cpu import view_recipe
from .rubbing_torch import Renderer, observe
from .sampler import sample
from .train_pair import crop, nuisance_batch_torch
from .yd_net import height_metrics, real_obs_loss


def build_phantoms(size: int = 256) -> list[dict]:
    """Non-text geometric test phantoms (V7.1 §8.2) testing pure 3D geometry vs OCR shortcuts."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    nx = (xx - size / 2.0) / (size / 2.0)
    ny = (yy - size / 2.0) / (size / 2.0)
    rr = np.sqrt(nx * nx + ny * ny)
    out = []

    def add(name: str, h: np.ndarray, extra_fade: np.ndarray | None = None):
        out.append({"name": name, "H": h.astype(np.float32), "fade": extra_fade})

    add("plane", np.zeros((size, size), np.float32))
    add("step", np.where(nx > 0.0, -0.75, 0.0).astype(np.float32))
    add(
        "v_groove",
        (-np.clip(1.0 - np.abs(nx) / 0.16, 0.0, 1.0) * 1.0).astype(np.float32),
    )
    add(
        "u_groove",
        (
            -np.where(
                np.abs(ny) < 0.14, np.sqrt(np.clip(1.0 - (ny / 0.14) ** 2, 0, 1)), 0.0
            )
            * 0.95
        ).astype(np.float32),
    )
    add(
        "wide_pit",
        (-(np.clip(1.0 - rr / 0.42, 0.0, 1.0) ** 0.4) * 0.85).astype(np.float32),
    )
    add(
        "flat_trench",
        (-((np.abs(nx) < 0.22) & (np.abs(ny) < 0.55)).astype(np.float32) * 0.90).astype(
            np.float32
        ),
    )
    diag = np.abs(nx * 0.707 + ny * 0.707)
    add(
        "diagonal_crack", (-(diag < 0.025).astype(np.float32) * 1.15).astype(np.float32)
    )
    # Pure ink blotch on flat stone: geometry is ZERO, tests ink-to-depth hallucination!
    ink_spot = np.exp(-((rr / 0.30) ** 2)).astype(np.float32) * 0.85
    add("pure_ink_spot", np.zeros((size, size), np.float32), extra_fade=ink_spot)
    return out


@torch.no_grad()
def _render_single(
    renderer: Renderer,
    hd_np: np.ndarray,
    meta: dict,
    cr_state: dict | None,
    size: int,
    device: torch.device,
    view: int = 0,
    seed_torch: int = 1234,
    scales: tuple[int, ...] = (7, 21),
    extra_fade: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_t = torch.from_numpy(np.ascontiguousarray(hd_np)).to(device)[None, None].float()
    n = h_t.shape[-1]
    ovr = None
    if cr_state is not None:
        ovr = cr_state
    rec = view_recipe(meta, view, ovr)
    torch.manual_seed(seed_torch + view * 131)
    kw, mass, sheet, _ = nuisance_batch_torch([rec], n, device)
    if extra_fade is not None:
        ef = torch.from_numpy(extra_fade).to(device)[None, None].float()
        if ef.shape[-1] != n:
            ef = torch.nn.functional.pad(ef, ((n - size) // 2,) * 4)
        mass = mass * (1.0 - ef.clamp(0.0, 0.98))
    gap = renderer.gap(h_t, size, scales=scales)
    img_full, _ = observe(gap, ink=mass, paper=sheet, **kw)
    return crop(img_full, size), crop(h_t, size)


@torch.no_grad()
def evaluate_phantom_suite(
    model: torch.nn.Module,
    renderer: Renderer,
    cr_state: dict | None,
    size: int,
    device: torch.device,
    scales: tuple[int, ...] = (7, 21),
    parent_size: int | None = None,
    native_scale: bool = False,
) -> dict:
    phantoms = build_phantoms(size)
    spacing = 1.0 if native_scale else 128.0 / round(0.68 * size)
    per_item = {}
    maes, ndegs = [], []
    # Pad phantoms to parent_size with edge replication so R1s has clean halo
    pad = 64 if parent_size is None else (parent_size - size) // 2
    for idx, ph in enumerate(phantoms):
        h_pad = np.pad(ph["H"], pad, mode="edge")
        meta = {
            "scene_id": f"phantom/{idx}",
            "split": "val",
            "seed": 20261223,
            "theta_g": {"mode": "spall"},
        }
        img, h_gt = _render_single(
            renderer,
            h_pad,
            meta,
            cr_state,
            size,
            device,
            seed_torch=5000 + idx * 17,
            scales=scales,
            extra_fade=ph["fade"],
        )
        d_gt = -h_gt
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            pred = model(img, torch.ones_like(img), None)
        m = height_metrics(pred["D"], d_gt, spacing)
        per_item[ph["name"]] = m
        maes.append(m["mae"])
        ndegs.append(m["normal_deg"])
    return {
        "mae": float(np.mean(maes)),
        "normal_deg": float(np.mean(ndegs)),
        "pure_ink_spot_mae": float(per_item["pure_ink_spot"]["mae"]),
        "per_phantom": per_item,
    }


@torch.enable_grad()
def constrained_inverse(img, renderer, cr, scales, steps=12):
    """A fixed-budget observation-only baseline with a weak total variation prior."""
    size = img.size(-1)
    d = img.clone().requires_grad_()
    opt = torch.optim.Adam([d], lr=0.04)
    for _ in range(steps):
        h = -torch.nn.functional.pad(d, (64,) * 4, mode="replicate")
        y = renderer(h, size=size, scales=scales, **cr)["I"]
        tv = sum(d.diff(dim=k).abs().mean() for k in (-1, -2))
        loss = (y - img).abs().mean() + 0.015 * tv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            d.clamp_(-0.3, 2.5)
    return d.detach()


@torch.no_grad()
def evaluate_synth_split(
    model: torch.nn.Module,
    renderer: Renderer,
    kai: KaiBank,
    cr_state: dict | None,
    cg_state: dict | None,
    size: int,
    device: torch.device,
    operator: str = "v3",
    n_samples: int = 64,
    scales: tuple[int, ...] = (7, 21),
    multi_ink_views: int = 1,
    split: str = "val",
    parent_size: int | None = None,
    native_scale: bool = False,
) -> dict:
    modes = ("clean", "ink_only", "shallow", "spall", "crack", "composite")
    maes, rmses, grads, ndegs, inv_maes, consistency = [], [], [], [], [], []
    rng = np.random.default_rng(7001 if operator == "v3" else 7002)
    spacing = 1.0 if native_scale else 128.0 / round(0.68 * size)

    strata = {}
    depth_bins = {}
    constrained = []
    for i in range(n_samples):
        mode = modes[i % len(modes)]
        ovr = None
        if cg_state is not None and mode not in ("clean", "ink_only"):
            ovr = sample(cg_state, rng, 1)[0][0]
        if native_scale:
            s = scene_native_sheet(
                kai,
                f"v71-eval-{operator}/{i}",
                roi_size=size,
                parent_size=parent_size or (size + 96),
                split=split,
                mode=mode,
                operator=operator,
                overrides=ovr,
                background=False,
            )
        else:
            s = scene(
                kai,
                f"v71-eval-{operator}/{i}",
                size,
                split,
                mode=mode,
                operator=operator,
                overrides=ovr,
                background=False,
            )
        preds_d = []
        for v in range(multi_ink_views):
            img, h_gt = _render_single(
                renderer,
                s["Hd"],
                s["meta"],
                cr_state,
                size,
                device,
                view=v,
                seed_torch=8000 + i * 31,
                scales=scales,
            )
            d_gt = -h_gt
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                pred = model(img, torch.ones_like(img), None)
            preds_d.append(pred["D"].float())
            if v == 0:
                m = height_metrics(pred["D"], d_gt, spacing)
                strata.setdefault(mode, []).append(m["mae"])
                depth = s["meta"]["theta_g"]["depth"]
                bin_id = "zero" if not depth else "shallow" if depth < 0.4 else "deep"
                depth_bins.setdefault(bin_id, []).append(m["mae"])
                if multi_ink_views >= 3 and cr_state:
                    baseline = constrained_inverse(img, renderer, cr_state, scales)
                    constrained.append(float((baseline - d_gt).abs().mean()))
                maes.append(m["mae"])
                rmses.append(m["rmse"])
                grads.append(m["grad_l1"])
                ndegs.append(m["normal_deg"])
                # Inverted-grayscale naive baseline (fixed norm)
                naive_d = img.float() * 1.1
                inv_maes.append(float((naive_d - d_gt).abs().mean().item()))
        if multi_ink_views > 1:
            diffs = [
                (preds_d[0] - preds_d[k]).abs().mean().item()
                for k in range(1, multi_ink_views)
            ]
            consistency.append(float(np.mean(diffs)))

    out = {
        "operator": operator,
        "split": split,
        "maes": maes,
        "by_depth": {k: float(np.mean(v)) for k, v in depth_bins.items()},
        "by_mode": {k: float(np.mean(v)) for k, v in strata.items()},
        "n": n_samples,
        "mae": float(np.mean(maes)),
        "rmse": float(np.mean(rmses)),
        "grad_l1": float(np.mean(grads)),
        "normal_deg": float(np.mean(ndegs)),
        "naive_inv_gray_mae": float(np.mean(inv_maes)),
    }
    if constrained:
        out["constrained_R_mae"] = float(np.mean(constrained))
    if consistency:
        out["multi_ink_mae_diff"] = float(np.mean(consistency))
    return out


@torch.no_grad()
def evaluate_real_split(
    model: torch.nn.Module,
    renderer: Renderer,
    rb: RealFullBank,
    split: str,
    size: int,
    parent_size: int,
    device: torch.device,
    out_gallery: Path | None = None,
    n_samples: int = 32,
    gallery_rows: int = 8,
    scales: tuple[int, ...] = (7, 21),
    seed: int = 9473,
    allow_final_test: bool = False,
    native_scale: bool = False,
) -> dict:
    if split == "final_test" and not allow_final_test:
        raise PermissionError("real490 final_test is locked until P6")
    if split == "final_test":
        raise ValueError("use evaluate_real490_locked() for real490")

    obs_list, spike_list, edge_list = [], [], []
    gallery_panels = []
    per_page = {}
    coverage = []
    spacing = 1.0 if native_scale else 128.0 / round(0.68 * size)
    bs = 4 if native_scale else 8
    sampler_fn = rb.sample_native_patch_batch if native_scale else rb.sample_parent_batch
    for s in range(0, n_samples, bs):
        cur = min(bs, n_samples - s)
        p_img, p_val, r_img, r_val, _ctx, ids = sampler_fn(
            split,
            seed + s * 17,
            cur,
            parent_size=parent_size,
            roi_size=size,
            device=device,
            kinds=("intact", "partial", "severe"),
        )
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            pred = model(p_img, p_val)
        _loss, parts, y_hat = real_obs_loss(pred, r_img, r_val, renderer, scales=scales)
        coverage.extend(r_val.mean((-3, -2, -1)).tolist())
        l1 = ((r_img - y_hat).abs() * r_val).sum((-3, -2, -1)) / r_val.sum(
            (-3, -2, -1)
        ).clamp_min(1)
        for idx, err in zip(ids, l1.tolist()):
            page = rb.pages[int(rb.page_idx[idx])]["stem"]
            per_page.setdefault(page, []).append(err)
        obs_list.extend([parts["obs"]] * cur)
        spike_list.append(parts["spikes"])
        edge_list.append(parts["edge_touch"])

        if out_gallery is not None and len(gallery_panels) < gallery_rows:
            a = (parent_size - size) // 2
            d_roi = pred["D"][..., a : a + size, a : a + size]
            rgb, _ = shade(-d_roi, spacing)
            depth_vis = (0.85 - d_roi / 3.0).clamp(0.0, 1.0)
            res_vis = (r_img - y_hat).abs().clamp(0.0, 1.0)
            for j in range(cur):
                if len(gallery_panels) >= gallery_rows:
                    break
                row = torch.cat(
                    [
                        r_img[j].expand(3, -1, -1),
                        y_hat[j].expand(3, -1, -1),
                        res_vis[j].expand(3, -1, -1),
                        depth_vis[j].expand(3, -1, -1),
                        rgb[j],
                    ],
                    dim=-1,
                )
                gallery_panels.append(row)

    if out_gallery is not None and gallery_panels:
        grid = torch.cat(gallery_panels, dim=-2)
        Image.fromarray(
            (grid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        ).save(out_gallery)

    return {
        "split": split,
        "n": n_samples,
        "real_obs_err": float(np.mean(obs_list)),
        "spikes": float(np.mean(spike_list)),
        "eta_edge_touch": float(np.mean(edge_list)),
        "roi_coverage": float(np.mean(coverage)),
        "page_mae": {k: float(np.mean(v)) for k, v in per_page.items()},
    }


@torch.no_grad()
def evaluate_real490_locked(out, model, renderer, rb, device, scales):
    """One deterministic annotated ROI per locked page, after checkpoint freeze only."""
    schedule = read(out / "schedule.json")
    cfg = schedule["config"]
    freeze = read(out / "final/frozen.json")
    file = Path(cfg["data"]["real490_inputs"])
    if (
        schedule["smoke"]
        or digest(file) != rb.manifest["excluded_sha"]
        or freeze["weights"] != digest(out / "final/yd_ema.pt")
    ):
        raise PermissionError("test unlock requires the frozen run identity")
    result = out / "eval/locked490.json"
    if result.exists():
        return read(result)
    import cv2

    from .real_full_bank import _crop_patch

    pages = read(file)
    size = cfg["renderer"]["central_roi"]
    parent = cfg["renderer"]["parent_crop"]
    native_scale = bool(cfg["renderer"].get("native_scale", False))
    a = (parent - size) // 2
    records = []
    bs490 = 4 if native_scale else 8
    for offset in range(0, len(pages), bs490):
        batch = pages[offset : offset + bs490]
        cache = out / "eval/locked490" / f"{offset:04d}.json"
        if cache.exists():
            records.extend(read(cache))
            continue
        images = []
        ids = []
        for item in batch:
            stem = item["page_id"]
            path = Path(item["image_path"])
            im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if im is None or path.stem != stem:
                raise ValueError(f"bad held-out image {stem}")
            label = Path(rb.manifest["source"]) / "labels" / f"{stem}.json"
            chars = read(label)["chars"] if label.exists() else []
            boxes = [
                tuple(round(float(c[k])) for k in ("x", "y", "w", "h")) for c in chars
            ]
            eligible = [
                (x + w // 2, y + h // 2, max(24, round(max(w, h) / 0.68)))
                for x, y, w, h in boxes
                if min(w, h) >= 14
                and min(x, y) >= 0
                and x + w <= im.shape[1]
                and y + h <= im.shape[0]
                and 0.45 <= w / h <= 2.2
            ]
            if eligible:
                cx, cy, side = eligible[key(stem, "locked490") % len(eligible)]
            else:
                cy, cx = im.shape[0] // 2, im.shape[1] // 2
                side = min(im.shape) // 8
            if native_scale:
                ph, pw = im.shape
                p_half = parent // 2
                if pw >= parent:
                    cx = int(np.clip(cx, p_half, pw - p_half))
                if ph >= parent:
                    cy = int(np.clip(cy, p_half, ph - p_half))
                images.append(_crop_patch(im, cx, cy, parent, parent))
                crop_side = parent
            else:
                crop_side = round(side * parent / size)
                images.append(_crop_patch(im, cx, cy, crop_side, parent))
            ids.append(
                {
                    "page": stem,
                    "center": [cx, cy],
                    "side": crop_side,
                    "center_fallback": not eligible,
                }
            )
        img, valid = [
            torch.from_numpy(np.stack(x)).to(device)[:, None].float() / 255
            for x in zip(*images)
        ]
        roi = (..., slice(a, a + size), slice(a, a + size))
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            pred = model(img, valid)
        _, _, recon = real_obs_loss(pred, img[roi], valid[roi], renderer, scales=scales)
        err = ((recon - img[roi]).abs() * valid[roi]).sum((-3, -2, -1)) / valid[
            roi
        ].sum((-3, -2, -1)).clamp_min(1)
        for row, val, cov in zip(
            ids, err.tolist(), valid[roi].mean((-3, -2, -1)).tolist()
        ):
            row.update(obs_l1=val, coverage=cov)
        dump(cache, ids)
        records.extend(ids)
    if len({r["page"] for r in records}) != 490:
        raise ValueError("locked page count")
    from .protocol_v71 import bootstrap

    summary = bootstrap([r["obs_l1"] for r in records])
    summary["center_fallback_count"] = sum(r["center_fallback"] for r in records)
    dump(result, summary)
    return summary


@torch.no_grad()
def blind_panels(
    out,
    rb,
    model,
    device,
    size,
    parent_size,
    smoke,
    *,
    include_candidate=True,
    native_scale=False,
):
    """Compare raking light and depth on the same val crops without model names."""
    folder = out / "eval/blind"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(71329)
    a = (parent_size - size) // 2
    spacing = 1.0 if native_scale else 128.0 / round(0.68 * size)
    sampler_fn = rb.sample_native_patch_batch if native_scale else rb.sample_parent_batch
    for pair, (left, right) in enumerate(
        [("A", "B"), ("B-cont", "C"), ("C-pair", "C-joint")]
    ):
        if right == "C" and not include_candidate:
            continue
        count = 2 if smoke else 32
        x, mask, obs, _, _, ids = sampler_fn(
            "val", 712 + pair, count, parent_size, size, device
        )
        panels = []
        for arm in (left, right):
            model.load_state_dict(
                torch.load(
                    out / "yd" / arm / "final.pt", map_location="cpu", weights_only=True
                )["ema"]
            )
            d = torch.cat(
                [model(x[j : j + 4], mask[j : j + 4])["D"] for j in range(0, count, 4)]
            )[:, :, a : a + size, a : a + size]
            light, _ = shade(-d, spacing)
            panels.append(
                torch.cat([(0.85 - d / 3).clamp(0, 1).expand(-1, 3, -1, -1), light], -2)
            )
        for j, idx in enumerate(ids):
            first = int(rng.integers(2))
            image = torch.cat(
                [
                    obs[j].expand(3, -1, -1).repeat(1, 2, 1),
                    panels[first][j],
                    panels[1 - first][j],
                ],
                -1,
            )
            name = f"{len(rows):03}.png"
            Image.fromarray((image * 255).byte().permute(1, 2, 0).cpu().numpy()).save(
                folder / name
            )
            rows.append(
                {
                    "file": name,
                    "left": (left, right)[first],
                    "right": (left, right)[1 - first],
                    "index": idx,
                }
            )
    dump(out / "eval/blind_key.json", rows)
