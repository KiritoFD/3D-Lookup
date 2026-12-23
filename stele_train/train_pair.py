"""Matched synthetic batches for A1/A2/A3 and replay."""

import numpy as np
import torch
from torch.nn import functional as F

from .common import SEED, key
from .rubbing_cpu import nuisance, render, view_recipe
from .sampler import sample


def recipes(start, stop, seed=SEED, state=None, replay=0.35):
    for index in range(start, stop):
        rng = np.random.default_rng(key(seed, "distribution", index))
        use = bool(state and rng.random() >= replay)
        kwargs = {"scene_id": index, "seed": seed}
        if use and state.get("Cg"):
            kwargs["overrides"] = sample(state["Cg"], rng, 1)[0][0]
        yield kwargs


def rub_params(meta, view, state=None, replay=0.35):
    seed = meta["seed"]
    i = meta["scene_id"]
    if (
        state
        and state.get("Cr")
        and np.random.default_rng(key(seed, "distribution", i)).random() >= replay
    ):
        rng = np.random.default_rng(key(seed, "Cr", i, view))
        return sample(state["Cr"], rng, 1)[0][0]
    return None


def crop(x, size):
    a = (x.size(-1) - size) // 2
    return x[..., a : a + size, a : a + size]


def tensor(arr, device):
    return torch.from_numpy(np.ascontiguousarray(arr)).to(
        device=device, dtype=torch.float32
    )


_REAL_CHOICE_CACHE: dict[tuple[int, str], list[int]] = {}


def _field_torch(b: int, n_canvas: int, scale: float, device: torch.device) -> torch.Tensor:
    """Vectorized GPU equivalent of simulator_v3._field."""
    n = max(3, round(n_canvas / max(0.5, 2.0 * scale)))
    raw = torch.randn(b, 1, n, n, device=device, dtype=torch.float32)
    up = F.interpolate(raw, size=(n_canvas, n_canvas), mode="bicubic", align_corners=False)
    return (up - up.mean((-2, -1), keepdim=True)) / up.std((-2, -1), keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def nuisance_batch_torch(recipes_: list[dict], n: int, device: torch.device):
    """Vectorized GPU nuisance synthesis matching rubbing_cpu.nuisance distribution."""
    b = len(recipes_)
    kw = {}
    for k in (
        "black",
        "gamma",
        "stain",
        "tau",
        "temp",
        "psf",
        "ink",
        "uneven",
        "fade",
        "paper",
        "dry_thresh",
        "dry_sharp",
    ):
        vals = [
            float(
                r["theta_capture"][k]
                if k in ("psf", "gamma")
                else r["theta_r"].get(k, 0.45 if k == "dry_thresh" else 3.0 if k == "dry_sharp" else 0.0)
            )
            for r in recipes_
        ]
        kw[k] = torch.tensor(vals, device=device, dtype=torch.float32).view(b, 1, 1, 1)
    coeff = torch.randn(b, 2, 4, 4, device=device, dtype=torch.float32).tanh()
    coeff = coeff - coeff.mean(dim=(-2, -1), keepdim=True)
    ink_f, paper_f = F.interpolate(
        coeff, size=(n, n), mode="bilinear", align_corners=False
    ).split(1, dim=1)
    grain = _field_torch(b, n, 0.95, device)
    env_coarse = _field_torch(b, n, n * 0.12, device)
    env_fine = _field_torch(b, n, n * 0.015, device)
    thr = (kw["dry_thresh"] - 0.45) * 2.0
    envelope = torch.sigmoid(kw["dry_sharp"] * (0.9 * env_coarse + 0.24 * env_fine - thr))
    fade = kw["fade"] * envelope
    mass = (
        kw["ink"]
        * (1.0 + kw["uneven"] * ink_f + 0.065 * grain).clamp(0.15, 1.9)
        * (1.0 - fade)
    )
    paper_noise = _field_torch(b, n, 0.8, device)
    sheet = (kw["paper"] + 0.05 * paper_f + 0.018 * paper_noise).clamp(0.72, 1.0)
    obs_kw = {k: kw[k] for k in ("black", "gamma", "stain", "tau", "temp", "psf")}
    return obs_kw, mass, sheet, fade


def unique_count(batch, brothers=0.25):
    return batch - min(batch // 2, round(batch * brothers / (1 + brothers)))


@torch.no_grad()
def synthetic(
    block,
    metas,
    renderer,
    device,
    brothers=0.25,
    state=None,
    staging=None,
    gpu_nuisance=False,
    fixed_cr=None,
    scales=None,
    output_views=None,
):
    size = metas[0]["crop_transform"][2]
    n = block.shape[-1]
    if isinstance(block, torch.Tensor):
        h = block.float()
    else:
        h = staging.put(block).float() if staging else tensor(block, device)
    # Fixed exposure: a sibling replaces a scene in the view budget.
    b = len(h) if output_views is None else output_views
    unique = unique_count(b,brothers)
    pairs=b-unique
    if len(h)<unique or len(metas)<unique:
        raise ValueError("insufficient source geometries")
    indices = list(range(unique)) + list(range(pairs))
    views = [0] * unique + [1] * pairs
    ids = torch.tensor(indices, device=device)
    target = crop(h, size)[ids]
    recipes_ = [
        view_recipe(metas[i], v, fixed_cr or rub_params(metas[i], v, state))
        for i, v in zip(indices, views)
    ]
    if renderer.mode == "R0":
        samples = [
            render(block[i, 0].astype("f4"), metas[i], v, mode="R0")
            for i, v in zip(indices, views)
        ]
        image = tensor(np.stack([s["I"] for s in samples]), device)[:, None]
        visible = tensor(np.stack([s["visibility"] for s in samples]), device)[:, None]
        ink = None
        context = None
    else:
        # Reuse the same reference across views. R parameters are identical here.
        from .rubbing_torch import observe

        if gpu_nuisance and device.type == "cuda":
            kw, mass, sheet, fade = nuisance_batch_torch(recipes_, n, device)
        else:
            maps = [nuisance(recipe, n) for recipe in recipes_]
            kw = {
                k: tensor(np.array([m[0][k] for m in maps]), device).view(-1, 1, 1, 1)
                for k in ("black", "gamma", "stain", "tau", "temp", "psf")
            }
            mass, sheet, fade = [
                tensor(np.stack([m[j] for m in maps]), device)[:, None] for j in (1, 2, 3)
            ]
        gap = renderer.gap(h[:unique], size, scales=scales)[ids]
        if fixed_cr and "psf" in fixed_cr:
            kw["psf"]=kw["psf"][:1]
        parent, _ = observe(gap, ink=mass, paper=sheet, **kw)
        image = crop(parent, size)
        context = F.interpolate(parent, (size // 4,) * 2, mode="area")
        ink = crop(mass, size)
        visible = 1 - crop(fade, size)
    return {
        "image": image,
        "context": context,
        "valid": torch.ones_like(image),
        "target": target,
        "ink": ink,
        "visibility": visible,
        "spacing": metas[0]["pixel_spacing"],
        "siblings": torch.tensor(
            [[j, unique + j] for j in range(pairs)], device=device, dtype=torch.long
        ),
        "unique": unique,
        "views": b,
        "recipes": recipes_,
    }


def real_batch(bank, split, seed, batch, size, device):
    rows, images = bank
    cache_key = (id(rows), split)
    choices = _REAL_CHOICE_CACHE.get(cache_key)
    if choices is None:
        choices = [
            i
            for i, r in enumerate(rows)
            if r["split"] == split and r["kind"] != "background"
        ]
        if not choices:
            raise ValueError("missing real split")
        _REAL_CHOICE_CACHE[cache_key] = choices
    rng = np.random.default_rng(seed)
    ids = rng.choice(choices, batch, replace=batch > len(choices))
    batch_t = tensor(images[ids], device) / 255
    image = F.interpolate(batch_t[:, :1], (size, size), mode="area")
    valid = F.interpolate(batch_t[:, 1:2], (size, size), mode="nearest")
    context = F.interpolate(batch_t[:, 2:], (size // 4,) * 2, mode="area")
    return image, valid, context, ids.tolist()
