"""Pure-continuous learnable V3 physical simulator distributions (conservative EM).

Two clean, strictly continuous parameter blocks (ZERO discrete jumps, ZERO contrast/blur hacks):
  - `Cg` (19 continuous stone-damage parameters; `depth` & `rough` locked wide):
      Texture simplex blend (4): w_spec, w_cells, w_island, w_fine
      Spatial layout (7):        cov, loc_bias_x, loc_bias_y, loc_strength,
                                 loc_aspect, loc_ring, loc_multi
      Micro-geometry/cracks (8): grain, edge, depth_var, pit_scale, pit_bias,
                                 drift_w, crack_prob, crack_gain_scale
  - `Cr` (7 continuous ink-transfer / dry-rubbing parameters; `psf/paper/black/gamma/stain` LOCKED):
      ink, fade, uneven, tau, temp, dry_thresh, dry_sharp

Updated via conservative, small-step Critic-weighted EM in logit space with:
  - Small sharpness `beta=0.15` (no outlier takeover)
  - Small damping `lr_mu=0.10`, `lr_std=0.12`, max logit step `±0.08`
  - High ESS rollback guard `ess_fraction >= 0.70`
  - Persistent `wide_mass=0.35` from unconstrained wide prior (anti-collapse)
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp

# 19 continuous stone-damage geometry parameters
CG_CONTINUOUS: dict[str, tuple[float, float]] = {
    # Continuous texture family blend weights (soft-normalized inside geometry.py)
    "w_spec": (0.05, 2.00),
    "w_cells": (0.05, 2.00),
    "w_island": (0.05, 2.00),
    "w_fine": (0.05, 1.50),
    # Continuous spatial distribution (replaces discrete loc_mode!)
    "cov": (0.03, 0.88),
    "loc_bias_x": (-1.20, 1.20),
    "loc_bias_y": (-1.20, 1.20),
    "loc_strength": (0.15, 3.20),
    "loc_aspect": (0.45, 2.60),
    "loc_ring": (-1.00, 1.00),
    "loc_multi": (0.00, 1.00),
    # Micro-geometry, fracture-floor relief, granularity & brittle cracks
    "grain": (0.50, 1.80),
    "edge": (0.25, 1.50),
    "depth_var": (0.15, 1.50),
    "pit_scale": (0.18, 0.90),
    "pit_bias": (-0.45, 0.45),
    "drift_w": (0.00, 0.60),
    "crack_prob": (0.05, 0.70),
    "crack_gain_scale": (0.55, 1.65),
    # Unfrozen with EXTRA-SMALL per-key LR multiplier (0.25x) so Critic refines relief depth/rough gently
    "depth_scale": (0.45, 1.85),
    "rough_scale": (0.45, 1.85),
}

# Per-key LR multipliers (conservative extra-small LR for relief depth/roughness)
KEY_LR_MULT: dict[str, float] = {
    "depth_scale": 0.25,
    "rough_scale": 0.25,
}

# 7 continuous rubbing / ink-transfer ("拓印没拓印上") parameters
# psf, paper, black, gamma, stain are strictly LOCKED in rubbing_cpu.py!
CR_CONTINUOUS: dict[str, tuple[float, float]] = {
    "ink": (2.80, 6.50),
    "fade": (0.00, 0.55),
    "uneven": (0.05, 0.60),
    "tau": (0.08, 0.30),
    "temp": (0.02, 0.12),
    "dry_thresh": (0.15, 0.85),
    "dry_sharp": (1.50, 8.00),
}

BLOCKS = {"Cg": CG_CONTINUOUS, "Cr": CR_CONTINUOUS}


def prior(block: str, components: int = 3, wide_mass: float = 0.35) -> dict:
    if block not in BLOCKS:
        raise ValueError(f"unknown block: {block}")
    if components not in (2, 3):
        raise ValueError("use two or three mixture components")
    cont = BLOCKS[block]
    keys = list(cont.keys())
    centers = np.linspace(-0.45, 0.45, components)[:, None] * np.ones((1, len(keys)))
    if block == "Cr":
        # Mildly centered near crisp black-bg / realistic dry-rubbing transfer
        offset = {
            "ink": 0.45,
            "fade": -0.95,
            "uneven": -0.15,
            "tau": -0.15,
            "temp": -0.35,
            "dry_thresh": 0.10,
            "dry_sharp": -0.25,
        }
        centers = centers + np.array([offset[k] for k in keys], dtype=np.float64)
    elif block == "Cg":
        offset = {
            "w_spec": 0.10,
            "w_cells": -0.35,
            "w_island": 0.15,
            "w_fine": -0.20,
            "cov": -0.15,
            "loc_bias_x": 0.0,
            "loc_bias_y": 0.0,
            "loc_strength": 0.0,
            "loc_aspect": -0.20,
            "loc_ring": 0.0,
            "loc_multi": -0.15,
            "grain": -0.10,
            "edge": 0.0,
            "depth_var": 0.05,
            "pit_scale": -0.10,
            "pit_bias": 0.10,
            "drift_w": -0.30,
            "crack_prob": -0.35,
            "crack_gain_scale": 0.0,
            "depth_scale": -0.25,  # expit(-0.25)=0.44 -> ~1.06x neutral scale
            "rough_scale": -0.25,
        }
        centers = centers + np.array([offset[k] for k in keys], dtype=np.float64)
    return {
        "block": block,
        "version": 0,
        "wide_mass": float(wide_mass),
        "keys": keys,
        "bounds": {k: list(v) for k, v in cont.items()},
        "weights": [1.0 / components] * components,
        "mean": centers.tolist(),
        "std": np.ones_like(centers).tolist(),
    }


def sample(state: dict, rng: np.random.Generator, n: int) -> tuple[list[dict], dict]:
    """Sample `n` continuous parameter dicts and return latent draws for `fit()`."""
    cont = BLOCKS[state["block"]]
    keys = list(cont.keys())
    probs = np.asarray(state["weights"], dtype=np.float64)
    probs = probs / probs.sum()
    ids = rng.choice(len(probs), size=n, p=probs)
    latent = rng.normal(size=(n, len(keys)))
    mu = np.asarray(state["mean"], dtype=np.float64)
    sd = np.asarray(state["std"], dtype=np.float64)
    z = mu[ids] + sd[ids] * latent
    is_wide = rng.random(n) < float(state["wide_mass"])
    z[is_wide] = latent[is_wide] * 1.50

    bounds = np.asarray([cont[k] for k in keys], dtype=np.float64)
    low, high = bounds[:, 0], bounds[:, 1]
    values = low + (high - low) * expit(z)
    params = [dict(zip(keys, row.tolist())) for row in values]
    return params, {"z": z, "is_wide": is_wide}


def summarize(state: dict) -> dict:
    rng = np.random.default_rng(0)
    params, _ = sample({**state, "wide_mass": 0.0}, rng, 4096)
    out = {"block": state["block"], "version": state["version"], "wide_mass": state["wide_mass"]}
    for k in BLOCKS[state["block"]]:
        vals = np.array([p[k] for p in params], dtype=np.float64)
        out[k] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std()), 4),
            "p10": round(float(np.percentile(vals, 10)), 4),
            "p90": round(float(np.percentile(vals, 90)), 4),
        }
    return out


def fit(
    state: dict,
    draws,
    logits: np.ndarray,
    beta: float = 0.15,
    lr_mu: float = 0.10,
    lr_std: float = 0.12,
    lr_weight: float = 0.10,
    max_mu_step: float = 0.08,
    max_std_step: float = 0.08,
    min_ess_fraction: float = 0.70,
) -> tuple[dict, dict]:
    """Conservative, small-step Critic-weighted EM update in logit space."""
    z = np.asarray(draws["z"] if isinstance(draws, dict) else draws, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    cont = BLOCKS[state["block"]]
    if (
        logits.ndim != 2
        or logits.shape[1] < 4
        or z.shape != (len(logits), len(cont))
        or not np.isfinite(z).all()
        or not np.isfinite(logits).all()
    ):
        raise ValueError("invalid common-scene scoring tensor")

    # Trimmed mean across anchor scenes (robust against outlier glyphs)
    vals = np.sort(logits, axis=1)[:, 1:-1].mean(axis=1)
    dev = vals - np.median(vals)
    robust = max(1e-3, 1.4826 * np.median(np.abs(dev)))
    log_w = np.clip(beta * dev / robust, -np.log(2.5), np.log(2.5))
    weights = np.exp(log_w - logsumexp(log_w))
    ess = 1.0 / float(weights @ weights)
    audit = {
        "ess": float(ess),
        "ess_fraction": float(ess / len(z)),
        "beta": float(beta),
        "lr_mu": float(lr_mu),
        "score_min": float(vals.min()),
        "score_med": float(np.median(vals)),
        "score_max": float(vals.max()),
        "score_ptp": float(np.ptp(vals)),
        "rollback": False,
    }
    if ess < min_ess_fraction * len(z) or np.ptp(vals) < 1e-6:
        return state, {
            **audit,
            "rollback": True,
            "reason": f"ESS {ess / len(z):.3f} < {min_ess_fraction:.2f} or flat Critic signal",
        }

    mu = np.asarray(state["mean"], dtype=np.float64)
    sd = np.asarray(state["std"], dtype=np.float64)
    p = np.asarray(state["weights"], dtype=np.float64)
    ll = (
        np.log(np.maximum(p, 1e-12))
        - np.log(sd).sum(-1)
        - 0.5 * (((z[:, None, :] - mu[None, :, :]) / sd[None, :, :]) ** 2).sum(-1)
    )
    r = weights[:, None] * np.exp(ll - logsumexp(ll, axis=1, keepdims=True))
    mass = r.sum(0)
    resp = r / np.maximum(mass, 1e-12)
    center = resp.T @ z
    var = (resp[:, :, None] * (z[:, None, :] - center[None, :, :]) ** 2).sum(0)

    p_new = (1.0 - lr_weight) * p + lr_weight * (mass / max(mass.sum(), 1e-12))
    p_new = 0.08 + (1.0 - 0.08 * len(p_new)) * p_new / p_new.sum()
    p_new = p_new / p_new.sum()

    keys = list(cont.keys())
    lr_mult = np.array([KEY_LR_MULT.get(k, 1.0) for k in keys], dtype=np.float64)[None, :]
    target_sd = np.sqrt(np.maximum(0.25, var))
    sd_step = np.clip((lr_std * lr_mult) * (target_sd - sd), -max_std_step * lr_mult, max_std_step * lr_mult)
    mu_step = np.clip((lr_mu * lr_mult) * (center - mu), -max_mu_step * lr_mult, max_mu_step * lr_mult)
    sd_new = np.clip(sd + sd_step, 0.50, 2.00)
    mu_new = np.clip(mu + mu_step, -2.50, 2.50)

    new_state = {
        **state,
        "version": int(state["version"]) + 1,
        "weights": p_new.tolist(),
        "mean": mu_new.tolist(),
        "std": sd_new.tolist(),
    }
    return new_state, audit
