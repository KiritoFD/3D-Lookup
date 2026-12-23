"""Learnable V3 simulator parameter distributions (blockwise Critic-weighted EM).

Matches the ACTUAL V3 parameter names used in `geometry.py` and `rubbing_torch.py`:
  - `Cr` (rubbing & capture, continuous GMM in logit space, tau/temp LOCKED):
      ink, fade, uneven, paper, black, psf, gamma
  - `Cg` (geometry damage, continuous GMM + categorical probabilities, depth/rough LOCKED):
      continuous: cov, loc_offset_x, loc_offset_y, loc_strength, grain, edge
      categorical: loc_mode (12 modes), texture (4 families)

Always preserves `wide_mass` (default 0.30) from the unconstrained wide prior to prevent
mode collapse, and enforces ESS rollback on degenerate Critic scores.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp

# Ink/contrast pre-aligned & locked in rubbing_cpu.py; only genuinely shifted psf/paper allow narrow tuning.
CR_CONTINUOUS = {
    "psf": (0.75, 1.35),
    "paper": (0.78, 0.92),
}

# Primary learnable block: stone damage geometry (granularity, edge, relief variance, pit sharpness, shape, location).
CG_CONTINUOUS = {
    "cov": (0.03, 0.88),
    "loc_offset_x": (-1.20, 1.20),
    "loc_offset_y": (-1.20, 1.20),
    "loc_strength": (0.30, 3.00),
    "grain": (0.55, 1.65),
    "edge": (0.30, 1.45),
    "depth_var": (0.20, 1.40),
    "pit_scale": (0.22, 0.85),
}

LOC_MODES = (
    "corner",
    "opposite_corners",
    "edge",
    "half_cliff",
    "spot",
    "center",
    "multi_spot",
    "diagonal",
    "strip",
    "ring",
    "neighbor_gap",
    "uniform",
)

TEXTURES = ("mixed_soft", "spectral", "islands", "mixed")

CG_CATEGORICAL = {
    "loc_mode": LOC_MODES,
    "texture": TEXTURES,
}

# Backwards-compatible alias
BLOCKS = {"Cr": CR_CONTINUOUS, "Cg": CG_CONTINUOUS}


def prior(block: str, components: int = 3, wide_mass: float = 0.30) -> dict:
    if block not in BLOCKS:
        raise ValueError(f"unknown block: {block}")
    if components not in (2, 3):
        raise ValueError("use two or three mixture components")
    cont = BLOCKS[block]
    width = len(cont)
    centers = np.linspace(-0.55, 0.55, components)[:, None] * np.ones((1, width))
    if block == "Cr":
        # Centered around pre-aligned psf (~1.05) and paper (~0.85)
        centers = centers + np.array([0.0, 0.0])
    state = {
        "block": block,
        "version": 0,
        "wide_mass": float(wide_mass),
        "keys": list(cont.keys()),
        "bounds": {k: list(v) for k, v in cont.items()},
        "weights": [1.0 / components] * components,
        "mean": centers.tolist(),
        "std": np.ones_like(centers).tolist(),
    }
    if block == "Cg":
        state["cat_keys"] = list(CG_CATEGORICAL.keys())
        state["cat_choices"] = {k: list(v) for k, v in CG_CATEGORICAL.items()}
        state["cat_probs"] = {
            k: [1.0 / len(v)] * len(v) for k, v in CG_CATEGORICAL.items()
        }
    return state


def sample(
    state: dict,
    rng: np.random.Generator,
    n: int,
) -> tuple[list[dict], dict]:
    """Sample `n` parameter dicts and return latent draw bundle for `fit()`."""
    block = state["block"]
    cont = BLOCKS[block]
    keys = list(cont.keys())
    probs = np.asarray(state["weights"], dtype=np.float64)
    probs = probs / probs.sum()
    ids = rng.choice(len(probs), size=n, p=probs)
    latent = rng.normal(size=(n, len(keys)))
    mu = np.asarray(state["mean"], dtype=np.float64)
    sd = np.asarray(state["std"], dtype=np.float64)
    z = mu[ids] + sd[ids] * latent
    is_wide = rng.random(n) < float(state["wide_mass"])
    z[is_wide] = latent[is_wide] * 1.65

    bounds = np.asarray([cont[k] for k in keys], dtype=np.float64)
    low, high = bounds[:, 0], bounds[:, 1]
    values = low + (high - low) * expit(z)

    params: list[dict] = [dict(zip(keys, row.tolist())) for row in values]
    cat_draws: dict[str, np.ndarray] = {}
    if block == "Cg":
        for ck, choices in CG_CATEGORICAL.items():
            cp = np.asarray(state["cat_probs"][ck], dtype=np.float64)
            cp = cp / cp.sum()
            idx_learned = rng.choice(len(choices), size=n, p=cp)
            idx_wide = rng.integers(0, len(choices), size=n)
            idx = np.where(is_wide, idx_wide, idx_learned)
            cat_draws[ck] = idx
            for i in range(n):
                params[i][ck] = choices[int(idx[i])]
    return params, {"z": z, "cat": cat_draws, "is_wide": is_wide}


def summarize(state: dict) -> dict:
    """Human-readable mean/std in physical parameter space."""
    cont = BLOCKS[state["block"]]
    keys = list(cont.keys())
    w = np.asarray(state["weights"], dtype=np.float64)
    mu = np.asarray(state["mean"], dtype=np.float64)
    sd = np.asarray(state["std"], dtype=np.float64)
    rng = np.random.default_rng(0)
    params, _ = sample({**state, "wide_mass": 0.0}, rng, 4096)
    out = {"block": state["block"], "version": state["version"], "wide_mass": state["wide_mass"]}
    for k in keys:
        vals = np.array([p[k] for p in params], dtype=np.float64)
        out[k] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std()), 4),
            "p10": round(float(np.percentile(vals, 10)), 4),
            "p90": round(float(np.percentile(vals, 90)), 4),
        }
    if state["block"] == "Cg":
        for ck, choices in CG_CATEGORICAL.items():
            cp = state["cat_probs"][ck]
            out[ck] = {c: round(float(p), 4) for c, p in zip(choices, cp)}
    return out


def fit(
    state: dict,
    draws,
    logits: np.ndarray,
    beta: float = 0.35,
    min_ess_fraction: float = 0.35,
    cat_smoothing: float = 0.02,
) -> tuple[dict, dict]:
    """Bounded Critic-weighted EM update for continuous GMM + categorical probs."""
    if isinstance(draws, dict):
        z = np.asarray(draws["z"], dtype=np.float64)
        cat_draws = draws.get("cat", {})
    else:
        z = np.asarray(draws, dtype=np.float64)
        cat_draws = {}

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

    # Trimmed mean across common anchor scenes (robust against outlier glyphs)
    if logits.shape[1] >= 4:
        vals = np.sort(logits, axis=1)[:, 1:-1].mean(axis=1)
    else:
        vals = logits.mean(axis=1)
    dev = vals - np.median(vals)
    robust = max(1e-3, 1.4826 * np.median(np.abs(dev)))
    log_w = np.clip(beta * dev / robust, -np.log(4.0), np.log(4.0))
    weights = np.exp(log_w - logsumexp(log_w))
    ess = 1.0 / float(weights @ weights)
    audit = {
        "ess": float(ess),
        "ess_fraction": float(ess / len(z)),
        "beta": float(beta),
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
            "reason": "poor ESS or flat Critic signal",
        }

    # Weighted EM for continuous GMM in logit space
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

    p_new = 0.5 * p + 0.5 * mass
    p_new = 0.05 + (1.0 - 0.05 * len(p_new)) * p_new / p_new.sum()
    p_new = p_new / p_new.sum()

    sigma = np.sqrt(np.maximum(0.20, 0.5 * sd**2 + 0.5 * var + 0.25 * (mu - center) ** 2))
    sigma = np.clip(sd + np.clip(sigma - sd, -0.30, 0.30), np.sqrt(0.20), 2.0)
    mu_new = np.clip(mu + np.clip(0.55 * (center - mu), -0.35, 0.35), -3.0, 3.0)

    new_state = {
        **state,
        "version": int(state["version"]) + 1,
        "weights": p_new.tolist(),
        "mean": mu_new.tolist(),
        "std": sigma.tolist(),
    }

    # Weighted damped categorical update with Dirichlet floor (prevents dropping any mode!)
    if state["block"] == "Cg" and cat_draws:
        new_cat = {}
        for ck, choices in CG_CATEGORICAL.items():
            idx = cat_draws[ck]
            k_n = len(choices)
            emp = np.zeros(k_n, dtype=np.float64)
            np.add.at(emp, idx, weights)
            emp /= max(emp.sum(), 1e-12)
            old_p = np.asarray(state["cat_probs"][ck], dtype=np.float64)
            mixed = 0.5 * old_p + 0.5 * emp
            floored = cat_smoothing + (1.0 - cat_smoothing * k_n) * mixed
            floored = np.maximum(floored, 1e-4)
            new_cat[ck] = (floored / floored.sum()).tolist()
        new_state["cat_probs"] = new_cat

    return new_state, audit
