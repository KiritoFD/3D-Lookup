"""Blockwise constrained sampling. Depth is never a fitted coordinate."""

import numpy as np
from scipy.special import expit, logsumexp

from .geometry import CG
from .rubbing_cpu import RANGES

BLOCKS = {"Cr": RANGES, "Cg": CG}


def prior(block, components=3):
    if components not in (2, 3):
        raise ValueError("use two or three components")
    width = len(BLOCKS[block])
    centers = np.linspace(-0.65, 0.65, components)[:, None] * np.ones((1, width))
    if block == "Cr":
        centers += np.array([1.0, -0.65, -0.15, -0.6, -0.25, -0.2])
    return {
        "block": block,
        "version": 0,
        "wide_mass": 0.3,
        "weights": [1 / components] * components,
        "mean": centers.tolist(),
        "std": np.ones_like(centers).tolist(),
    }


def sample(state, rng, n):
    support = BLOCKS[state["block"]]
    probs = np.array(state["weights"])
    ids = rng.choice(len(probs), size=n, p=probs)
    latent = rng.normal(size=(n, len(support)))
    z = np.asarray(state["mean"])[ids] + np.asarray(state["std"])[ids] * latent
    wide = rng.random(n) < state["wide_mass"]
    z[wide] = latent[wide] * 1.6
    low, high = np.array(list(support.values())).T
    values = low + (high - low) * expit(z)
    return [dict(zip(support, row.tolist())) for row in values], z


def fit(state, z, logits, beta=0.25):
    """One bounded EM refit in logit space with explicit rollback."""
    z = np.asarray(z, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    if (
        logits.ndim != 2
        or logits.shape[1] < 4
        or z.shape != (len(logits), len(BLOCKS[state["block"]]))
        or not np.isfinite(z).all()
        or not np.isfinite(logits).all()
    ):
        raise ValueError("invalid common-scene block")
    vals = np.sort(logits, axis=1)[:, 1:-1].mean(axis=1)
    dev = vals - np.median(vals)
    robust = max(1e-3, 1.4826 * np.median(abs(dev)))
    weights = np.exp(np.clip(beta * dev / robust, -np.log(3), np.log(3)))
    weights /= weights.sum()
    ess = 1 / (weights @ weights)
    audit = {
        "ess": float(ess),
        "fraction": float(ess / len(z)),
        "beta": beta,
        "min": float(vals.min()),
        "max": float(vals.max()),
        "rollback": False,
    }
    if ess < 0.4 * len(z) or np.ptp(vals) < 1e-6:
        return state, {
            **audit,
            "rollback": True,
            "reason": "poor ESS or no score signal",
        }
    mu = np.asarray(state["mean"])
    sd = np.asarray(state["std"])
    p = np.asarray(state["weights"])
    ll = np.log(p) - np.log(sd).sum(-1) - 0.5 * (((z[:, None] - mu) / sd) ** 2).sum(-1)
    r = weights[:, None] * np.exp(ll - logsumexp(ll, axis=1, keepdims=True))
    mass = r.sum(0)
    responsibility = r / np.maximum(mass, 1e-12)
    center = responsibility.T @ z
    var = (responsibility[:, :, None] * (z[:, None] - center) ** 2).sum(0)
    p = 0.5 * p + 0.5 * mass
    p = 0.05 + (1 - 0.05 * len(p)) * p / p.sum()
    sigma = np.sqrt(
        np.maximum(0.2, 0.5 * sd**2 + 0.5 * var + 0.25 * (mu - center) ** 2)
    )
    sigma = np.clip(sd + np.clip(sigma - sd, -0.25, 0.25), np.sqrt(0.2), 2.0)
    mu = np.clip(mu + np.clip(0.5 * (center - mu), -0.25, 0.25), -3, 3)
    return {
        **state,
        "version": state["version"] + 1,
        "weights": (p / p.sum()).tolist(),
        "mean": mu.tolist(),
        "std": sigma.tolist(),
    }, audit
