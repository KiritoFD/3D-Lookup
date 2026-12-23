"""All mixture scores are per valid pixel, not joint likelihoods."""

import torch
from torch.nn import functional as F

from .common import radii
from .inverse import physical


def masked(x, v):
    return (x * v).sum((-2, -1)) / v.sum((-2, -1)).clamp_min(1e-8)


def mixture(a, logits, tau):
    if tau <= 0:
        raise ValueError("temperature")
    z = logits.float().log_softmax(1) - a.float() / tau
    return -tau * torch.logsumexp(z, dim=1), z.softmax(1)


def valid_mean(x, v):
    good = (v.sum((1, 2, 3)) > 0).float()
    return (x * good).sum() / good.sum().clamp_min(1)


def differentials(x, spacing):
    return (x[..., 1:, 1:] - x[..., 1:, :-1]) / spacing, (
        x[..., 1:, 1:] - x[..., :-1, 1:]
    ) / spacing


def pair(
    pred,
    gt,
    v,
    spacing=1.0,
    tau=0.25,
    progress=1.0,
    nuisance=None,
    visibility=None,
    siblings=None,
    balance=False,
):
    h = pred["H_candidates"].float()
    # Clamp scale floor to 0.04 (prevents log(2*s)->-3.22 & 50x gradient spikes on clean stone)
    s = pred["scales"].float().clamp(0.04, 0.8)
    v = v.float().detach()
    gt = gt.float()
    a = masked(abs(h - gt) / s + torch.log(2 * s), v)
    score, resp = mixture(a, pred["logits"], tau)
    k = h.size(1)
    w = resp.detach()
    if k > 1 and progress < 0.25:
        epsilon = 0.10 - 0.08 * progress / 0.25
        win = F.one_hot(a.detach().argmin(1), k).float()
        w = win * (1 - epsilon) + (1 - win) * epsilon / (k - 1)
        score = (a * w).sum(1) - (resp.detach() * pred["logits"].log_softmax(1)).sum(1)
    dx, dy = differentials(h, spacing)
    ax, ay = differentials(gt, spacing)
    m = v[..., 1:, 1:] * v[..., :-1, 1:] * v[..., 1:, :-1]
    cos = (1 + dx * ax + dy * ay) / torch.sqrt(
        (1 + dx.square() + dy.square()) * (1 + ax.square() + ay.square())
    )
    l1_anchor = (masked((h - gt).abs(), v) * w).sum(1)
    grad = (masked((dx - ax).abs() + (dy - ay).abs(), m) * w).sum(1)
    normal = (masked((1 - cos).clamp_min(0), m) * w).sum(1)
    total = valid_mean(score + 0.25 * l1_anchor + 0.3 * grad + 0.1 * normal, v)
    if nuisance is not None:
        theta = physical(pred["nuisance"], h.size(-1))
        total = total + 0.1 * valid_mean(
            masked((theta["ink"] - nuisance).abs(), v).mean(1), v
        )
    if visibility is not None:
        total = total + 0.05 * valid_mean(
            masked((pred["visibility"] - visibility).abs(), v).mean(1), v
        )
    if balance and k > 1:
        good = (v.sum((1, 2, 3)) > 0).float()
        used = (resp * good[:, None]).sum(0) / good.sum().clamp_min(1)
        total = total + 0.02 * (used * (k * used).clamp_min(1e-7).log()).sum()
    if siblings is not None and len(siblings):
        i, j = siblings.T
        best = (h * w[..., None, None]).sum(1, keepdim=True)
        shared = v[i] * v[j]
        if visibility is not None:
            shared = shared * torch.minimum(visibility[i], visibility[j]).detach()
        total = total + 0.05 * masked(abs(best[i] - best[j]), shared).mean()
    return total, {
        "mix": score.detach(),
        "responsibility": resp.detach(),
        "grad": grad.detach(),
        "normal": normal.detach(),
    }


def penalty(x):
    return torch.sqrt(x.square() + 1e-6) - 0.001


def obs_error(target, rendered, mask, gradient=0.02):
    v = mask.detach().float()
    err = 0.0
    for scale, alpha in zip([1, 2, 4, 8], [0.1, 0.2, 0.35, 0.35]):
        weight = F.avg_pool2d(v, scale)
        diff = F.avg_pool2d((target - rendered) * v, scale) / weight.clamp_min(1e-6)
        err = err + alpha * masked(penalty(diff), weight)
    dx, dy = differentials(target - rendered, 1.0)
    m = v[..., 1:, 1:] * v[..., :-1, 1:] * v[..., 1:, :-1]
    return err + gradient * masked(penalty(dx) + penalty(dy), m)


def rerender(pred, renderer, size, scales=None, detach_nuisance=False):
    n = pred["nuisance"]
    if detach_nuisance:
        n = tuple(x.detach() for x in n)
    opts = physical(n, size)
    return torch.cat(
        [
            renderer(h, size, scales, **opts)["I"]
            for h in pred["H_candidates"].split(1, 1)
        ],
        1,
    )


def real(pred, target, valid, renderer, tau=0.1, gradient=0.02, detach_nuisance=False):
    if any(p.requires_grad for p in renderer.parameters()):
        raise ValueError("freeze the renderer")
    size = target.shape[-1]
    # Without a full halo, use the two smaller scales and exclude their support.
    scales = radii(size)[:2]
    margin = 2 * max(scales) + 8
    if 2 * margin >= size:
        raise ValueError("ROI too small for real observation support")
    mask = torch.zeros_like(valid)
    mask[..., margin:-margin, margin:-margin] = valid.detach()[
        ..., margin:-margin, margin:-margin
    ]
    rendered = rerender(pred, renderer, size, scales, detach_nuisance)
    err = obs_error(target, rendered, mask, gradient)
    grid = pred["nuisance"][1]
    if detach_nuisance:
        grid = grid.detach()
    reg = grid.square().mean((1, 2, 3)) + sum(
        a.square().mean((1, 2, 3)) for a in differentials(grid, 1.0)
    )
    h = pred["H_candidates"]
    dx, dy = differentials(h, 1.0)
    spikes = masked(F.relu(dx.abs() - 1.8) + F.relu(dy.abs() - 1.8), mask[..., 1:, 1:])
    score, resp = mixture(
        err + 0.001 * reg[:, None] + 0.005 * spikes, pred["logits"], tau
    )
    return valid_mean(score, mask), {
        "observed": err.detach(),
        "responsibility": resp.detach(),
        "coverage": mask.mean().detach(),
        "rendered": rendered.detach(),
    }


def intervene(teacher, student, renderer, image, valid, theta):
    with torch.no_grad():
        pred = teacher(image, valid)
        h = pred["H_candidates"]
        ix = pred["weights"].argmax(1)
        label = h[torch.arange(len(ix), device=h.device), ix][:, None]
        result = renderer(label, scales=radii(image.shape[-1])[:2], **theta)
        prime = result["I"].detach()

        def contrast(x):
            return F.max_pool2d(x, 5, 1, 2) + F.max_pool2d(-x, 5, 1, 2)

        support = valid * (contrast(image) > 0.12) * (contrast(prime) > 0.12)
    out = student(prime, valid)
    err = masked((out["H_candidates"] - label).abs(), support)
    return valid_mean(mixture(err, out["logits"], 0.1)[0], support)
