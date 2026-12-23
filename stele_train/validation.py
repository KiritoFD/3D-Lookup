"""Fixed split evaluation. Matched A0 and learned methods share exactly the same views."""

import json
import time
from collections import defaultdict

import numpy as np

from .common import ROOT, digest, dump, read
from .evaluate import gallery, metrics, normals
from .geometry import scene
from .glyph_bank import Bank
from .rubbing_cpu import render


def probability(h, weights, scales, truth, spacing):
    top = int(weights.argmax())
    err = np.abs(h - truth)
    costs = err.mean((-1, -2))
    rec = metrics(h[top], truth, spacing)
    rec.update(
        top1=costs[top],
        oracle=costs.min(),
        weighted=float(weights @ costs),
        winning_head=top,
        spread=float(h.std(0).mean()),
    )
    # Diagnostic least-squares scale + plane alignment, never used for the main score.
    y, x = np.mgrid[: truth.shape[0], : truth.shape[1]].astype("f4")
    mat = np.stack([h[top], x / len(y), y / len(y), np.ones_like(y)], -1).reshape(-1, 4)
    fit = np.linalg.lstsq(mat, truth.ravel(), rcond=None)[0]
    rec["aligned_mae"] = float(np.abs(mat @ fit - truth.ravel()).mean())
    if scales is not None:
        widths = np.log(10) * scales[top]
        rec.update(
            coverage90=float((err[top] <= widths).mean()),
            width90=float(widths.mean() * 2),
        )
    return rec


def validate_scene(bank, entry, mode, model=None, device="cpu", size=256):
    s = scene(bank, size=size, **entry["request"])
    import hashlib

    check = hashlib.sha256()
    for k in ("Hd", "H0"):
        check.update(memoryview(s[k]))
    if check.hexdigest() != entry["sha256"]:
        raise ValueError(f"frozen scene changed: {s['meta']['scene_id']}")
    m = s["meta"]
    x, y, w, _ = m["crop_transform"]
    gt = s["Hd"][y : y + w, x : x + w]
    results = []
    for view in entry["views"]:
        obs = render(s["Hd"], m, view, mode)
        img = obs["I"]
        if model is None:
            h, weights, scales = -img[None], np.ones(1), None
        else:
            import torch

            with torch.no_grad():
                t = torch.tensor(img, device=device)[None, None]
                context = obs.get("context")
                if context is not None:
                    context = torch.tensor(context, device=device)[None, None]
                pred = model(t, context=context)
                h, weights, scales = [
                    pred[k][0].cpu().numpy()
                    for k in ("H_candidates", "weights", "scales")
                ]
        rec = probability(h, weights, scales, gt, m["pixel_spacing"])
        rec.update(
            scene=m["scene_id"],
            view=view,
            depth=m["theta_g"]["depth"],
            mode=m["theta_g"]["mode"],
        )
        results.append(rec)
    return results


def real_gallery(model, bank, device, split, out, mode):
    import torch

    from .common import radii
    from .losses import obs_error, rerender
    from .rubbing_torch import Renderer

    rows, images = bank.real()
    ids = read(ROOT / "seeds" / f"real_{split}.json")
    renderer = Renderer(mode if mode != "R0" else "R1h").eval().to(device)
    panels = []
    log = []
    for i in ids:
        if rows[i]["split"] != split:
            raise ValueError("split mismatch")
        raw = torch.tensor(images[i], device=device).float()[None] / 255
        img, mask, context = raw.split(1, 1)
        with torch.no_grad():
            pred = model(img, mask, torch.nn.functional.avg_pool2d(context, 4))
            k = int(pred["weights"].argmax(1).item())
            h = pred["H_candidates"][0, k].cpu().numpy()
            view = rerender(pred, renderer, 256, radii(256)[:2])[:, k : k + 1]
            diff = (view - img).abs()
            residual = float(obs_error(img, view, mask).mean())
            log.append(
                {
                    "id": i,
                    "obs_error": residual,
                    "kind": rows[i]["kind"],
                    "height_gt": None,
                    "weights": pred["weights"][0].tolist(),
                    "nuisance": pred["nuisance"][0][0].tolist(),
                }
            )
            if len(panels) < 12:
                n = normals(h, 128 / (256 * 0.68))
                rake = 0.2 + 0.8 * (n @ np.array([0.894, 0, 0.447]))
                panels.append(
                    (
                        f"{i}  {rows[i]['kind']}",
                        [
                            images[i, 0] / 255,
                            0.92 + h / 3,
                            0.5 + n * 0.5,
                            rake,
                            view[0, 0].cpu().numpy(),
                            diff[0, 0].cpu().numpy(),
                        ],
                    )
                )
                np.savez(
                    out / f"prediction_{i}.npz",
                    **{
                        j: pred[j].cpu().numpy()
                        for j in ("H_candidates", "weights", "scales", "visibility")
                    },
                    gauge=pred["gauge"],
                    grid=pred["nuisance"][1].cpu().numpy(),
                    provenance=rows[i]["page"],
                )
    gallery(
        out / "real_inverse_gallery.png",
        ["input", "H", "normal", "raking", "render", "residual"],
        panels,
    )
    dump(out / "real.json", log)


def evaluate(cfg, arm, split, limit, device):
    from concurrent.futures import ThreadPoolExecutor

    spec = cfg["arms"][arm]
    base = ROOT / spec["stage"] / arm
    out = base / (split + (f"_{limit}" if limit else ""))
    if split == "test" and (out / "metrics.json").exists():
        raise FileExistsError("final evaluation already recorded")
    out.mkdir(parents=True, exist_ok=True)
    model = None
    if arm != "A0":
        import torch

        from .inverse import Inverse

        state = torch.load(base / "latest.pt", map_location="cpu", weights_only=True)
        model = Inverse(spec.get("k", 1), tuple(cfg["inverse"]["channels"])).to(device)
        model.load_state_dict(state["ema"])
        model.eval()
    path = ROOT / "manifests" / f"{split}.jsonl"
    manifest = read(path.with_suffix(".json"))
    bank = Bank()
    if (
        digest(path) != manifest["manifest"]
        or digest(bank.path / "manifest.json") != manifest["bank"]
    ):
        raise ValueError("manifest changed")
    grouped = defaultdict(list)
    started = time.monotonic()

    def one(line):
        return validate_scene(
            bank, json.loads(line), spec["renderer"], model, device, manifest["size"]
        )

    with (
        ThreadPoolExecutor(6 if model is None else 1) as executor,
        (out / "metrics.jsonl").open("w") as f,
    ):
        lines = path.read_text(encoding="utf8").splitlines()[:limit]
        for i, batch in enumerate(executor.map(one, lines)):
            for r in batch:
                f.write(json.dumps(r, default=float, allow_nan=False) + "\n")
                grouped[r["scene"].split("/")[0]].append(r)
            if i % 250 == 0:
                print(arm, split, i, round(time.monotonic() - started, 2), flush=True)
    sums = {}
    for name, g in grouped.items():
        sums[name] = {
            k: float(np.mean([row[k] for row in g]))
            for k in g[0]
            if k not in ("scene", "view", "mode", "winning_head")
        }
        sums[name].update(
            examples=len(g),
            usage=(
                np.bincount([r["winning_head"] for r in g], minlength=spec.get("k", 1))
                / len(g)
            ).tolist(),
        )
    dump(
        out / "metrics.json",
        {
            "arm": arm,
            "manifest": manifest["manifest"],
            "seconds": time.monotonic() - started,
            "renderer": spec["renderer"],
            "results": sums,
        },
    )
    if model is not None:
        real_gallery(model, bank, device, split, out, spec["renderer"])
    return sums
