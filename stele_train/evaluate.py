"""CPU P0 paired renderer audit and fixed-scale galleries."""

import argparse
import time

import numpy as np
from PIL import Image, ImageDraw

from .common import ROOT, dump
from .geometry import scene
from .glyph_bank import Bank
from .rubbing_cpu import render


def normals(h, spacing):
    dy, dx = np.gradient(h.astype("f4"), spacing)
    n = np.stack([-dx, -dy, np.ones_like(h)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def metrics(pred, gt, spacing):
    residual = pred - gt
    n = normals(gt, spacing)
    cos = (normals(pred, spacing) * n).sum(-1).clip(-1, 1)
    dy, dx = np.gradient(residual, spacing)
    return {
        "mae": float(abs(residual).mean()),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "normal_deg": float(np.rad2deg(np.arccos(cos)).mean()),
        "grad_mae": float((abs(dx).mean() + abs(dy).mean()) * 0.5),
    }


def gallery(path, headers, rows, w=192):
    im = Image.new("RGB", (w * len(headers), 24 + len(rows) * (w + 20)), (22, 25, 28))
    draw = ImageDraw.Draw(im)
    for j, head in enumerate(headers):
        draw.text((j * w + 3, 4), head, fill="#ffe096")
    for i, (label, panels) in enumerate(rows):
        y = 24 + i * (w + 20)
        draw.text((4, y), str(label), fill="#c7dbe9")
        for j, a in enumerate(panels):
            if a is None:
                continue
            u = np.uint8(np.clip(a, 0, 1) * 255 + 0.5)
            im.paste(
                Image.fromarray(u).resize((w - 2, w - 2), Image.Resampling.LANCZOS),
                (w * j, y + 18),
            )
    im.save(path)


def primitives(n):
    y, x = np.mgrid[:n, :n].astype("f4") - n // 2
    rng = np.random.default_rng(13)
    return {
        "plane": x * 0,
        "inclined": 0.012 * x + 0.003 * y,
        "step": -(x < 0).astype("f4"),
        "V groove": -np.maximum(0, 1 - abs(x) / 3),
        "U groove": -np.exp(-((x / 2) ** 2)),
        "wide pit": -(x * x + y * y < (n * 0.27) ** 2).astype("f4"),
        "flat trench": -(abs(x) < 6).astype("f4"),
        "diagonal": -np.exp(-(((x + y) / 3) ** 2)),
        "chip": -np.maximum(0, 1 - abs(x) / 4)
        * rng.uniform(0.4, 1.3, x.shape).astype("f4"),
        "spike": ((x == 0) & (y == 0)).astype("f4"),
    }


def cpu_audit(count=256, size=256):
    folder = ROOT / "p0"
    folder.mkdir(parents=True, exist_ok=True)
    bank = Bank()
    info, real = bank.real()
    refs = [
        i
        for i, v in enumerate(info)
        if v["split"] == "val" and v["kind"] in ("partial", "severe")
    ]
    rng = np.random.default_rng(47)
    panels, blind, answers, records = [], [], [], []
    started = time.monotonic()
    for i in range(count):
        s = scene(bank, "paired/" + str(i), size, split="val")
        meta = s["meta"]
        a, b, w, _ = meta["crop_transform"]
        truth = s["Hd"][b : b + w, a : a + w]
        views = {m: render(s["Hd"], meta, mode=m) for m in ("R0", "R1h", "R1s")}
        soft = views["R1s"]
        if not all(
            np.isfinite(v["I"]).all()
            and v["I"].shape == (w, w)
            and 0 <= v["I"].min() <= v["I"].max() <= 1
            for v in views.values()
        ):
            raise ValueError(i)
        quant = render(s["Hd"].astype("f2").astype("f4"), meta)["I"]
        q = abs(quant - soft["I"])
        results = {
            m: metrics(-v["I"], truth, meta["pixel_spacing"]) for m, v in views.items()
        }
        records.append(
            {
                "scene": meta["scene_id"],
                "mode": meta["theta_g"]["mode"],
                "a0": results,
                "fp16_image_mean": float(q.mean()),
                "fp16_image_p99": float(np.quantile(q, 0.99)),
            }
        )
        if i < 48:
            ref = refs[i % len(refs)]
            imgs = {m: v["I"] for m, v in views.items()}
            imgs["real"] = real[ref, 0] / 255.0
            order = rng.permutation(list(imgs)).tolist()
            answers.append({"id": i, "order": order, "ref": ref, "scene": meta})
            blind.append((f"Set {i + 1:02d}", [imgs[k] for k in order]))
            panels.append(
                (
                    f"{i + 1:02d}  {meta['theta_g']['mode']}  {meta['source_group']}",
                    [imgs[k] for k in ("real", "R0", "R1h", "R1s")]
                    + [soft["gap"], soft["contact"]],
                )
            )
        if (i + 1) % 16 == 0:
            print(i + 1, "matches", round(time.monotonic() - started, 1), flush=True)
            if i < 48:
                tag = "" if i == 15 else f"_{(i + 1) // 16}"
                gallery(
                    folder / ("real_vs_synth_blind" + tag + ".png"),
                    list("ABCD"),
                    blind[-16:],
                    224,
                )
                gallery(
                    folder / ("matched" + tag + ".png"),
                    ["real", "V3 rub", "hard", "soft", "gap", "contact"],
                    panels[-16:],
                )
                dump(folder / "blind_key.json", answers)
    dump(folder / "matched.json", records)
    dump(
        folder / "a0.json",
        {
            "count": count,
            "wall_s": time.monotonic() - started,
            "mean": {
                m: {
                    k: np.mean([x["a0"][m][k] for x in records])
                    for k in records[0]["a0"][m]
                }
                for m in views
            },
            "fp16_max_p99": max(r["fp16_image_p99"] for r in records),
        },
    )
    controls(bank, folder, size, records)


def controls(bank, out, size, records):
    rows = []
    for k, levels in (
        ("depth", [0, 0.6, 1.8]),
        ("radius", [0.3, 0.7, 1.45]),
        ("edge", [0, 0.15, 0.55]),
        ("rough", [0, 0.35, 0.8]),
        ("anisotropic", [False, True]),
    ):
        for value in levels:
            opts = (
                {"overrides": {k: value}}
                if k != "anisotropic"
                else {"anisotropic": value}
            )
            s = scene(
                bank, "controls", size, "val", mode="spall", background=False, **opts
            )
            m = s["meta"]
            a, b, w, _ = m["crop_transform"]
            roi = np.s_[b : b + w, a : a + w]
            h = s["Hd"][roi]
            normal = normals(h, m["pixel_spacing"])
            light = 0.2 + 0.8 * (normal @ np.array([0.894, 0, 0.447]))
            rows.append(
                (
                    f"{k} = {value}",
                    [
                        0.92 + s["H0"][roi] / 3,
                        0.92 + h / 3,
                        s["material_loss"][roi] / 2,
                        normal * 0.5 + 0.5,
                        light,
                        render(s["Hd"], m)["I"],
                    ],
                )
            )
    gallery(
        out / "damage_controls.png",
        ["H0", "Hd", "loss", "normal", "raking", "soft"],
        rows,
        200,
    )
    siblings = []
    for i in range(6):
        s = scene(
            bank, "siblings/" + str(i), size, "val", kind="ttf", glyph_split="train"
        )
        siblings.append(
            (str(i), [render(s["Hd"], s["meta"], view=j)["I"] for j in range(5)])
        )
    gallery(
        out / "same_depth_diff_rubbing.png",
        [f"view {k}" for k in range(5)],
        siblings,
        224,
    )
    worst = sorted(records, key=lambda r: r["a0"]["R1s"]["mae"], reverse=True)[:6]
    failures = []
    for r in worst:
        s = scene(bank, r["scene"], size, "val")
        a, b, w, _ = s["meta"]["crop_transform"]
        gt = s["Hd"][b : b + w, a : a + w]
        img = render(s["Hd"], s["meta"])["I"]
        failures.append(
            (
                f"{r['scene']}  {r['mode']}",
                [img, 0.92 + gt / 3, 0.92 - img / 3, abs(gt + img)],
            )
        )
    gallery(out / "failure_cases.png", ["soft", "Hd", "A0", "abs error"], failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()
    cpu_audit(args.count, args.size)
