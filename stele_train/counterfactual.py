"""Frozen split stress tests. Geometry labels stay separate for each rendering."""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .common import ROOT, dump
from .evaluate import gallery
from .geometry import scene
from .glyph_bank import Bank
from .rubbing_cpu import nuisance, render, view_recipe


def multi(bank, i):
    sid = f"ambiguity/{i}"

    def prepare(depth):
        return scene(
            bank,
            sid,
            256,
            "val",
            kind="ttf",
            glyph_split="train",
            mode="spall",
            background=False,
            overrides={"rough": 0.0, "edge": 0.0, "depth": depth},
        )

    shallow = prepare(0.24)
    deep = prepare(1.55)
    assert np.array_equal(shallow["H0"], deep["H0"])
    m = deep["meta"]
    a, b, w, _ = m["crop_transform"]
    roi = np.s_[b : b + w, a : a + w]
    h = shallow["Hd"]
    loss = h - deep["Hd"]
    total = loss[roi].sum(0)
    split = int(np.searchsorted(total.cumsum(), total.sum() / 2))
    split = int(np.clip(split, 32, 224))
    left = np.clip(0.5 + (a + split - np.arange(len(h), dtype="f4")) / 8, 0, 1)
    patches = [loss * left, loss * (1 - left)]
    candidates = [h, h - patches[0], h - patches[1], deep["Hd"]]
    views = [render(hd, m) for hd in candidates]
    contacts = np.stack([v["contact"] for v in views])
    # Deliberate observation ambiguity: match the lower envelope by removing ink
    # only, without changing the material or assigning one prediction two labels.
    theta, ink, paper, _, _ = nuisance(view_recipe(m), len(h))
    images = []
    for contact in contacts:
        atten = np.clip(contacts.min(0) / np.maximum(contact, 1e-8), 0.02, 1.0)
        M = cv2.GaussianBlur(ink[roi] * contact * atten, (3, 3), 0.7)
        raw = (
            theta["black"] + (paper[roi] - theta["black"]) * np.exp(-M) + theta["stain"]
        )
        images.append(
            cv2.GaussianBlur(raw, (13, 13), theta["psf"]).clip(0, 1) ** theta["gamma"]
        )
    delta = np.ptp(images, axis=0)
    diffs = [float(part[roi].mean()) for part in patches]
    ok = bool(
        delta.mean() < 0.015 and np.quantile(delta, 0.95) < 0.05 and min(diffs) > 0.015
    )
    return (
        {
            "scene_id": sid,
            "split_x": split,
            "delta_mean": float(delta.mean()),
            "p95": float(np.quantile(delta, 0.95)),
            "delta_depth": diffs,
            "eligible": ok,
        },
        [hd[roi] for hd in candidates],
        images,
    )


def stress(count=2048):
    bank = Bank()
    out = ROOT / "p0"
    start = time.monotonic()

    def one(i):
        s = scene(
            bank, f"stress/{i}", 128, "val", mode="ink_only" if i % 6 == 0 else None
        )
        m = s["meta"]
        h = s["Hd"]
        view = render(h, m)
        if i % 6 == 0:
            assert np.array_equal(h, s["H0"])
        assert (
            np.isfinite(view["I"]).all()
            and 0 <= view["I"].min() <= view["I"].max() <= 1
        )
        return {
            "i": i,
            "mode": m["theta_g"]["mode"],
            "mean": float(view["I"].mean()),
            "loss": float(s["material_loss"].mean()),
            "paper_only": i % 6 == 0,
        }

    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(one, range(count)))
        dump(
            out / "stress.json",
            {"count": count, "seconds": time.monotonic() - start, "items": rows},
        )
        print("random render stress", len(rows), time.monotonic() - start, flush=True)
        # Bound in-flight panels; only the first accepted groups are illustrated.
        cases = []
        panels = []
        for offset in range(0, 128, 4):
            for r, heights, images in ex.map(
                lambda i: multi(bank, i), range(offset, offset + 4)
            ):
                cases.append(r)
                if r["eligible"] and len(panels) < 8:
                    panels.append(
                        (
                            r["scene_id"] + "   I range {:.4f}".format(r["delta_mean"]),
                            images,
                        )
                    )
                    panels.append(("relative heights", [0.92 + h / 3 for h in heights]))
            if offset % 32 == 0:
                print("ambiguity", offset, flush=True)
        dump(
            out / "ambiguity.json",
            {
                "groups": cases,
                "eligible": sum(r["eligible"] for r in cases),
                "condition": "fixed contact envelope, 2 independent regions, attenuation >= .02",
            },
        )
        if panels:
            gallery(
                out / "same_rubbing_diff_depth.png",
                ["shallow", "left", "right", "both"],
                panels,
                192,
            )
    print("finished", time.monotonic() - start)


if __name__ == "__main__":
    stress()
