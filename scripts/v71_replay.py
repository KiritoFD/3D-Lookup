"""CPU-only replay of an approved V7.1 bundle on a real crop or one simulated scene."""

import argparse
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from PIL import Image

from stele_train.common import digest, dump, read
from stele_train.damage import shade
from stele_train.eval_v71 import _render_single
from stele_train.geometry import scene
from stele_train.kai_bank import KaiBank
from stele_train.protocol_v71 import params
from stele_train.rubbing_torch import Renderer
from stele_train.yd_net import YDNet, real_obs_loss


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=Path("runs/yd_ds_v71_64h"))
    cli.add_argument("--out", type=Path, required=True)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--image", type=Path)
    choice.add_argument("--scene", type=int)
    args = cli.parse_args()
    torch.set_num_threads(2)
    folder = args.run / "final"
    manifest = read(folder / "frozen.json")
    for key, file in (
        ("weights", "yd_ema.pt"),
        ("ds", "ds_sampler.json"),
        ("rubbing", "rubbing.json"),
    ):
        if digest(folder / file) != manifest[key]:
            raise ValueError("bundle mismatch: " + key)
    checkpoint = torch.load(folder / "yd_ema.pt", map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    yd, rc, cr = cfg["yd"], cfg["renderer"], checkpoint["cr"]
    renderer = Renderer(
        rc["mode"],
        rc["eps"],
        rc["drop"],
        chunk=rc["bwd_chunk"],
        fast=rc.get("fast", False),
    )
    model = YDNet(
        yd["channels"],
        yd["attention"],
        yd["use_grid"],
        yd["grid_amp"],
        {"fixed_gamma": cr["gamma"], "fixed_psf": cr["psf"]},
    ).eval()
    model.load_state_dict(checkpoint["ema"])
    size = rc["central_roi"]
    bundle = {}
    if args.image:
        with Image.open(args.image) as im:
            if im.size not in ((size, size), (rc["parent_crop"],) * 2):
                raise ValueError("expected 256 or 384 square grayscale rubbing")
            image = (
                torch.from_numpy(np.array(im.convert("L"))).float()[None, None] / 255
            )
        meta = {"input": str(args.image), "sha256": digest(args.image)}
    else:
        ds = read(folder / "ds_sampler.json")
        override = None
        if ds.get("block") == "Cg":
            override = params(ds, np.random.default_rng(args.scene), 1)[0][0]
        s = scene(
            KaiBank(cfg["data"]["kai_bank"]),
            args.scene,
            size,
            split="val",
            overrides=override,
            background=False,
        )
        meta = dict(s["meta"], overrides=override)
        image, h = _render_single(
            renderer,
            s["Hd"],
            meta,
            cr,
            size,
            torch.device("cpu"),
            seed_torch=args.scene,
            scales=rc["scales"],
        )
        bundle["D_sim"] = -h[0, 0].numpy()
        a = (s["Hd"].shape[0] - size) // 2
        bundle["H0"] = s["H0"][a : a + size, a : a + size]
    pred = model(image)
    a = (image.size(-1) - size) // 2
    window = (..., slice(a, a + size), slice(a, a + size))
    d = pred["D"][window]
    rgb, normals = shade(-d, 128.0 / round(0.68 * size))
    obs = image[window]
    _, _, rendered = real_obs_loss(
        pred, obs, torch.ones_like(obs), renderer, scales=rc["scales"]
    )
    bundle.update(
        D=d[0, 0].numpy(),
        Y=obs[0, 0].numpy(),
        raking=rgb[0].numpy(),
        normals=normals[0].numpy(),
        rerender=rendered[0, 0].numpy(),
    )
    if not all(np.isfinite(value).all() for value in bundle.values()):
        raise FloatingPointError("nonfinite replay")
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "relative.npz", **bundle)
    dump(
        args.out / "meta.json",
        dict(
            meta, weights=manifest["weights"], halo=a, unit="relative D inward positive"
        ),
    )
    cols = [obs, rendered, (obs - rendered).abs(), (0.85 - d / 3).clamp(0, 1), rgb]
    wall = torch.cat([x[0].expand(3, -1, -1) for x in cols], -1)
    Image.fromarray((wall * 255).byte().permute(1, 2, 0).numpy()).save(
        args.out / "panel.png"
    )


if __name__ == "__main__":
    main()
