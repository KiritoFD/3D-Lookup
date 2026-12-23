"""One CPU optimizer update per path and architecture, never a training result."""

import time

import numpy as np
import torch

from .common import ROOT, SEED, dump
from .geometry import scene
from .glyph_bank import Bank
from .inverse import Inverse
from .losses import pair, real
from .rubbing_cpu import render
from .rubbing_torch import Renderer
from .train_pair import real_batch, synthetic


def main(size=128):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    bank = Bank()
    real_bank = bank.real()
    samples = [scene(bank, i, size) for i in range(4)]
    block = np.stack([s["Hd"] for s in samples])[:, None]
    metas = [s["meta"] for s in samples]
    renderer = Renderer().eval().requires_grad_(False)
    before = {k: v.clone() for k, v in renderer.state_dict().items()}
    data = synthetic(block, metas, renderer, "cpu")
    ref = render(block[0, 0], metas[0])
    error = float(np.max(abs(data["image"][0, 0].numpy() - ref["I"])))
    print("paired torch CPU vs independent reference", error)
    assert error < 3e-4 and torch.equal(data["target"][0], data["target"][-1])
    assert not torch.equal(data["image"][0], data["image"][-1])
    results = {}
    for k in [1, 4]:
        model = Inverse(k=k)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        record = {"parameters": sum(p.numel() for p in model.parameters())}
        for kind in ("paired", "real"):
            t = time.monotonic()
            opt.zero_grad(set_to_none=True)
            if kind == "paired":
                pred = model(data["image"], data["valid"], data["context"])
                loss, stats = pair(
                    pred,
                    data["target"],
                    data["valid"],
                    data["spacing"],
                    nuisance=data["ink"],
                    visibility=data["visibility"],
                    siblings=data["siblings"],
                )
            else:
                image, valid, context, _ids = real_batch(
                    real_bank, "train", SEED, 1, size, "cpu"
                )
                pred = model(image, valid, context)
                loss, stats = real(pred, image, valid, renderer)
            pred["H_candidates"].retain_grad()
            loss.backward()
            grad = pred["H_candidates"].grad.norm().item()
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
            )
            assert (
                grad > 0
                and torch.isfinite(loss)
                and norm > 0
                and not any(p.requires_grad for p in renderer.parameters())
            )
            opt.step()
            record[kind] = {
                "loss": float(loss.detach()),
                "H_grad": grad,
                "grad_norm": norm,
                "wall_s": time.monotonic() - t,
                "resp": stats["responsibility"].mean(0).tolist(),
            }
            print(k, kind, record[kind], flush=True)
        results[str(k)] = record
    assert all(
        torch.equal(v, renderer.state_dict()[name]) for name, v in before.items()
    )
    assert not torch.cuda.is_initialized()
    dump(
        ROOT / "p0" / "cpu_smoke.json",
        {"results": results, "max_ref_error": error, "device": "cpu", "size": size},
    )


if __name__ == "__main__":
    main()
