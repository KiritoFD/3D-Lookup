import hashlib
import json
from pathlib import Path

import numpy as np

VERSION = "v61.1"
SEED = 20261223
ROOT = Path("runs/v61")
SPLITS = ("train", "val", "test")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        ),
        encoding="utf8",
    )
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def key(*parts):
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:16], "little")


def streams(scene, split="train", view=0, seed=SEED):
    if split not in SPLITS:
        raise ValueError(split)
    base = key(seed, split, scene, VERSION)
    seq = np.random.SeedSequence(base).spawn(5)
    for i in (3, 4):
        seq[i] = np.random.SeedSequence([*seq[i].generate_state(4), view])
    return base, [np.random.default_rng(s) for s in seq]


def radii(size):
    return tuple(max(1, round(x * size * 0.68)) for x in (0.04, 0.12, 0.32))


def parent(size):
    halo = 2 * max(radii(size)) + 8
    return max(320, ((size + 2 * halo + 31) // 32) * 32)
