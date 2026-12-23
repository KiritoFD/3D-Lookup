"""Measure actual bounded CPU scene production, excluding launch and warmup."""

import time
from pathlib import Path

from stele_train.pool import Pool


def main():
    import numpy as np

    from stele_train.protocol_v71 import stream

    for workers in (32, 44, 52):
        with Pool(
            workers,
            256,
            bank=Path("runs/v61/kai_sw1"),
            slots=workers * 8,
            controls=False,
        ) as pool:
            it = pool.stream(stream(0, 733, None, 0.3))
            for _ in range(workers * 2):
                next(it)
            t = time.monotonic()
            times = [next(it)[2]["G_only"] for _ in range(960)]
            print(
                {
                    "workers": workers,
                    "scenes_s": round(len(times) / (time.monotonic() - t), 2),
                    "producer_ms": np.percentile(times, [50, 95]).tolist(),
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
