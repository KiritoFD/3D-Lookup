"""Account completed YD updates only, across checkpoint boundaries and arm changes."""

import json
import time
from pathlib import Path

import numpy as np

from .common import read


def completed_seconds(out, exclude=None):
    seconds = 0.0
    for path in (Path(out) / "yd").glob("*/stage_done.json"):
        if path.parent.name != exclude:
            seconds += float(read(path)["update_seconds"])
    return seconds


def recover_metrics(folder, step):
    """Keep the committed prefix, and archive any records beyond a durable save."""
    path = folder / "metrics.jsonl"
    if not path.exists():
        if step:
            raise ValueError("missing metrics for the training checkpoint")
        return 0.0
    seconds = 0.0
    with path.open("rb") as f:
        for i in range(1, step + 1):
            row = json.loads(f.readline())
            if row["step"] != i:
                raise ValueError("non-contiguous checkpoint history")
            seconds += max(0.0, row["s_step"] - row["wait_s"])
        end = f.tell()
        tail = f.read()
    if tail:
        (folder / f"uncommitted_{time.time_ns()}.jsonl").write_bytes(tail)
        with path.open("r+b") as f:
            f.truncate(end)
    return seconds


def forecast(durations, waits, step, remaining_wall, remaining_updates, cap, views):
    # Use a sliding window so the estimate follows the transition to real supervision.
    avg = float(np.mean(durations[-200:]))
    wait = float(np.mean(waits[-200:]))
    active = max(1e-6, avg - wait)
    extra = max(remaining_wall / avg, remaining_updates / active, 0)
    return {
        "window": min(200, len(durations)),
        "views_per_second": views / avg,
        "wait_fraction": wait / avg,
        "predicted_end_step": min(cap, step + int(np.ceil(extra))),
        "step_seconds": avg,
        "expected_remaining_train_s": min(cap - step, extra) * avg,
    }


def budget(cfg, out, arm, smoke):
    if smoke:
        return 0.0
    minimum = cfg["minimum_yd_hours"] * 3600
    left = max(0.0, minimum - completed_seconds(out, arm))
    if arm == "final_refine":
        return left
    if arm == "B2":
        return left / 2
    if arm == "A2":
        return left
    return 0.0
