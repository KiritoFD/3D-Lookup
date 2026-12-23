"""Restart failed GPU2 workers with the same run identity. The wrapper holds flock."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def supervise(command, out, delays=(20, 60, 180)):
    terminating = False
    worker = None

    def stop(sig, _frame):
        nonlocal terminating
        terminating = True
        if worker is not None and worker.poll() is None:
            worker.send_signal(sig)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for attempt in range(len(delays) + 1):
        if terminating:
            return 0
        schedule = out / "schedule.json"
        if (
            schedule.exists()
            and time.time() >= json.loads(schedule.read_text())["deadline"] - 600
        ):
            return 124
        # Pass the launch lock through so killing the supervisor cannot allow a duplicate.
        worker = subprocess.Popen(command, start_new_session=True, pass_fds=(9,))
        print(
            f"[supervisor] {time.ctime()} worker={worker.pid} attempt={attempt + 1}",
            flush=True,
        )
        status = worker.wait()
        if terminating or status in (
            0,
            42,
            75,
            124,
            -signal.SIGTERM,
            -signal.SIGINT,
            -signal.SIGALRM,
        ):
            return status
        # Only the process group created by this supervisor owns these producers.
        try:
            os.killpg(worker.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        if attempt == len(delays):
            print(f"[supervisor] retry limit reached, exit={status}", flush=True)
            return status
        delay = delays[attempt]
        print(f"[supervisor] exit={status}, retry from disk in {delay}s", flush=True)
        for _ in range(delay):
            if terminating:
                return 0
            time.sleep(1)


if __name__ == "__main__":
    args = sys.argv[1:]
    out = (
        Path(args[args.index("--out") + 1])
        if "--out" in args
        else Path("runs/yd_ds_v71_64h")
    )
    cmd = [sys.executable, "-u", "scripts/v71_train.py", *args]
    sys.exit(supervise(cmd, out, () if "--smoke" in args else (20, 60, 180)))
