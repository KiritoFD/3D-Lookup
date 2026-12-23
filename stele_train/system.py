"""Linux topology and headroom, also usable for CPU tests on Windows."""

import os
import platform
import subprocess
import sys
from pathlib import Path

from .common import ROOT, dump

GIB = 2**30


def number(path):
    p = Path(path)
    if not p.exists():
        return None
    s = p.read_text().strip()
    return int(s) if s.isdigit() and int(s) < 2**60 else None


def memory():
    import psutil

    available = psutil.virtual_memory().available
    cf = Path("/sys/fs/cgroup")
    if (cf / "memory.current").exists():
        used = number(cf / "memory.current")
        limits = [number(cf / f) for f in ("memory.max", "memory.high")]
    else:
        used = number(cf / "memory/memory.usage_in_bytes")
        limits = [number(cf / "memory/memory.limit_in_bytes")]
    room = min(
        [available] + [max(0, lim - used) for lim in limits if lim and used is not None]
    )
    reserve = max(24 * GIB, room // 5)
    events = cf / "memory.events"
    return {
        "available": available,
        "current": used,
        "headroom": room,
        "reserve": reserve,
        "cap": max(0, min(110 * GIB, int(0.7 * room), room - reserve)),
        "events": dict(line.split() for line in events.read_text().splitlines())
        if events.exists()
        else {},
    }


def topology():
    allowed = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else range(os.cpu_count() or 1)
    )
    seen, nodes = set(), {}
    for cpu in allowed:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        siblings = root / "topology/thread_siblings_list"
        core = siblings.read_text().strip() if siblings.exists() else str(cpu)
        if core not in seen:
            node = next(root.glob("node[0-9]*"), Path("node0"))
            nodes.setdefault(int(node.name[4:]), []).append(cpu)
            seen.add(core)
    f = Path("/sys/fs/cgroup/cpu.max")
    cap = len(seen)
    if f.exists():
        quota, period = f.read_text().split()
        if quota != "max":
            cap = min(cap, max(1, int(quota) // int(period)))
    else:
        quota = number("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        if quota:
            cap = min(
                cap, max(1, quota // number("/sys/fs/cgroup/cpu/cpu.cfs_period_us"))
            )
    return nodes, cap


def cores(count, policy="dual"):
    nodes, cap = topology()
    groups = list(nodes.values())
    cpus = (
        max(groups, key=len)
        if policy == "single"
        else [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
    )
    if not 1 <= count <= min(len(cpus), cap):
        raise ValueError(f"{count} workers exceed {policy} physical/quota capacity")
    return cpus[-count:]


def preflight(output=ROOT / "preflight"):
    output.mkdir(parents=True, exist_ok=True)
    commands = """date -Iseconds
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
numactl --hardware
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
cat /proc/self/cgroup
for f in /sys/fs/cgroup/{cpu.max,cpu.stat,cpuset.cpus.effective,cpuset.mems.effective,memory.max,memory.current,memory.high,memory.events,cpu/cpu.cfs*,memory/memory.limit_in_bytes,memory/memory.usage_in_bytes}; do if test -r "$f"; then echo "$f"; cat "$f"; fi; done
free -h
grep -E 'MemAvailable|SwapTotal|Shmem|Cached' /proc/meminfo
df -h /dev/shm . /tmp
df -i .
ulimit -a
cat /sys/devices/system/node/node*/meminfo"""
    with (output / "environment.txt").open("w") as out:
        for cmd in commands.splitlines():
            print("$", cmd, file=out, flush=True)
            status = subprocess.run(
                ["bash", "-c", cmd], stdout=out, stderr=subprocess.STDOUT, check=False
            )
            if status.returncode:
                print("exit", status.returncode, file=out)
    import importlib.metadata as md

    import cv2

    cv2.setNumThreads(1)
    from threadpoolctl import threadpool_info

    info = {
        "cpu": topology(),
        "memory": memory(),
        "gpu": None,
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {
            k: md.version(k)
            for k in [
                "numpy",
                "scipy",
                "torch",
                "Pillow",
                "psutil",
                "PyYAML",
                "fonttools",
            ]
        },
        "cv2": cv2.__version__,
        "threadpools": threadpool_info(),
    }
    dump(output / "host.json", info)
    print(info["cpu"], info["memory"], "GPU deferred")


if __name__ == "__main__":
    preflight()
