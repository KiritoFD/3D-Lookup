"""Serial FPHDR on GPU 0. GPU 2 is reserved for V6.1."""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from PIL import Image

ROOT = Path("real490")
SESSION = "ours490"
TOTAL = 490


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def expected_pages():
    records = load(ROOT / "inputs.json")
    expected = [r["page_id"] for r in records]
    names = Path("/root/Downloads/FPHDR_ACL2025/test490.txt").read_text(encoding="utf-8-sig").splitlines()
    if len(expected) != TOTAL or len(set(expected)) != TOTAL or [x + ".jpg" for x in expected] != names:
        raise ValueError("manifest is not exactly the supplied test490")
    return expected


def all_dgl_valid(pages, root=ROOT):
    for pid in pages:
        p = root / "pages" / pid
        for name in ("stage12_done.json", "stage1_boxes/det.json", "stage2_dgl/dgl_meta.json",
                     "stage2_dgl/dgl_mask.png", "stage2_dgl/dgl_draft.png"):
            if not (p / name).is_file():
                return False
        marker = load(p / "stage12_done.json")
        det = load(p / "stage1_boxes/det.json")
        dgl = load(p / "stage2_dgl/dgl_meta.json")
        if (pid != marker["page_id"] or pid != det["page_id"] or marker["n_det"] != len(det["detections"])
                or dgl["seed"] != 42 or dgl["num_timesteps"] != 30):
            return False
        for name in ("stage1_boxes/input_norm.png", "stage2_dgl/dgl_mask.png", "stage2_dgl/dgl_draft.png"):
            with Image.open(p / name) as image:
                if image.size != (det["width"], det["height"]):
                    return False
                image.verify()
    return True


def free_mib(gpu):
    return int(subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        timeout=20, text=True).strip())


def port_busy(port):
    for name in ("tcp", "tcp6"):
        for row in Path("/proc/net", name).read_text().splitlines()[1:]:
            fields = row.split()
            if int(fields[1].split(":")[-1], 16) == port and fields[3] == "01":
                return True
    return False


def owned_service(pid, start, required, gpu):
    path = Path("/proc", str(pid))
    if not path.exists():
        return False
    argv = (path / "cmdline").read_bytes().decode().strip("\0").split("\0")
    if not argv[0]:
        return False
    env = (path / "environ").read_bytes().split(b"\0")
    return ((path / "stat").read_text().split()[21] == str(start)
            and all(value in argv for value in required) and f"CUDA_VISIBLE_DEVICES={gpu}".encode() in env)


def release_dgl(identity):
    pid = identity["pid"]
    required = ["/root/Test/demo/restore_demo/unihir_service.py", "--port", "6006", "--residency", "expert"]
    if not owned_service(pid, identity["start"], required, 2):
        if Path("/proc", str(pid)).exists() or free_mib(2) < 18000:
            raise RuntimeError("GPU2 service identity changed; leaving it untouched")
        return
    for _ in range(3):
        if port_busy(6006):
            return
        time.sleep(3)
    if owned_service(pid, identity["start"], required, 2) and not port_busy(6006):
        print("All DGL verified. Releasing identified UniHIR service", pid, flush=True)
        os.kill(pid, signal.SIGTERM)
        for _ in range(60):
            if not Path("/proc", str(pid)).exists():
                break
            time.sleep(1)


def panes():
    lines = subprocess.check_output(
        ["./tmux", "list-panes", "-s", "-t", SESSION, "-F", "#{window_name} #{pane_dead} #{pane_pid}"],
        text=True, timeout=10)
    return {name: (dead == "0", int(pid)) for name, dead, pid in (s.split() for s in lines.splitlines())}


def ensure(name, state, attempts):
    if name in state and state[name][0]:
        return
    key = "render0" if name == "render" else name
    if attempts.get(key, 0) >= 4:
        raise RuntimeError(f"{name}: restart budget exhausted")
    attempts[key] = attempts.get(key, 0) + 1
    write(Path("restarts.json"), attempts)
    print(time.strftime("%F %T"), "launching", key, attempts[key], flush=True)
    log = "text0" if name == "text" else name
    command = f"exec bash code/run_fphdr490_tmux.sh {name} >>{log}.log 2>&1"
    args = (["respawn-pane", "-t", SESSION + ":" + name] if name in state else
            ["new-window", "-d", "-t", SESSION, "-n", name])
    subprocess.run(["./tmux", *args, "-c", str(Path.cwd()), command], check=True, timeout=15)


def stop_vlm(state):
    if "vlm0" not in state or not state["vlm0"][0]:
        return
    shell = state["vlm0"][1]
    for pid in Path(f"/proc/{shell}/task/{shell}/children").read_text().split():
        proc = Path("/proc", pid)
        if not proc.exists():
            continue
        cmd = (proc / "cmdline").read_bytes().split(b"\0")
        if b"fphdr-q27" in cmd and b"18048" in cmd and (proc / "cwd").resolve() == Path.cwd():
            Path("vlm.complete").touch()
            if (Path(f"/proc/{shell}/cmdline").read_bytes().split(b"\0")[:2] == [b"bash", b"vlm0.sh"]
                    and Path(f"/proc/{shell}/cwd").resolve() == Path.cwd()):
                os.kill(shell, signal.SIGTERM)
            os.kill(int(pid), signal.SIGTERM)


def progress(pages):
    result = {}
    for stage, marker in [("dgl", "stage12_done.json"), ("text", "stage3_done.json"),
                          ("rendered", "stage4_done.json")]:
        found = [pid for pid in pages if (ROOT / "pages" / pid / marker).is_file()]
        result[stage] = len(found)
    index_path = ROOT / "image_inputs/index.json"
    idx = load(index_path) if index_path.exists() else {"pages": [], "slots": 0}
    if len({x["page_id"] for x in idx["pages"]}) != len(idx["pages"]) or not {x["page_id"] for x in idx["pages"]} <= set(pages):
        raise ValueError("unexpected page in handoff index")
    result["verified"] = len({x["page_id"] for x in idx["pages"]})
    result["slots"] = idx["slots"]
    return result


def inputs_active():
    import fcntl

    with Path("inputs.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def render_guard(ids):
    stats = progress(ids)
    if not ready_to_render(stats) or inputs_active():
        raise RuntimeError("DGL or disk queue not ready")
    gate = load(ROOT / "dgl.verified.json")
    if gate["manifest_sha256"] != hashlib.sha256((ROOT / "inputs.json").read_bytes()).hexdigest():
        raise RuntimeError("manifest changed")
    if port_busy(18048) or free_mib(0) < 17000 or not all_dgl_valid(ids):
        raise RuntimeError("GPU 0 or DGL validation failed")
    index = load(ROOT / "image_inputs/index.json")
    if index["total"] != TOTAL or index["verified"] != TOTAL or sum(x["n_slots"] for x in index["pages"]) != index["slots"]:
        raise ValueError("inconsistent image input index")
    for entry in index["pages"]:
        pid = entry["page_id"]
        manifest = ROOT / "image_inputs" / pid / "page.json"
        if (hashlib.sha256(manifest.read_bytes()).hexdigest() != entry["sha256"]
                or load(ROOT / "pages" / pid / "stage3_done.json")["n_submit"] != entry["n_slots"]):
            raise ValueError(f"invalid handoff {pid}")


def ready_to_render(stats):
    return all(stats[k] == TOTAL for k in ("dgl", "text", "verified"))


def supervise():
    import fcntl

    lock = Path("scheduler.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ids = expected_pages()
    attempts = load(Path("restarts.json")) if Path("restarts.json").exists() else {}
    gate = ROOT / "dgl.verified.json"
    last = None
    failures = 0
    for _ in range(28800):
        try:
            if shutil.disk_usage(ROOT).free < 40 * 1024**3:
                raise RuntimeError("low disk space")
            stats = progress(ids)
            state = panes()
            if stats["dgl"] < TOTAL:
                if not inputs_active():
                    ensure("inputs", state, attempts)
            elif not gate.exists():
                if not all_dgl_valid(ids):
                    raise RuntimeError("DGL verification failed")
                write(gate, {"pages": TOTAL, "manifest_sha256": hashlib.sha256((ROOT/"inputs.json").read_bytes()).hexdigest()})
            if stats["text"] < TOTAL:
                ensure("vlm0", state, attempts)
                ensure("text", state, attempts)
            else:
                stop_vlm(state)
            if stats["verified"] < TOTAL:
                ensure("handoff", state, attempts)
            phase = "preimage"
            if stats["dgl"] == TOTAL and gate.is_file():
                if load(gate)["manifest_sha256"] != hashlib.sha256((ROOT/"inputs.json").read_bytes()).hexdigest():
                    raise RuntimeError("DGL manifest changed")
                if ready_to_render(stats) and stats["rendered"] < TOTAL and not inputs_active():
                    phase = "wait_for_GPU0"
                    if state.get("render", (False,))[0]:
                        phase = "Qwen-Image"
                    elif not any(state.get(k, (False,))[0] for k in ("vlm0", "text", "handoff")):
                        if free_mib(0) >= 17000 and not (ROOT/"stop_render_after_batch").exists():
                            ensure("render", state, attempts)
            complete = all(stats[key] == TOTAL for key in ("dgl", "text", "verified", "rendered"))
            draining = state.get("render", (False,))[0] and not ready_to_render(stats)
            report = {**stats, "mode":"serial_gpu0","gpu0":"complete" if complete else phase,
                      "gpu2":"draining" if draining else "reserved_v61"}
            if report != last:
                print(time.strftime("%F %T"), report, flush=True)
                last = report
            write(ROOT / "status.json", {**report, "time": time.strftime("%F %T"), "target": TOTAL})
            if complete:
                return
            failures = 0
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            failures += 1
            print(time.strftime("%F %T"), "scheduler check failed", repr(exc), flush=True)
            if failures >= 10:
                raise
        time.sleep(30)
    raise TimeoutError("10-day supervision window reached")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--require-render", action="store_true")
    args = parser.parse_args()
    if args.require_render:
        render_guard(expected_pages())
    elif args.check:
        pages = expected_pages()
        done = [x for x in pages if (ROOT/"pages"/x/"stage12_done.json").exists()]
        print(progress(pages), panes())
        print("DGL partial validation:", bool(done) and all_dgl_valid(done), "all:", all_dgl_valid(pages))
    else:
        supervise()
