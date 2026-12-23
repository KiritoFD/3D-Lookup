"""Bounded, deterministic mmap ring. The consumer owns each slot until release."""

import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np

from .common import ROOT, parent
from .system import cores, memory


def _producer(channel, cpu, path, bank_path, shape, dtype, size, parent_size=None, native_sheet=False):
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {cpu})
        from .geometry import scene, scene_native_sheet

        bank_dir = Path(bank_path)
        if (bank_dir / "bank.json").exists():
            from .kai_bank import KaiBank

            bank = KaiBank(bank_dir)
        else:
            from .glyph_bank import Bank

            bank = Bank(bank_dir)
        data = np.memmap(path, dtype=dtype, mode="r+", shape=shape)
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
            raise RuntimeError("producer inherited a live CUDA context")
        channel.send(("ready", cpu))
        while True:
            job = channel.recv()
            if job is None:
                break
            slot, generation, recipe = job
            t = time.perf_counter()
            if native_sheet:
                sample = scene_native_sheet(
                    bank,
                    roi_size=size,
                    parent_size=parent_size or shape[-1],
                    controls=shape[1] == 10,
                    **recipe,
                )
            else:
                sample = scene(bank, size=size, controls=shape[1] == 10, **recipe)
            g_ms = (time.perf_counter() - t) * 1000
            data[slot, 0] = sample["Hd"]
            if shape[1] == 2:
                data[slot, 1] = sample["H0"]
            elif shape[1] == 10:
                for i, plane in enumerate(sample["controls"], 1):
                    data[slot, i] = plane
            error = 0.0
            if generation == 1 and dtype == "float16":
                error = float(abs(data[slot, 0].astype("f4") - sample["Hd"]).max())
            channel.send(
                ("ok", slot, generation, sample["meta"], g_ms, sample["bank_ms"], error)
            )
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        channel.send(("error", traceback.format_exc()))
        raise
    finally:
        channel.close()


class Pool:
    def __init__(
        self,
        workers,
        size=256,
        bank=ROOT / "kai_sw1",
        store=ROOT / "scratch",
        slots=None,
        policy="dual",
        audit=False,
        timeout=120,
        controls=False,
        parent_size=None,
        native_sheet=False,
    ):
        self.cpus = cores(workers, policy)
        self.count = workers
        self.slots = slots or workers * 3
        if self.slots < workers:
            raise ValueError("Need at least one slot per worker")
        self.size, self.timeout = size, timeout
        self.native_sheet = bool(native_sheet)
        self.parent_size = int(parent_size) if parent_size is not None else parent(size)
        self.shape = (
            self.slots,
            10 if controls else 2 if audit else 1,
            self.parent_size,
            self.parent_size,
        )
        self.dtype = "float32" if audit else "float16"
        self.nbytes = int(np.prod(self.shape)) * np.dtype(self.dtype).itemsize
        self.bank, self.store = Path(bank), Path(store)

    def __enter__(self):
        self.store.mkdir(parents=True, exist_ok=True)
        self.start_mem = memory()
        if (
            self.nbytes + self.count * 192 * 2**20 > self.start_mem["cap"]
            or self.nbytes + 2**30 > shutil.disk_usage(self.store).free
        ):
            raise MemoryError("insufficient RAM or disk headroom")
        self.folder = tempfile.TemporaryDirectory(dir=self.store)
        path = Path(self.folder.name) / "ring"
        self.children = []
        self.gen = [0] * self.slots
        self.busy = set()
        self.pending = deque()
        self.poll_log = []
        self.next_poll = 0
        try:
            with path.open("wb") as f:
                if hasattr(os, "posix_fallocate"):
                    os.posix_fallocate(f.fileno(), 0, self.nbytes)
                else:
                    f.truncate(self.nbytes)
            self.data = np.memmap(path, dtype=self.dtype, mode="r", shape=self.shape)
            ctx = mp.get_context("spawn")
            for cpu in self.cpus:
                src, dst = ctx.Pipe()
                proc = ctx.Process(
                    target=_producer,
                    args=(
                        dst,
                        cpu,
                        path,
                        self.bank,
                        self.shape,
                        self.dtype,
                        self.size,
                        self.parent_size,
                        self.native_sheet,
                    ),
                )
                proc.start()
                dst.close()
                self.children.append((proc, src))
            for i, cpu in enumerate(self.cpus):
                if self._recv(i) != ("ready", cpu):
                    raise RuntimeError("Unexpected producer greeting")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def _recv(self, i):
        p, conn = self.children[i]
        if not conn.poll(self.timeout):
            raise TimeoutError(f"worker {p.pid} timeout")
        try:
            result = conn.recv()
        except EOFError as e:
            p.join(0.2)
            raise RuntimeError(f"producer {p.pid} exit {p.exitcode}") from e
        if result[0] == "error":
            raise RuntimeError(result[1])
        return result

    def monitor(self):
        if time.monotonic() < self.next_poll:
            return
        self.next_poll = time.monotonic() + 15
        state = memory()
        pss = 0
        for p, _ in self.children:
            f = Path(f"/proc/{p.pid}/smaps_rollup")
            if f.exists():
                pss += next(
                    int(s.split()[1]) * 1024
                    for s in f.read_text().splitlines()
                    if s.startswith("Pss:")
                )
        self.poll_log.append(
            dict(time=time.time(), pss=pss, queue=len(self.pending), **state)
        )
        if state["headroom"] < self.start_mem["reserve"] or int(
            state["events"].get("oom_kill", 0)
        ) > int(self.start_mem["events"].get("oom_kill", 0)):
            raise MemoryError("Stop refill: cgroup or host memory pressure")

    def stream(self, recipes):
        if self.busy:
            raise RuntimeError("previous stream not drained")
        work = iter(recipes)

        def submit(slot):
            params = next(work, None)
            if params is None:
                return
            if slot in self.busy:
                raise RuntimeError("leased slot")
            self.gen[slot] += 1
            self.busy.add(slot)
            self.children[slot % self.count][1].send((slot, self.gen[slot], params))
            self.pending.append(slot)

        for i in range(self.slots):
            submit(i)
        while self.pending:
            self.monitor()
            slot = self.pending.popleft()
            start = time.perf_counter()
            _, got, generation, meta, g_ms, bank_ms, error = self._recv(
                slot % self.count
            )
            wait = time.perf_counter() - start
            if got != slot or generation != self.gen[slot]:
                raise RuntimeError("stale slot or unordered message")
            # Copy before release. GPU DMA is always sourced from separate staging.
            batch = self.data[slot].copy()
            assemble = time.perf_counter() - start - wait
            self.busy.remove(slot)
            submit(slot)
            yield (
                batch,
                meta,
                {
                    "G_only": g_ms - bank_ms,
                    "bank_read": bank_ms,
                    "assemble": assemble * 1000,
                    "queue_wait": wait * 1000,
                    "quantization_max": error,
                },
            )

    def __exit__(self, *exc):
        for p, c in self.children:
            if p.is_alive() and not self.pending:
                try:
                    c.send(None)
                except (BrokenPipeError, OSError):
                    pass
            elif p.is_alive():
                p.terminate()
        for p, c in self.children:
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join()
            c.close()
        if hasattr(self, "data"):
            self.data._mmap.close()
        self.folder.cleanup()


import queue
import threading


class Prefetcher:
    """Background batch assembler overlapping Pool IPC + np.stack with GPU compute."""

    def __init__(self, source, batch_size: int, depth: int = 3):
        self._source = source
        self._batch = batch_size
        self._q: queue.Queue = queue.Queue(maxsize=max(1, depth))
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        try:
            while not self._stop.is_set():
                samples = [next(self._source) for _ in range(self._batch)]
                arrays, metas, _ = zip(*samples, strict=True)
                item = ("ok", np.ascontiguousarray(np.stack(arrays)), metas)
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except StopIteration:
            while not self._stop.is_set():
                try:
                    self._q.put(("eof", None, None), timeout=0.5)
                    break
                except queue.Full:
                    continue
        except BaseException as exc:
            while not self._stop.is_set():
                try:
                    self._q.put(("err", exc, None), timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self):
        kind, payload, metas = self._q.get()
        if kind == "err":
            raise payload
        if kind == "eof":
            raise StopIteration
        return payload, metas

    def close(self):
        self._stop.set()
        self._t.join(timeout=2.0)


class Staging:
    """Fixed-size pinned buffers, one copy stream; events guard host reuse."""

    def __init__(self, shape, buffers=3):
        import torch

        self.buffers = [
            torch.empty(shape, dtype=torch.float16, pin_memory=True)
            for _ in range(buffers)
        ]
        self.stream = torch.cuda.Stream()
        self.events = [None] * buffers
        self.index = 0

    def put(self, array):
        import torch

        i = self.index
        self.index = (i + 1) % len(self.buffers)
        if self.events[i] is not None:
            self.events[i].synchronize()
        dst = self.buffers[i][: len(array)]
        dst.copy_(torch.from_numpy(array))
        with torch.cuda.stream(self.stream):
            x = dst.to("cuda", non_blocking=True)
            self.events[i] = self.stream.record_event()
        current = torch.cuda.current_stream()
        current.wait_event(self.events[i])
        x.record_stream(current)
        return x
