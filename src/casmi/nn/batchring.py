from __future__ import annotations

import gc
import mmap
import multiprocessing as mp
import os
import threading
import time
import traceback
from collections.abc import Callable, Iterator

import numpy as np
import torch

ALIGN = 4096
ERROR_CHARS = 8192
TIMELINE = ("pid", "claimed", "slot", "filled", "taken", "fill_cpu")
FORKING = threading.Lock()


class BatchRing:
    def __init__(self, sizes: np.ndarray, fill: Callable[[int, np.ndarray], None], workers: int,
                 device: torch.device, slots: int | None = None, ahead: Callable[[int], None] | None = None):
        if workers < 1:
            raise ValueError(f"a batch ring needs at least one worker, not {workers}")
        self.sizes = np.asarray(sizes, np.int64)
        self.fill, self.ahead, self.workers, self.device = fill, ahead, workers, device
        self.slots = 2 * workers if slots is None else slots
        if self.slots < 2:
            raise ValueError(f"a batch ring needs at least two slots (the one held and the next), not {self.slots}")
        self.stride = -(-int(self.sizes.max(initial=1)) // ALIGN) * ALIGN
        self.waited = 0.0
        self._timeline = np.zeros((0, len(TIMELINE)))

    def timeline(self) -> dict[str, np.ndarray]:
        return {k: self._timeline[:, i].copy() for i, k in enumerate(TIMELINE)}

    def _claims(self, w: int, counter) -> Iterator[int]:
        n = len(self.sizes)
        while True:
            with counter.get_lock():
                j = counter.value
                counter.value = j + 1
                if j < n:
                    self._ahead(j)
            if j >= n:
                return
            yield j

    def _ahead(self, j: int) -> None:
        if self.ahead is not None:
            if j < self.workers:
                self.ahead(j)
            if j + self.workers < len(self.sizes):
                self.ahead(j + self.workers)

    def _work(self, w: int, pool: np.ndarray, turn, cond, ready, counter, times: np.ndarray, errors) -> None:
        try:
            for j in self._claims(w, counter):
                times[j, 0], times[j, 1] = os.getpid(), time.perf_counter()
                s, k = j % self.slots, j // self.slots
                with cond:
                    cond.wait_for(lambda s=s, k=k: turn[s] == k)
                times[j, 2], cpu = time.perf_counter(), time.process_time()
                buf = pool[s, : self.sizes[j]]
                buf.fill(0)
                self.fill(j, buf)
                times[j, 3], times[j, 5] = time.perf_counter(), time.process_time() - cpu
                ready[s].release()
        except BaseException:
            errors.put(f"worker {w}: {traceback.format_exc()[-ERROR_CHARS:]}")
            raise SystemExit(1) from None

    def __iter__(self) -> Iterator[tuple[int, torch.Tensor]]:
        return primed(self._run())

    def uploads(self) -> Iterator[tuple[int, torch.Tensor, torch.Tensor]]:
        return primed(self._uploads())

    def _uploads(self):
        if self.device.type != "cuda":
            items = iter(self)
            try:
                yield None
                for j, buf in items:
                    yield j, buf, buf
            finally:
                items.close()
            return
        copy = torch.cuda.Stream(self.device)
        items = primed(self._run(copy))
        try:
            dev = [torch.empty(self.stride, dtype=torch.uint8, device=self.device) for _ in range(2)]
            copy.wait_stream(torch.cuda.current_stream(self.device))
            freed: list[torch.cuda.Event | None] = [None, None]
            yield None
            last = None
            for j, buf in items:
                if last is not None:
                    freed[last % 2] = record(self.device)
                k = j % 2
                if freed[k] is not None:
                    copy.wait_event(freed[k])
                with torch.cuda.stream(copy):
                    out = dev[k][: len(buf)]
                    out.copy_(buf, non_blocking=True)
                torch.cuda.current_stream(self.device).wait_stream(copy)
                yield j, buf, out
                last = j
        finally:
            items.close()

    def _run(self, stream: torch.cuda.Stream | None = None):
        n = len(self.sizes)
        if not n:
            yield None
            return
        ctx = mp.get_context("fork")
        region = mmap.mmap(-1, self.slots * self.stride)
        pool = np.frombuffer(region, np.uint8).reshape(self.slots, self.stride)
        turn = ctx.RawArray("q", self.slots)
        cond = ctx.Condition()
        ready = [ctx.Semaphore(0) for _ in range(self.slots)]
        counter = ctx.Value("q", 0)
        stamps = mmap.mmap(-1, max(n * len(TIMELINE) * 8, 1))
        times = self._timeline = np.frombuffer(stamps, np.float64, n * len(TIMELINE)).reshape(n, len(TIMELINE))
        errors = ctx.SimpleQueue()
        procs = [ctx.Process(target=self._work, args=(w, pool, turn, cond, ready, counter, times, errors),
                             daemon=True) for w in range(min(self.workers, n))]

        def failed() -> None:
            if not errors.empty():
                raise RuntimeError(f"a batch ring worker failed: {errors.get()}")
            if dead := [p for p in procs if p.exitcode not in (None, 0)]:
                raise RuntimeError(f"a batch ring worker failed: exit code {dead[0].exitcode}")

        def release(j: int, event: torch.cuda.Event | None) -> None:
            if event is not None:
                event.synchronize()
            while not cond.acquire(timeout=1.0):
                failed()
            try:
                turn[j % self.slots] = j // self.slots + 1
                cond.notify_all()
            finally:
                cond.release()

        cuda, pinned = self.device.type == "cuda", False
        tensor = torch.from_numpy(pool)
        pending: list[tuple[int, torch.cuda.Event | None]] = []
        try:
            with FORKING:
                gc.freeze()
                try:
                    for p in procs:
                        p.start()
                finally:
                    gc.unfreeze()
            if cuda:
                with torch.cuda.device(self.device):
                    check(torch.cuda.cudart().cudaHostRegister(pool.ctypes.data, pool.nbytes, 0), "cudaHostRegister")
                pinned = True
            yield None
            for j in range(n):
                if pending:
                    pending[-1] = (pending[-1][0], record(self.device, stream) if cuda else None)
                while len(pending) > 1:
                    release(*pending.pop(0))
                s = j % self.slots
                t = time.perf_counter()
                while not ready[s].acquire(timeout=1.0):
                    failed()
                times[j, 4] = time.perf_counter()
                self.waited += times[j, 4] - t
                yield j, tensor[s, : self.sizes[j]]
                pending.append((j, None))
            if pending:
                pending[-1] = (pending[-1][0], record(self.device, stream) if cuda else None)
            for item in pending:
                release(*item)
            for p in procs:
                p.join()
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                if p.pid is not None:
                    p.join()
            if pinned:
                try:
                    torch.cuda.synchronize(self.device)
                finally:
                    with torch.cuda.device(self.device):
                        torch.cuda.cudart().cudaHostUnregister(pool.ctypes.data)


def primed(gen):
    if next(gen) is not None:
        raise RuntimeError("a primed generator yields None first")
    return gen


def record(device: torch.device, stream: torch.cuda.Stream | None = None) -> torch.cuda.Event:
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device) if stream is None else stream)
    return event

def check(status, call: str) -> None:
    if int(status) != 0:
        raise RuntimeError(f"{call} failed with CUDA error {int(status)}")
