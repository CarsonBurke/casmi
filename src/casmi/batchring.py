"""Flat batch buffers (`casmi.batchbuf`) collated by worker processes into a fixed ring of shared host slots, pinned
when the batches go to a CUDA device.

A loader that hands each batch over in a fresh buffer pays for the buffer three times: the collating worker
faults in its pages (under a cgroup at its memory limit, each fault reclaims first), the worker moves it into
shared memory, and the main process copies it again into pinned memory for the transfer. For a large read batch
(tens of MB) that costs some 40 times the collation itself and keeps `workers * prefetch` batches resident twice.
Here every batch is written in place into one of `slots` buffers allocated once: no allocation, no copy, and a
host footprint of `slots * nbytes`, whatever the queue depth.

Batch j goes to slot j mod `slots`, written by worker j mod `workers`; with `slots` a multiple of `workers` each slot
has one writer, and its semaphores order that writer after the consumer has released the batch `slots` before (no
slot is ever claimed out of turn, so no worker can hold one another needs). The consumer releases batch j once the device work it queued on j has run, observed one batch
late (when it asks for j + 2), so the wait never drains the device queue.
"""

from __future__ import annotations

import mmap
import multiprocessing as mp
import time
import traceback
from collections.abc import Callable, Iterator

import numpy as np
import torch

ALIGN = 4096  # each slot starts on a page
ERROR_CHARS = 8192  # of a failed worker's traceback: well within a pipe's buffer


class BatchRing:
    """Items 0..n-1, item j `sizes[j]` bytes, each written by `fill(j, buf)` into a zeroed uint8 view `buf` of
    exactly that size, in a worker process; iterating yields (j, buf as a tensor) in order. The buffer is valid until
    the next item is asked for after this one's successor (one item of grace, for device work still queued on it).
    `ahead(j)`, if given, runs in item j's worker before item j - `workers` is filled (its previous item): start
    reading item j's inputs into the page cache. With `device` a CUDA device the slots are page-locked, so a
    `non_blocking` copy from a yielded buffer is a direct transfer, and a slot is reused only after the work queued
    on the current stream at the time of the next request has finished.

    `fill` and `ahead` reach the workers by fork: they may close over memory maps and large arrays, never over CUDA
    state."""

    def __init__(self, sizes: np.ndarray, fill: Callable[[int, np.ndarray], None], workers: int,
                 device: torch.device, slots: int | None = None, ahead: Callable[[int], None] | None = None):
        if workers < 1:
            raise ValueError(f"a batch ring needs at least one worker, not {workers}")
        self.sizes = np.asarray(sizes, np.int64)
        self.fill, self.ahead, self.workers, self.device = fill, ahead, workers, device
        self.slots = 2 * workers if slots is None else slots
        if self.slots < 2 or self.slots % workers:
            # A multiple: slot s then only ever holds worker s mod `workers`'s items, which it fills in order, so no
            # item takes a slot ahead of the one before it there.
            raise ValueError(f"a batch ring needs at least two slots (the one held and the next), a multiple of its "
                             f"{workers} workers: not {self.slots}")
        self.stride = -(-int(self.sizes.max(initial=1)) // ALIGN) * ALIGN
        self.waited = 0.0  # seconds the consumer has waited for items: the workers' shortfall

    def _work(self, w: int, pool: np.ndarray, free, ready, errors) -> None:
        try:
            n = len(self.sizes)
            if self.ahead is not None and w < n:
                self.ahead(w)
            for j in range(w, n, self.workers):
                if self.ahead is not None and j + self.workers < n:
                    self.ahead(j + self.workers)
                s = j % self.slots
                free[s].acquire()
                buf = pool[s, : self.sizes[j]]
                buf.fill(0)
                self.fill(j, buf)
                ready[s].release()
        except BaseException:
            # The tail of the traceback, so the message never outgrows the pipe the consumer drains it from.
            errors.put(f"worker {w}: {traceback.format_exc()[-ERROR_CHARS:]}")
            raise SystemExit(1) from None

    def __iter__(self) -> Iterator[tuple[int, torch.Tensor]]:
        n = len(self.sizes)
        if not n:
            return
        ctx = mp.get_context("fork")
        region = mmap.mmap(-1, self.slots * self.stride)  # anonymous and shared: the forked workers write into it
        pool = np.frombuffer(region, np.uint8).reshape(self.slots, self.stride)
        free = [ctx.Semaphore(1) for _ in range(self.slots)]
        ready = [ctx.Semaphore(0) for _ in range(self.slots)]
        errors = ctx.SimpleQueue()
        procs = [ctx.Process(target=self._work, args=(w, pool, free, ready, errors), daemon=True)
                 for w in range(min(self.workers, n))]
        cuda, pinned = self.device.type == "cuda", False
        tensor = torch.from_numpy(pool)
        pending: list[tuple[int, torch.cuda.Event | None]] = []  # yielded items not yet released, oldest first
        try:
            for p in procs:
                p.start()
            if cuda:  # after the fork: CUDA marks page-locked ranges not to be inherited by a child
                with torch.cuda.device(self.device):
                    check(torch.cuda.cudart().cudaHostRegister(pool.ctypes.data, pool.nbytes, 0), "cudaHostRegister")
                pinned = True
            for j in range(n):
                # Before waiting: the item before last goes back (its device work done), so while the consumer
                # waits it holds one slot, and two suffice for progress.
                if pending:  # the previous item's device work is queued by now
                    pending[-1] = (pending[-1][0], record(self.device) if cuda else None)
                while len(pending) > 1:
                    release(*pending.pop(0), free, self.slots)
                s = j % self.slots
                t = time.perf_counter()
                while not ready[s].acquire(timeout=1.0):
                    if not errors.empty():  # read while the worker may still be writing it
                        raise RuntimeError(f"a batch ring worker failed: {errors.get()}")
                    if dead := [p for p in procs if p.exitcode not in (None, 0)]:
                        raise RuntimeError(f"a batch ring worker failed: exit code {dead[0].exitcode}")
                self.waited += time.perf_counter() - t
                yield j, tensor[s, : self.sizes[j]]
                pending.append((j, None))
            if pending:
                pending[-1] = (pending[-1][0], record(self.device) if cuda else None)
            for item in pending:
                release(*item, free, self.slots)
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
                    torch.cuda.synchronize(self.device)  # no copy still reads a slot being unlocked
                finally:  # even past a sticky device error, which then propagates in place of nothing
                    with torch.cuda.device(self.device):
                        torch.cuda.cudart().cudaHostUnregister(pool.ctypes.data)
            # The map itself goes with its last view (a caller may still hold a yielded buffer).


def record(device: torch.device) -> torch.cuda.Event:
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return event


def release(j: int, event: torch.cuda.Event | None, free: list, slots: int) -> None:
    if event is not None:
        event.synchronize()
    free[j % slots].release()


def check(status, call: str) -> None:
    if int(status) != 0:
        raise RuntimeError(f"{call} failed with CUDA error {int(status)}")
