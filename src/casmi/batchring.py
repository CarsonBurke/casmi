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

import gc
import mmap
import multiprocessing as mp
import threading
import time
import traceback
from collections.abc import Callable, Iterator

import numpy as np
import torch

ALIGN = 4096  # each slot starts on a page
ERROR_CHARS = 8192  # of a failed worker's traceback: well within a pipe's buffer
# Rings started on several threads at once (the kaggle overlay scores one pool part per GPU on a thread each) fork
# one at a time: filelock (>= 4) refuses an os.fork while another thread's fork is in progress, and gc.freeze and
# gc.unfreeze are process-wide, so one thread's unfreeze would let another's children copy the parent's pages.
FORKING = threading.Lock()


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
        """The items, the workers started (and the slots pinned) now, not at the first request: a ring made and
        iterated ahead of its use (a lookahead) collates meanwhile. Closing the iterator (or dropping it) stops them."""
        return primed(self._run())

    def uploads(self) -> Iterator[tuple[int, torch.Tensor, torch.Tensor]]:
        """(j, host buffer, device buffer) of every item, started now as `__iter__`. With a CUDA device, item j's
        bytes are copied on a copy stream into one of two device buffers of the slot stride, and the current stream
        waits for that copy only: the copy of item j + 1, issued when it is asked for (after the consumer queued
        item j's work), runs beside item j's kernels. Buffer j mod 2 takes item j + 2 once the work queued on the
        current stream by the time item j + 1 was asked for has run (a device-side wait), so all device work on
        item j must be queued (on the current stream) before item j + 1 is asked for. A host slot goes back once its
        copy has run, not the consumer's kernels: the host buffer is for the host to read, until the item after next
        is asked for. On the CPU the device buffer is the host buffer."""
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
        items = primed(self._run(copy))  # a slot is free once its copy has run
        try:
            dev = [torch.empty(self.stride, dtype=torch.uint8, device=self.device) for _ in range(2)]
            copy.wait_stream(torch.cuda.current_stream(self.device))  # the buffers' allocation
            freed: list[torch.cuda.Event | None] = [None, None]
            yield None
            last = None
            for j, buf in items:
                if last is not None:  # the consumer has queued item `last`'s work: its buffer is free after it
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
        """The items (`__iter__`); a slot goes back once the work queued on `stream` (default: the current stream)
        when the item after it was asked for has run."""
        n = len(self.sizes)
        if not n:
            yield None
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
            with FORKING:
                gc.freeze()  # the children's collector then never writes to (so copies) the parent's object pages
                try:
                    for p in procs:
                        p.start()
                finally:
                    gc.unfreeze()
            if cuda:  # after the fork: CUDA marks page-locked ranges not to be inherited by a child
                with torch.cuda.device(self.device):
                    check(torch.cuda.cudart().cudaHostRegister(pool.ctypes.data, pool.nbytes, 0), "cudaHostRegister")
                pinned = True
            yield None  # started
            for j in range(n):
                # Before waiting: the item before last goes back (its device work done), so while the consumer
                # waits it holds one slot, and two suffice for progress.
                if pending:  # the previous item's device work is queued by now
                    pending[-1] = (pending[-1][0], record(self.device, stream) if cuda else None)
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
                pending[-1] = (pending[-1][0], record(self.device, stream) if cuda else None)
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


def primed(gen):
    """A generator run to its first yield (its setup done), which it marks with None."""
    if next(gen) is not None:  # not an assert: under -O the generator would not start
        raise RuntimeError("a primed generator yields None first")
    return gen


def record(device: torch.device, stream: torch.cuda.Stream | None = None) -> torch.cuda.Event:
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device) if stream is None else stream)
    return event


def release(j: int, event: torch.cuda.Event | None, free: list, slots: int) -> None:
    if event is not None:
        event.synchronize()
    free[j % slots].release()


def check(status, call: str) -> None:
    if int(status) != 0:
        raise RuntimeError(f"{call} failed with CUDA error {int(status)}")
