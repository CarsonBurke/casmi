"""Flat batch buffers (`casmi.batchbuf`) collated by worker processes into a fixed ring of shared host slots, pinned
when the batches go to a CUDA device.

A loader that hands each batch over in a fresh buffer pays for the buffer three times: the collating worker
faults in its pages (under a cgroup at its memory limit, each fault reclaims first), the worker moves it into
shared memory, and the main process copies it again into pinned memory for the transfer. For a large read batch
(tens of MB) that costs some 40 times the collation itself and keeps `workers * prefetch` batches resident twice.
Here every batch is written in place into one of `slots` buffers allocated once: no allocation, no copy, and a
host footprint of `slots * nbytes`, whatever the queue depth.

Workers claim batches in order from a shared counter, whichever worker is free next, so one slow batch holds up one
worker, not every batch dealt to it. Batch j goes to slot j mod `slots` once its turn there comes: the consumer has
released batch j - `slots`. Claims are in order and a claimed batch waits for nothing but its own turn, so the
earliest batch not yet yielded is always being filled or about to be (no deadlock), and no two batches ever
share a slot at once. The consumer takes batches in order, so the output order (and the items) do not depend on
which worker filled what. The consumer releases batch j once the device work it queued on j has run, observed one
batch late (when it asks for j + 2), so the wait never drains the device queue.

Each run records a timeline per batch (`timeline`): who filled it, when it was claimed, got its slot, was filled
and was taken, and the fill's CPU seconds.
"""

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

ALIGN = 4096  # each slot starts on a page
ERROR_CHARS = 8192  # of a failed worker's traceback: well within a pipe's buffer
# A batch's timeline (`BatchRing.timeline`): the filling worker's pid; perf_counter seconds (one clock across the
# processes) at its claim, at its slot's turn, when filled and when the consumer had it; its fill's CPU seconds.
TIMELINE = ("pid", "claimed", "slot", "filled", "taken", "fill_cpu")
# Rings started on several threads at once (the kaggle overlay scores one pool part per GPU on a thread each) fork
# one at a time: filelock (>= 4) refuses an os.fork while another thread's fork is in progress, and gc.freeze and
# gc.unfreeze are process-wide, so one thread's unfreeze would let another's children copy the parent's pages.
FORKING = threading.Lock()


class BatchRing:
    """Items 0..n-1, item j `sizes[j]` bytes, each written by `fill(j, buf)` into a zeroed uint8 view `buf` of
    exactly that size, in a worker process; iterating yields (j, buf as a tensor) in order. The buffer is valid until
    the next item is asked for after this one's successor (one item of grace, for device work still queued on it).
    Workers take the next unclaimed item as they come free (`dynamic`); with `dynamic=False` worker w takes items
    w, w + workers, ... (the static deal, kept as the baseline the dynamic one is measured against). `ahead(j)`, if
    given, starts reading item j's inputs into the page cache (it must not block: it runs under the claim lock): it
    runs for item j + `workers` as item j is claimed (and for each of the first `workers` items as it is), so
    always before item j is claimed, and the read runs while about `workers` items before j are filled. With `device` a CUDA device the slots are page-locked, so a
    `non_blocking` copy from a yielded buffer is a direct transfer, and a slot is reused only after the work queued
    on the current stream at the time of the next request has finished.

    `fill` and `ahead` reach the workers by fork: they may close over memory maps and large arrays, never over CUDA
    state."""

    def __init__(self, sizes: np.ndarray, fill: Callable[[int, np.ndarray], None], workers: int,
                 device: torch.device, slots: int | None = None, ahead: Callable[[int], None] | None = None,
                 dynamic: bool = True):
        if workers < 1:
            raise ValueError(f"a batch ring needs at least one worker, not {workers}")
        self.sizes = np.asarray(sizes, np.int64)
        self.fill, self.ahead, self.workers, self.device, self.dynamic = fill, ahead, workers, device, dynamic
        self.slots = 2 * workers if slots is None else slots
        if self.slots < 2:
            raise ValueError(f"a batch ring needs at least two slots (the one held and the next), not {self.slots}")
        self.stride = -(-int(self.sizes.max(initial=1)) // ALIGN) * ALIGN
        self.waited = 0.0  # seconds the consumer has waited for items: the workers' shortfall
        self._timeline = np.zeros((0, len(TIMELINE)))

    def timeline(self) -> dict[str, np.ndarray]:
        """The last run's timeline (`TIMELINE`), one entry per item: zeros where an item was not reached."""
        return {k: self._timeline[:, i].copy() for i, k in enumerate(TIMELINE)}

    def _claims(self, w: int, counter) -> Iterator[int]:
        """Worker w's items, each claimed with its read-ahead started (`ahead`). A dynamic claim starts it under the
        claim's lock, so item j's read-ahead (started with item j - workers's claim) always precedes j's own claim."""
        n = len(self.sizes)
        if not self.dynamic:
            for j in range(w, n, self.workers):
                self._ahead(j)
                yield j
            return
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
        # Slot s's turn: the generation (j // slots) of the item that may fill it next, advanced by its release.
        turn = ctx.RawArray("q", self.slots)
        cond = ctx.Condition()
        ready = [ctx.Semaphore(0) for _ in range(self.slots)]
        counter = ctx.Value("q", 0)
        stamps = mmap.mmap(-1, max(n * len(TIMELINE) * 8, 1))  # shared, as the slots: the workers stamp their items
        times = self._timeline = np.frombuffer(stamps, np.float64, n * len(TIMELINE)).reshape(n, len(TIMELINE))
        errors = ctx.SimpleQueue()
        procs = [ctx.Process(target=self._work, args=(w, pool, turn, cond, ready, counter, times, errors),
                             daemon=True) for w in range(min(self.workers, n))]

        def failed() -> None:
            if not errors.empty():  # read while the worker may still be writing it
                raise RuntimeError(f"a batch ring worker failed: {errors.get()}")
            if dead := [p for p in procs if p.exitcode not in (None, 0)]:
                raise RuntimeError(f"a batch ring worker failed: exit code {dead[0].exitcode}")

        def release(j: int, event: torch.cuda.Event | None) -> None:
            """Item j's slot to the item `slots` after it, once `event` (the device work on it) has run. The turn's
            lock is waited for as items are: a worker killed while it held the lock (the OOM killer) fails the ring."""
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

def check(status, call: str) -> None:
    if int(status) != 0:
        raise RuntimeError(f"{call} failed with CUDA error {int(status)}")
