"""Training checkpoints: atomic writes, off the training thread, and a resumable `last.pt` at least every
few minutes."""

from __future__ import annotations

import copy
import os
import sys
import time
import traceback
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch


def save_atomic(obj: object, path: Path) -> None:
    """torch.save through a temporary file and a rename, both synced, so an interrupted write never leaves a
    truncated checkpoint behind and a finished one survives a crash."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    _fsync(tmp)
    os.replace(tmp, path)
    _fsync(path.parent)


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def to_cpu(obj: object) -> object:
    """`obj` with every tensor copied to the CPU (CPU tensors cloned): a snapshot that later in-place
    updates of the originals leave alone."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        out = copy.copy(obj)  # the mapping's own type and attributes (a state_dict's `_metadata`, a default factory)
        for k, v in obj.items():
            out[k] = to_cpu(v)
        return out
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(to_cpu(v) for v in obj))
    if isinstance(obj, list | tuple):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


class Checkpointer:
    """Writes `path` from `state()` when forced (evaluation boundaries) or when `minutes` have passed
    since the last write. Writes (these and `save`'s) snapshot their tensors to the CPU, then go to disk
    from a background thread, one at a time in order, so training goes on meanwhile (a joint `last.pt`
    is 650 MB). A new write first waits for the previous one, so at most one snapshot is held besides the
    live state. `close` waits for the last; a failed write raises at the next call, and is printed when it
    fails, so a run that dies of another error still reports it.

    A write's `then` runs on the writer thread once that write is durable: what announces a checkpoint
    (a run's state file) must never get ahead of it; it must not call back into the checkpointer, whose
    writer it occupies. Call `close` before the process ends."""

    def __init__(self, path: Path, state: Callable[[], dict], minutes: float):
        self.path = path
        self.state = state
        self.seconds = 60.0 * minutes
        self.last = time.monotonic()
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
        self._pending: list[Future] = []

    def save(self, obj: object, path: Path, then: Callable[[], None] | None = None) -> None:
        self._reap(block=True)
        self._pending.append(self._writer.submit(_write, to_cpu(obj), path, then))

    def maybe_save(self, force: bool = False, then: Callable[[], None] | None = None) -> bool:
        """Whether it wrote (`then` runs only if so)."""
        if not (force or time.monotonic() - self.last >= self.seconds):
            return False
        self.save(self.state(), self.path, then)
        self.last = time.monotonic()
        return True

    def close(self) -> None:
        self._reap(block=True)
        self._writer.shutdown()

    def _reap(self, block: bool) -> None:
        for f in [f for f in self._pending if block or f.done()]:
            f.result()
            self._pending.remove(f)


def _write(obj: object, path: Path, then: Callable[[], None] | None) -> None:
    try:
        save_atomic(obj, path)
        if then is not None:
            then()
    except BaseException:
        print(f"checkpoint write of {path}, or what follows it, failed:", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise
