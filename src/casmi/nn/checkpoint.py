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
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        out = copy.copy(obj)
        for k, v in obj.items():
            out[k] = to_cpu(v)
        return out
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(to_cpu(v) for v in obj))
    if isinstance(obj, list | tuple):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


class Checkpointer:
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
