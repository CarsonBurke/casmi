"""Evaluation batches collated once per run and replayed from disk.

An evaluation's batches are a fixed function of the data (its plans and collates draw nothing random),
yet each evaluation collated them again in a fresh pool of loader workers: seconds of host work per
evaluation that the GPU waited on, workers forked from a large training process, and the training
loader torn down every period so the two pools never coexisted. `Replay` runs the loader once, writing
each item's large tensors to a scratch file as they pass, and afterwards reads them back in order from
one thread into a few reused buffers: the same bytes, no workers."""

from __future__ import annotations

import atexit
import itertools
import os
import queue
import shutil
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "data/tmp/evalcache"
LARGE = 1 << 16  # tensors of at least this many bytes go to the file; smaller ones stay in memory
_IDS = itertools.count()
RING = 3  # read buffers per record slot: one in use, one queued, one being read into


class _Record:
    """Where a large tensor sits in the file: slot `slot` of its item, `nbytes` at `offset`."""

    __slots__ = ("dtype", "nbytes", "offset", "shape", "slot")

    def __init__(self, t: torch.Tensor, offset: int, slot: int):
        self.dtype, self.shape, self.nbytes, self.offset, self.slot = t.dtype, t.shape, t.nbytes, offset, slot


def _split(obj, write: Callable[[torch.Tensor], _Record]):
    """`obj` with each large tensor replaced by its written record."""
    if isinstance(obj, torch.Tensor) and obj.nbytes >= LARGE:
        return write(obj)
    if isinstance(obj, dict):
        return {k: _split(v, write) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(_split(v, write) for v in obj)
    return obj


def _join(obj, tensors: dict[int, torch.Tensor]):
    if isinstance(obj, _Record):
        return tensors[obj.slot]
    if isinstance(obj, dict):
        return {k: _join(v, tensors) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(_join(v, tensors) for v in obj)
    return obj


def _records(obj) -> Iterator[_Record]:
    if isinstance(obj, _Record):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _records(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from _records(v)


class Replay:
    """Iterates `items()` (a fresh, deterministic iterable of item dicts, e.g. a DataLoader) the first
    time, recording it, then replays the recording. A replayed item's large tensors are reused buffers,
    refilled after the next item is taken: use each item before taking the next (as a forward that
    copies its batch to the GPU does; a copy from pageable memory has read it when the call returns).
    Without `record`, every iteration is a fresh `items()` (for one-pass use)."""

    def __init__(self, items: Callable[[], Iterable], name: str, record: bool = True):
        self.items, self.name, self.record = items, f"{name}-{next(_IDS)}", record
        self.path: Path | None = None
        self.items_meta: list | None = None

    def __iter__(self) -> Iterator:
        if not self.record:
            return iter(self.items())
        return self._record() if self.items_meta is None else self._replay()

    def prepare(self) -> None:
        """Records the items now (if recording and not yet recorded)."""
        if self.record and self.items_meta is None:
            for _ in self:
                pass

    @property
    def nbytes(self) -> int:
        return self.path.stat().st_size if self.path is not None else 0

    def _record(self) -> Iterator:
        directory = _scratch()
        path = directory / f"{self.name}.bin"
        meta, offset = [], 0
        with open(path, "wb") as f:
            for item in self.items():
                slot = 0

                def write(t: torch.Tensor) -> _Record:
                    nonlocal offset, slot
                    rec = _Record(t, offset, slot)
                    f.write(memoryview(t.contiguous().reshape(-1).view(torch.uint8).numpy()))
                    offset, slot = offset + t.nbytes, slot + 1
                    return rec

                meta.append(_split(item, write))
                yield item
        self.path, self.items_meta = path, meta

    def _replay(self) -> Iterator:
        out: queue.Queue = queue.Queue(maxsize=1)
        stop = threading.Event()
        rings: dict[int, list[np.ndarray]] = {}  # slot -> RING buffers, grown only when reused

        def put(item, error=None) -> bool:
            while not stop.is_set():
                try:
                    out.put((item, error), timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def read() -> None:
            try:
                with open(self.path, "rb", buffering=0) as f:
                    for n, item in enumerate(self.items_meta):
                        tensors = {}
                        for rec in _records(item):
                            if rec.slot not in rings:
                                rings[rec.slot] = [np.empty(0, np.uint8) for _ in range(RING)]
                            ring = rings[rec.slot]
                            index = n % RING
                            if ring[index].size < rec.nbytes:
                                ring[index] = np.empty(rec.nbytes, np.uint8)
                            buf = ring[index][:rec.nbytes]
                            f.seek(rec.offset)
                            assert f.readinto(memoryview(buf)) == rec.nbytes, f"{self.path} is truncated"
                            tensors[rec.slot] = torch.from_numpy(buf).view(rec.dtype).view(rec.shape)
                        if not put(_join(item, tensors)):
                            return
            except BaseException as e:  # noqa: BLE001 - re-raised in the consumer
                put(None, e)
                return
            put(None)

        reader = threading.Thread(target=read, name=f"replay-{self.name}", daemon=True)
        reader.start()
        try:
            while True:
                item, err = out.get()
                if err is not None:
                    raise err
                if item is None:
                    return
                yield item
        finally:
            stop.set()
            reader.join()


_DIR: Path | None = None


def _scratch() -> Path:
    """This process's scratch directory (removed at exit; those of dead processes on first use)."""
    global _DIR
    if _DIR is None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        for d in SCRATCH.iterdir():
            if d.name.isdigit() and not _alive(int(d.name)):
                shutil.rmtree(d, ignore_errors=True)
        _DIR = SCRATCH / str(os.getpid())
        _DIR.mkdir(exist_ok=True)
        atexit.register(shutil.rmtree, _DIR, True)
    return _DIR


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
