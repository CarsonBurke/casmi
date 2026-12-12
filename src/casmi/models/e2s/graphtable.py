from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi.core.cache import random_access, read_ahead
from casmi.models.e2s.kpack import _copy_rows
from casmi.core.molstore import MolStore

WINDOW = 262_144
PIECE_BYTES = 32 << 20
THREADS = 4


def pieces(nbytes: np.ndarray, piece: int = PIECE_BYTES) -> list[tuple[int, int]]:
    n = len(nbytes)
    if not n:
        return []
    edge = np.cumsum(nbytes, dtype=np.int64)
    cuts = np.searchsorted(edge, np.arange(piece, int(edge[-1]), piece, dtype=np.int64), side="left") + 1
    heavy = np.flatnonzero(np.asarray(nbytes) >= piece)
    bounds = np.unique(np.r_[0, np.minimum(cuts, n), heavy, heavy + 1, n])
    return list(zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True))


def csr_window(columns: dict[str, tuple[np.ndarray, np.ndarray]], rows: np.ndarray, *, threads: int = THREADS,
               piece: int = PIECE_BYTES,
               allocate: Callable[[str, tuple[int, ...], np.dtype], np.ndarray] | None = None,
               ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rows = np.asarray(rows, np.int64)
    if len(rows) and (rows.min() < 0 or any(rows.max() >= len(off) - 1 for _, off in columns.values())):
        raise IndexError("a window's rows are beyond its columns' offsets")
    offs, out, width, flat = {}, {}, {}, {}
    nbytes = np.zeros(len(rows), np.int64)
    for name, (x, off) in columns.items():
        n = np.asarray(off[rows + 1] - off[rows], np.int64)
        offs[name] = np.r_[0, np.cumsum(n)].astype(np.int64)
        shape = (int(offs[name][-1]), *x.shape[1:])
        out[name] = np.empty(shape, x.dtype) if allocate is None else allocate(name, shape, x.dtype)
        width[name] = int(np.prod(x.shape[1:], dtype=np.int64))
        flat[name] = np.asarray(x).reshape(-1)
        nbytes += n * width[name] * x.dtype.itemsize
    work = pieces(nbytes, piece)
    for x, _ in columns.values():
        random_access(x)
    lead = max(threads, 1)

    def ask(k: int) -> None:
        if k < len(work):
            a, b = work[k]
            for x, off in columns.values():
                read_ahead(x, off[rows[a:b]], off[rows[a:b] + 1])

    def copy(k: int) -> None:
        ask(k + lead)
        a, b = work[k]
        for name, (_, off) in columns.items():
            dst = out[name].reshape(-1)[offs[name][a] * width[name] : offs[name][b] * width[name]]
            _copy_rows(dst, flat[name], np.asarray(off, np.int64), rows[a:b], width[name])

    for k in range(lead):
        ask(k)
    if threads <= 1 or len(work) <= 1:
        for k in range(len(work)):
            copy(k)
    else:
        with ThreadPoolExecutor(min(threads, len(work))) as pool:
            for _ in pool.map(copy, range(len(work))):
                pass
    return out, offs


def csr_bytes(columns: dict[str, tuple[np.ndarray, np.ndarray]], rows: np.ndarray) -> int:
    rows = np.asarray(rows, np.int64)
    total = 0
    for x, off in columns.values():
        entries = int((np.asarray(off[rows + 1], np.int64) - np.asarray(off[rows], np.int64)).sum())
        total += entries * int(np.prod(x.shape[1:], dtype=np.int64)) * x.dtype.itemsize + 8 * (len(rows) + 1)
    return total


def _stored(store: MolStore) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {name: (store._mapped[name], np.asarray(getattr(store, group), np.int64))
            for group, cols in store._groups.items() if group is not None for name in cols}


def window_bytes(store: MolStore, rows: np.ndarray) -> int:
    rows = np.asarray(rows, np.int64)
    total = 8 * (len(rows) + 1) * sum(1 for g in store._groups if g is not None)
    total += sum(np.dtype(t).itemsize * len(rows) for g, cols in store._groups.items() if g is None
                 for t, _ in cols.values())
    for x, off in _stored(store).values():
        total += int((off[rows + 1] - off[rows]).sum()) * x.strides[0]
    return total


def molstore_window(store: MolStore, rows: np.ndarray, *, threads: int = THREADS,
                    piece: int = PIECE_BYTES) -> MolStore:
    rows = np.asarray(rows, np.int64)
    store.check_canary()
    values, offs = csr_window(_stored(store), rows, threads=threads, piece=piece)
    arrays = dict(values)
    for group, cols in store._groups.items():
        if group is None:
            arrays |= {name: np.asarray(getattr(store, name)[rows]) for name in cols}
        elif cols:
            arrays[group] = offs[next(iter(cols))]
        else:
            off = getattr(store, group)
            arrays[group] = np.r_[0, np.cumsum(off[rows + 1] - off[rows])].astype(np.int64)
    window = MolStore.__new__(MolStore)
    window.root = None
    window.computed = store.computed
    window._groups = store._groups
    for array in arrays.values():
        array.setflags(write=False)
    window._mapped = arrays
    for name, array in arrays.items():
        setattr(window, name, array)
    window._random = True
    window._checked = True
    window._canary_error = None
    window._process_state()
    return window


def pinned_bytes(store: MolStore) -> int:
    return sum(int(x.nbytes) for x in store._mapped.values())
