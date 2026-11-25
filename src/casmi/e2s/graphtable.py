"""A scoring call's raw records read once, in row order, into memory: the table omni's count and read and inverse's
scoring adapter gather their batches from, in place of a memory-mapped store faulted in a page at a time per batch.

A call's candidates are distinct molecules (np500's bench calls: 203k rows, 203k distinct; inverse's 220k of 220k),
so a table saves no compute. What it removes is the wait. A batch's records are scattered over a store larger than
memory, and each page fault is a blocking read (inverse's tower fill: 80 s of wall against 31 s of CPU, mlq 23950).
Here the rows are sorted, so a window's reads are ascending runs. The kernel is asked for them in coalesced spans
(`casmi.cache.read_ahead`'s `page_spans`) a few pieces ahead of the copy, and they are copied on a few threads in
pieces of equal bytes: three of inverse's 14 blocks held 56 of its 80 s, so a split by count would leave one thread
with them.

`csr_window` is the format-free core. It takes columns of variable-length records (an entry array and its row
offsets) at `rows`, and returns them as contiguous arrays with offsets from 0. `molstore_window` is a `MolStore`
over such a window, in its source's layout. `kpack.GatheredStore`, the collators and `MolStore.fill` read it
unchanged, as rows 0..n-1, and read the source's records byte for byte. Its bytes are `pinned_bytes`: every record
column of a full store (np500's 200k-molecule calls: 2.6-9.2 GiB), the graph columns alone of a computed one, which
computes its fragments when read.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi.cache import random_access, read_ahead
from casmi.e2s.kpack import _copy_rows
from casmi.molstore import MolStore

WINDOW = 262_144  # rows a table holds at most: inverse's scoring plans in windows of this size
PIECE_BYTES = 32 << 20  # a thread's unit of copying: small enough that pieces balance, large enough to amortise
THREADS = 4  # the host rule's most for a pool without an explicit OK; reads in flight are pieces, not threads


def pieces(nbytes: np.ndarray, piece: int = PIECE_BYTES) -> list[tuple[int, int]]:
    """Consecutive row ranges [a, b) covering every row, each about `piece` bytes of `nbytes` (a row larger than
    `piece` is a range alone): a fill's work split by cost, not count."""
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
    """`rows`' records of `columns` (name: (entries, row offsets); entries memory-mapped or not; names may share one
    offsets array) as ({name: entries, contiguous in `rows`' order}, {name: offsets from 0}).

    `rows` may be in any order with repeats, but a window's reads are ascending runs only if `rows` is: the
    caller's sorted, distinct candidates. Pieces of about `piece` bytes over every column are copied on `threads`
    threads by the compiled copy (`kpack._copy_rows`: adjacent rows one run, the GIL released). The kernel is asked
    for each piece's pages `threads` pieces before its copy, so `threads` pieces of reads are in flight. Each map is
    advised random first (`random_access`): the spans asked for are the reads, and a fault's own read-ahead around
    them reads extents no row needs (np500's call 0, cold: 84 s without the advice, 18 s with it; a thread of its own
    asking 8 pieces ahead won nothing measurable, cpujobs 24093, 24118, 24122). `allocate` can supply a
    contiguous destination per column, e.g. an on-disk array for a separate read lease."""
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
        flat[name] = np.asarray(x).reshape(-1)  # a plain view of the map: what the compiled copy reads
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
            for _ in pool.map(copy, range(len(work))):  # disjoint destinations
                pass
    return out, offs


def csr_bytes(columns: dict[str, tuple[np.ndarray, np.ndarray]], rows: np.ndarray) -> int:
    """The bytes `csr_window(columns, rows)` returns (entries and each name's offsets), from the offsets alone: what
    a caller declares before filling one (`window_bytes` is a `MolStore`'s)."""
    rows = np.asarray(rows, np.int64)
    total = 0
    for x, off in columns.values():
        entries = int((np.asarray(off[rows + 1], np.int64) - np.asarray(off[rows], np.int64)).sum())
        total += entries * int(np.prod(x.shape[1:], dtype=np.int64)) * x.dtype.itemsize + 8 * (len(rows) + 1)
    return total


def _stored(store: MolStore) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """`store`'s variable-length stored columns as `csr_window` takes them: name: (its map, its group's offsets)."""
    return {name: (store._mapped[name], np.asarray(getattr(store, group), np.int64))
            for group, cols in store._groups.items() if group is not None for name in cols}


def window_bytes(store: MolStore, rows: np.ndarray) -> int:
    """The bytes `molstore_window(store, rows)` will hold (`pinned_bytes`), from the store's offsets alone: what a
    caller declares before filling one. np500's calls: 13.6 and 18.1 KB a molecule of the full store."""
    rows = np.asarray(rows, np.int64)
    total = 8 * (len(rows) + 1) * sum(1 for g in store._groups if g is not None)  # offsets
    total += sum(np.dtype(t).itemsize * len(rows) for g, cols in store._groups.items() if g is None
                 for t, _ in cols.values())  # status
    for x, off in _stored(store).values():
        total += int((off[rows + 1] - off[rows]).sum()) * x.strides[0]
    return total


def molstore_window(store: MolStore, rows: np.ndarray, *, threads: int = THREADS,
                    piece: int = PIECE_BYTES) -> MolStore:
    """A `MolStore` of `store`'s layout whose row i is `store`'s row `rows[i]`, its stored columns copied into memory
    once (`csr_window`), every group's offsets from 0: a full store's (`GROUPS`) every record column, a computed
    store's (`STORED_GROUPS`) its graph columns, from which the window computes `store`'s records byte for byte. A
    computed source's canary is checked here, once: the window has none of its own, and the verdict is the
    source's."""
    rows = np.asarray(rows, np.int64)
    store.check_canary()
    values, offs = csr_window(_stored(store), rows, threads=threads, piece=piece)
    arrays = dict(values)
    for group, cols in store._groups.items():
        if group is None:
            arrays |= {name: np.asarray(getattr(store, name)[rows]) for name in cols}
        elif cols:
            arrays[group] = offs[next(iter(cols))]
        else:  # a computed store's fragment and formula counts, rebased: the room its computed records fill
            off = getattr(store, group)
            arrays[group] = np.r_[0, np.cumsum(off[rows + 1] - off[rows])].astype(np.int64)
    window = MolStore.__new__(MolStore)
    window.root = None
    window.computed = store.computed
    window._groups = store._groups
    for array in arrays.values():  # shared with forked collators, and read-only as a map is
        array.setflags(write=False)
    window._mapped = arrays
    for name, array in arrays.items():
        setattr(window, name, array)
    window._random = True  # in memory: no advice to give
    window._checked = True  # the source's verdict, above
    window._canary_error = None
    window._process_state()
    return window


def pinned_bytes(store: MolStore) -> int:
    """The bytes a window (`molstore_window`) holds: its stored columns, status and offsets."""
    return sum(int(x.nbytes) for x in store._mapped.values())
