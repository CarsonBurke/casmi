"""Ordered, bounded block prefetch from a local or mounted physical catalogue."""

from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from scripts.discovery.observed_bank_codec import TILE, WIDTH, require


def _read(fd, index, block):
    a, b = index.off[block : block + 2]
    return index.unpack(block, os.pread(fd, b - a, a))


def _sequential(file, index, needed):
    """Single increasing read for a high-latency mount. Never random-read individual rows."""
    for i in needed:
        a, b = index.off[i : i + 2]
        gap = a - file.tell()
        if gap > 32 * 2**20:
            file.seek(a)
        elif gap:
            require(len(file.read(gap)) == gap, "truncated mounted projection")
        yield i, file.read(b - a)


def blocks(bits, lo, hi, *, workers):
    """Yield each intersected physical block once with its interval in the selected roster."""
    table = bits.index
    require(0 <= lo < hi <= len(bits) and workers >= 1, "invalid selected window")
    ordinal = bits.row[lo:hi]
    first, last = int(ordinal[0]) // TILE, int(ordinal[-1]) // TILE
    edges = np.arange(first, last + 2, dtype=np.int32) * TILE
    cuts = np.searchsorted(ordinal, edges) + lo
    needed = np.flatnonzero(np.diff(cuts)) + first
    pending = deque()
    with (
        table.file.open("rb", buffering=(16 * 2**20 if bits.sequential else 0)) as file,
        ThreadPoolExecutor(workers) as pool,
    ):
        require(os.fstat(file.fileno()).st_size == table.off[-1], "changed catalogue length")
        inputs = _sequential(file, table, needed) if bits.sequential else ((i, None) for i in needed)
        for i, payload in inputs:
            f = (
                pool.submit(_read, file.fileno(), table, i)
                if payload is None
                else pool.submit(table.unpack, i, payload)
            )
            pending.append((i, *cuts[i - first : i - first + 2], f))
            if len(pending) > 2 * workers:
                block, a, b, future = pending.popleft()
                yield block, a, b, future.result()
        while pending:
            block, a, b, future = pending.popleft()
            yield block, a, b, future.result()


def transfer(bits, window, dest, lo, hi):
    """Copy contiguous portions directly. Gather only across an actual hole."""
    block, a, b, x = window
    require(a <= lo < hi <= b and dest.shape == (hi - lo, WIDTH) and dest.dtype == np.uint8, "bad transfer")
    row = bits.row[lo:hi]
    start = int(row[0]) - block * TILE
    require(start >= 0 and int(row[-1]) - block * TILE < len(x), "invalid selected block address")
    if int(row[-1]) - int(row[0]) == len(row) - 1:
        np.copyto(dest, x[start : start + len(row)])
    else:
        # Construction guarantees strictly increasing row IDs and both ends
        # were checked above. This mode lets NumPy write straight to pinned
        # memory without buffering the gather for a deferred IndexError.
        np.take(x, row - block * TILE, axis=0, out=dest, mode="clip")


def read(bits, plan, buffers, *, workers):
    """Reconcile independently tiled selected rows and physical records."""
    require(len(plan) > 0, "empty range plan")
    expected = plan[0][0]
    current = None
    it = blocks(bits, expected, plan[-1][1], workers=workers)
    try:
        for j, (a, b, span) in enumerate(plan):
            require(expected == a and a < b and b - a <= TILE, "non-contiguous destination plan")
            start = perf_counter()
            dest = buffers(j, b - a)
            cursor = a
            while cursor < b:
                if current is None or cursor == current[2]:
                    current = next(it)
                stop = min(b, current[2])
                transfer(bits, current, dest[cursor - a : stop - a], cursor, stop)
                cursor = stop
            expected = b
            yield a, b, span, dest, perf_counter() - start
    finally:
        it.close()


class Stream:
    """Device adapter. Decode workers receive bytes and NumPy arrays only."""

    def __init__(self, bank, layout):
        import torch

        from casmi.compile_cache import grant

        self.bits = bank.bits
        self.layout = layout
        self.workers = max(1, grant() - 1)
        self.host = torch.empty((2, TILE, WIDTH), dtype=torch.uint8, pin_memory=True)
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.live = [False, False]
        self.read_seconds = 0.0

    def read(self, lo, hi):
        def dest(j, n):
            k = j % 2
            if self.live[k]:
                self.ready[k].synchronize()
            return self.host[k, :n].numpy()

        iterator = read(self.bits, self.layout.tiles(lo, hi), dest, workers=self.workers)
        for j, (a, b, span, _, elapsed) in enumerate(iterator):
            k = j % 2
            self.read_seconds += elapsed
            data = self.host[k, : b - a].to("cuda", non_blocking=True)
            self.ready[k].record()
            self.live[k] = True
            yield a, b, span, data
