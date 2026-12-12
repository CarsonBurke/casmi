"""Bounded physical stream, shared between both disjoint Structure replicas."""

from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from scripts.discovery import fit_routes_codes as graph
from scripts.discovery import fit_routes_tiles as layout
from scripts.discovery import observed_bank, observed_bank_release, observed_early
from scripts.discovery.refit_model_data import require

LAYOUT = "f3fd0097e0fcea308fd86d507f38124144c9897e7bb1889db2d2d7b024c82dcf"
CODES = "b18fbca9e73e6d0572929b8e3d0e208eaa8cd161e041e6f38afce4f68829e04a"
PRESENCE = observed_bank_release.SHA
TILE = layout.TILE
CHUNK = 16


@njit(cache=True, nogil=True)
def segments(span, perm, n):
    """Each program consumes up to CHUNK drawings with one route, owner and formula."""
    out = np.empty((n, 4), np.int32)
    q = -1
    k = -1
    p = 0
    for i in range(len(span)):
        if span[i, 0] != q:
            q = span[i, 0]
            k += 1
        for pos in range(span[i, 2], span[i, 3], CHUNK):
            out[p, 0] = perm[k]
            out[p, 1] = span[i, 1]
            out[p, 2] = pos
            out[p, 3] = min(span[i, 3], pos + CHUNK)
            p += 1
    if p != n or k + 1 != len(perm):
        raise ValueError("inconsistent tiled projection")
    return out


@njit(cache=True, nogil=True)
def restore(begin, ids, ptr, src, public, off, codes, prices):
    p = off[begin]
    for j, i in enumerate(ids):
        for k in range(ptr[i], ptr[i + 1]):
            codes[p] = src[k]
            p += 1
        off[begin + j + 1] = p
        for k in range(len(public)):
            prices[k, begin + j] = public[k, i]


class Catalogue:
    def __init__(self, grid, offsets, terms):
        self.grid = grid
        self.offsets = offsets
        self.tables = terms
        self.files = graph.load(CODES)
        require(len(self.files) == graph.ALL and terms.shape == (4, 7, 256), "missing compact inputs")
        self.cache = lru_cache(maxsize=2)(self._load)

    def _load(self, i):
        n = min(graph.stream.TILE, graph.stream.N - i * graph.stream.TILE)
        offsets, codes, public = graph.read(self.files[i], n)
        # A fifth read-only column carries the six public membership bits.
        prices = np.stack([*[observed_early.public_prices(public, x) for x in self.tables], public[:, 6]])
        return offsets, codes, prices

    def gather(self, physical):
        n = len(physical)
        out = np.empty(n + 1, np.int32)
        out[0] = 0
        codes = np.empty(n * 192, np.int16)
        prices = np.empty((5, n), np.float32)
        tile = graph.stream.TILE
        at = 0
        while at < n:
            i = int(physical[at]) // tile
            end = np.searchsorted(physical, (i + 1) * tile)
            restore(at, physical[at:end] - i * tile, *self.cache(i), out, codes, prices)
            at = end
        return out, codes[: out[-1]], prices

    def read(self, lo, hi):
        return self.gather(graph.physical(self.grid, self.offsets, lo, hi))


@dataclass(slots=True)
class Frame:
    block: int
    split: int
    owners: np.ndarray
    jobs: np.ndarray
    ptr: np.ndarray
    codes: np.ndarray
    public: np.ndarray
    packed: np.ndarray
    banned: np.ndarray


def plan(tiles, block, subset, routes):
    a, b = tiles["ptr"][block : block + 2]
    span = tiles["span"][a:b]
    q = span[np.r_[True, span[1:, 0] != span[:-1, 0]], 0]
    active = routes[q]
    order = np.argsort(active, kind="stable")
    perm = np.empty(len(q), np.int32)
    perm[order] = np.arange(len(q))
    ids = subset[q[order]]
    require((ids >= 0).all() and len(q) == tiles["counts"][block, 0], "missing profile owner")
    return ids, int((active == 0).sum()), segments(span, perm, tiles["counts"][block, 2])


def feed(tiles, catalogue, subset, routes, windows, workers):
    """One compressed extent per selected physical block, ordered decode and source retirement."""
    bank = observed_bank.index(observed_bank.ROOT, PRESENCE)
    pending = deque()
    banned = tiles["banned"]

    def finish(task):
        i, meta, features, future = task
        exceptional = banned[(banned >= i * TILE) & (banned < (i + 1) * TILE)] - i * TILE
        return Frame(i, meta[1], meta[0], meta[2], *features, future.result(), exceptional)

    with bank.file.open("rb", buffering=4 << 20) as f, ThreadPoolExecutor(max_workers=workers) as pool:
        last = 0
        for start, stop in windows:
            require(last <= start < stop <= len(tiles["counts"]), "overlap or uncovered tile")
            f.seek(bank.off[start])
            retired = int(bank.off[start])
            for i in range(start, stop):
                lo, hi = map(int, bank.off[i : i + 2])
                if not tiles["counts"][i, 0]:
                    f.seek(hi)
                    continue
                future = pool.submit(bank.unpack, i, f.read(hi - lo))
                meta = plan(tiles, i, subset, routes)
                features = catalogue.read(i * TILE, min((i + 1) * TILE, bank.rows))
                pending.append((i, meta, features, future))
                if len(pending) >= 2 * workers + 1:
                    yield finish(pending.popleft())
                if hi - retired >= 64 << 20:
                    os.posix_fadvise(f.fileno(), retired, hi - retired, os.POSIX_FADV_DONTNEED)
                    retired = hi
            last = stop
        while pending:
            yield finish(pending.popleft())
