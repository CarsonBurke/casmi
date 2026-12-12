"""Sparse, globally ordered gathers of K2 coordinates from MolStore."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from casmi.molstore import mol_cache
from scripts.discovery import ion_bridge_graph as graphs
from scripts.discovery import ion_bridge_source as source
from scripts.discovery.refit_model_data import require


@dataclass(frozen=True, slots=True, eq=False)
class Prefix:
    row: np.ndarray
    prefix: np.ndarray
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def empty(cls, n):
        return cls(
            np.full(n, -1, np.int32), np.zeros(1, np.int64), np.empty(0, np.uint64), np.empty(0, np.uint64)
        )


def layout(single, rows, frag):
    """Bound the K2 suffix without reading any out-of-window masks.

    Each bridge pair contributes one fragment. Each unordered ring pair
    contributes at most two. Skip all trees and disconnected mixtures.
    """
    all_bridges = np.diff(single.cut_off)[1:].astype(np.int64)
    n = single.whole[1:, 5]
    require(len(rows) == len(n), "missing source address")
    keep = np.flatnonzero((rows >= 0) & (single.whole[1:, 0] == 0))
    keep = keep[rows[keep].argsort(kind="stable")]
    m = rows[keep]
    ring = frag["bond_off"][m + 1] - frag["bond_off"][m] - all_bridges[keep]
    require(
        (ring >= 0).all() and np.array_equal(frag["atom_off"][m + 1] - frag["atom_off"][m], n[keep]),
        "incompatible graph geometry",
    )
    use = ring >= 2
    ids = keep[use]
    ring = ring[use]
    m = rows[ids]
    bridges = all_bridges[ids]
    start = frag["frag_off"][m] + 1 + 2 * bridges
    available = frag["frag_off"][m + 1] - start
    length = np.minimum(available, bridges * (bridges - 1) // 2 + ring * (ring - 1))
    require((length >= 0).all(), "incomplete K1 prefix")
    local = np.full(len(single.whole), -1, np.int32)
    local[ids + 1] = np.arange(len(ids), dtype=np.int32)
    return local, start, np.r_[0, np.cumsum(length)], n[ids] > 64


def stage(root, single, stats, *, names=None):
    """Temporarily map sorted lower words and sparse high words."""
    store = mol_cache()
    frag = store.columns()
    begin = perf_counter()
    if names is None:
        rows = source._locations(single.sid[1:], store, frag)
    else:
        rows = graphs.addresses(store, names)
        require(rows.max() < len(frag["status"]), "changed MolStore")
        rows[frag["status"][rows] >= 2] = -1
    local, first, off, wide = layout(single, rows, frag)
    found = perf_counter()
    stats.update(
        cached=int((rows >= 0).sum()),
        rings=len(first),
        wide=int(wide.sum()),
        words=int(off[-1]),
        locate_s=found - begin,
    )
    if not off[-1]:
        return Prefix.empty(len(local))
    issued = source._staged(root, first, off, wide, frag)
    stats.update(issued=issued, fetch_s=perf_counter() - found)
    return Prefix(local, off, *(np.memmap(root / c, np.uint64, "r") for c in ("frag_lo", "frag_hi")))
