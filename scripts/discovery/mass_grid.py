"""Replace the fine fragment channel using a FIT-only, ordered ion vocabulary."""

from heapq import heappush, heapreplace

import numpy as np
from numba import njit

from casmi.eval.transfer import checked
from scripts.discovery import fit_projection
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import mass_grid_issue as issue
from scripts.discovery import refit_spectra_features as original
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "4d0eaf8c51897288a162e678834678558c176ad54c1c44f4cc859d61d8cd536b"
WIDTH = original.WIDTH
MAX_TOKENS = original.MAX_TOKENS
SIZE = issue.WIDTH
CAP = int(original.BUDGET[0])


def load():
    doc = read_receipt(issue.ROOT / "receipt.json", PIN)
    require(
        doc["binding"] == issue.binding() and doc["pairs"] == grammar.sha(fit_projection.fit_rows()),
        "untrusted measurement source",
    )
    edges = np.fromfile(checked(issue.ROOT / "edges.f64", doc["edges"]), dtype="<f8")
    require(
        len(edges) + 1 == SIZE and np.isfinite(edges).all() and edges[0] > 0 and (np.diff(edges) > 0).all(),
        "wrong m/z vocabulary",
    )
    edges.setflags(write=False)
    return edges


@njit(cache=True)
def _replace(scans, off, mz, power, precursor, charge, old_ptr, old_idx, old_val, edges):
    n = len(scans) - 1
    p = np.zeros(n + 1, np.int64)
    idx = np.empty(n * MAX_TOKENS, np.int32)
    val = np.empty(len(idx), np.float32)
    ids = np.empty(SIZE, np.int32)
    acc = np.zeros(SIZE, np.float64)
    size = 0
    for i in range(n):
        count = 0
        for s in range(scans[i], scans[i + 1]):
            a, b = off[s], off[s + 1]
            total = 0.0
            for j in range(a, b):
                total += power[j]
            scale = 1.0 / np.sqrt(total)
            for j in range(a, b):
                x = mz[j]
                w = np.sqrt(float(power[j])) * scale
                if abs(charge[s]) == 1 and x > precursor[s] - 0.55:
                    w *= 0.2
                if w > 0:
                    k = np.searchsorted(edges, x, side="right")
                    if acc[k] == 0:
                        ids[count] = k
                        count += 1
                    acc[k] += w
        old = old_ptr[i]
        target = 0.0
        while old < old_ptr[i + 1] and old_idx[old] < SIZE:
            w = np.float64(old_val[old])
            target += w * w
            old += 1
        if not count or not target > 0:
            raise ValueError("missing m/z observations")
        keep = [(0.0, np.int64(-1)) for _ in range(0)]
        for j in range(count):
            k = ids[j]
            item = (acc[k], -np.int64(k))
            acc[k] = 0.0
            if len(keep) < CAP:
                heappush(keep, item)
            elif item > keep[0]:
                heapreplace(keep, item)
        order = [(-neg, w) for w, neg in keep]
        order.sort()
        norm = 0.0
        for _, w in order:
            norm += w * w
        scale = np.sqrt(target / norm)
        end = size + len(order) + old_ptr[i + 1] - old
        if end - size > MAX_TOKENS:
            raise ValueError("changed non-mass budget")
        for k, w in order:
            idx[size] = k
            val[size] = w * scale
            size += 1
        idx[size:end] = old_idx[old : old_ptr[i + 1]]
        val[size:end] = old_val[old : old_ptr[i + 1]]
        p[i + 1] = end
        size = end
    return p, idx[:size], val[:size]


def replace(batch, grid, ptr, idx, val):
    """Use the original per-owner channel power and preserve the entire suffix."""
    require(
        len(grid) + 1 == SIZE
        and len(ptr) == len(batch.owner_offsets)
        and ptr[0] == 0
        and ptr[-1] == len(idx) == len(val)
        and (np.diff(ptr) > 0).all(),
        "mismatched spectral axes",
    )
    charge = original._adducts(batch._vocab)[batch.adduct_id, 0]
    return _replace(
        batch.owner_offsets,
        batch.peak_off,
        batch.mz,
        batch.intensity,
        batch.precursor_mz,
        charge,
        ptr,
        idx,
        val,
        grid,
    )


def encode(batch, grid):
    return replace(batch, grid, *original.encode(batch))
