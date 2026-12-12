"""Transport exact physical slots to virtual carrier hypotheses on a new menu."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from numba import njit

from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery.refit_model_data import require


@njit(cache=True, nogil=True)
def _shared(index, old_index, old_slot, owner, same):
    """One owner and physical drawing, with unchanged carrier and isotope."""
    out = np.full(index.shape, -1, np.int32)
    size = 1
    while size < 2 * old_index.shape[1]:
        size *= 2
    key = np.empty(size, np.int32)
    pos = np.empty(size, np.int32)
    previous = -1
    for q, i in enumerate(owner):
        if not same[q]:
            continue
        if i != previous:
            key.fill(0)
            for j, s in enumerate(old_index[i]):
                if s == 0:
                    continue
                p = s & (size - 1)
                while key[p] and key[p] != s:
                    p = (p + 1) & (size - 1)
                key[p] = s
                pos[p] = i * old_index.shape[1] + j
            previous = i
        for j, s in enumerate(index[q]):
            prior = old_slot[s]
            if prior <= 0:
                continue
            p = prior & (size - 1)
            while key[p] and key[p] != prior:
                p = (p + 1) & (size - 1)
            if key[p]:
                out[q, j] = pos[p]
    return out


@njit(cache=True, nogil=True)
def _join(prior, old_off, old_hits, off, hits, labels):
    final = np.zeros(len(prior) + 1, np.int32)
    n = 0
    for i, r in enumerate(prior):
        if r >= 0:
            if off[i] != off[i + 1]:
                raise ValueError("duplicate projection")
            n += old_off[r + 1] - old_off[r]
        else:
            n += off[i + 1] - off[i]
        if n >= 2**31:
            raise ValueError("virtual assignment chunk overflow")
        final[i + 1] = n
    dest = np.empty((n, 8), np.uint8)
    counts = np.zeros(n, np.uint8)
    for i, r in enumerate(prior):
        out = final[i]
        if r >= 0:
            for j in range(old_off[r], old_off[r + 1]):
                for k in range(8):
                    dest[out, k] = old_hits[j, k]
                out += 1
        else:
            for j in range(off[i], off[i + 1]):
                for k in range(8):
                    dest[out, k] = hits[j, k]
                counts[out] = labels[j]
                out += 1
    return final, dest, counts


def _local(index, raw):
    """Restrict validation and repeated isotope passes to the working set."""
    valid = index > 0
    order = index[valid]
    dense = np.zeros_like(index)
    dense[valid] = np.arange(1, len(order) + 1, dtype=np.int32)
    whole = raw.whole[np.r_[np.int32(0), order]]
    first = raw.cut_off[order]
    length = raw.cut_off[order + 1] - first
    off = np.r_[np.zeros(2, np.int32), length.cumsum(dtype=np.int32)]
    take = np.repeat(first - off[1:-1], length) + np.arange(off[-1], dtype=np.int32)
    return dense, SimpleNamespace(whole=whole, cut_off=off, cuts=raw.cuts[take])


def assign(raw, old, old_slot, start, stop):
    """Keep physical addresses global. CSR offsets in the returned chunk are local."""
    part = slice(start, stop)
    physical = replace(raw, index=raw.index[part], values=raw.values[part])
    require(np.array_equal(physical.values, old.values[part]), "different source peaks")
    owner, position, index, values, profile, heavy, shift, element = channel._profile(physical)
    # All non-adduct fields are copied unchanged by _profile.
    same = (values[:, :, 6] == physical.values[owner, :, 6]).all(1) & ~heavy.any(1)
    prior = _shared(index, old.index[part], old_slot, owner, same)
    remaining = np.where(prior >= 0, 0, index)
    rows = np.flatnonzero(remaining.any(1))
    lengths = np.zeros_like(index)
    if len(rows):
        dense, small = _local(remaining[rows], raw)
        off, hits, isotope = channel._events(
            dense, values[rows], small, heavy[rows], shift[rows], element[rows]
        )
        lengths[rows] = np.diff(off).reshape(dense.shape)
    else:
        hits = np.empty((0, 8), np.uint8)
        isotope = np.empty(0, np.uint8)
    off = np.r_[np.int32(0), lengths.ravel().cumsum(dtype=np.int32)]
    prior[prior >= 0] += start * old.index.shape[1]
    hit_off, events, labels = _join(prior.ravel(), old.hit_off, old.hits, off, hits, isotope)
    require(not np.diff(hit_off)[index.ravel() == 0].any(), "event on absent structure")
    owner += start
    position[position >= 0] += start * raw.index.shape[1]
    return dict(
        owner=owner,
        position=position,
        index=index,
        values=values,
        channel=profile,
        heavy=heavy,
        isotope=labels,
        hit_off=hit_off,
        hits=events,
        reuse=prior,
    )
