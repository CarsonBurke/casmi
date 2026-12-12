"""Exact FIT K2 geometry merge and observation projection onto virtual carriers.

All addresses in source tables are immutable. Only the current block of
uncached drawings is gathered and sent through the production matcher.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from numba import njit

from scripts.discovery import fit_routes_bridge_match as first
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import observed_two_channel as second
from scripts.discovery.refit_model_data import require


@njit(cache=True, nogil=True)
def _same_drawings(rows, whole, cut_off, cuts, mask, original, off, edges, bits):
    """Two references to a drawing must name identical directed K1 boundaries."""
    for i, s in enumerate(rows):
        if s < 0:
            continue
        for k in range(24):
            if whole[i, k] != original[s, k]:
                return False
        if cut_off[i + 1] - cut_off[i] != off[s + 1] - off[s]:
            return False
        for j in range(cut_off[i], cut_off[i + 1]):
            pos = j + off[s] - cut_off[i]
            if mask[j, 0] != bits[pos, 0] or mask[j, 1] != bits[pos, 1]:
                return False
            for k in range(24):
                if cuts[j, k] != edges[pos, k]:
                    return False
    return True


def coordinates(virtual, prior, novel):
    """Signed addresses. Existing rows >=0, new rows in bitwise complement order."""
    old = prior.bridge
    sid = virtual.sid
    require(
        sid.ndim == 1
        and sid.dtype == old.sid.dtype == novel.sid.dtype == np.int32
        and sid[0] == old.sid[0] == -1
        and (sid[1:] > sid[:-1]).all()
        and len(novel.exposure) == len(novel.sid),
        "misaligned physical coordinates",
    )
    rows = np.searchsorted(old.sid, sid).clip(max=len(old.sid) - 1).astype(np.int32)
    novel_mask = old.sid[rows] != sid
    require(np.array_equal(novel.sid, sid[novel_mask]), "K2 novel drawing axis changed")
    rows[novel_mask] = ~np.arange(len(novel.sid), dtype=np.int32)
    require(
        _same_drawings(
            rows,
            virtual.whole,
            virtual.cut_off,
            virtual.cuts,
            virtual.mask,
            old.whole,
            old.cut_off,
            old.cuts,
            old.mask,
        ),
        "cached K1 coordinates changed",
    )
    return rows


@njit(cache=True, nogil=True)
def _merge(rows, k, a_off, a_ring, a_grp, a_exp, b_off, b_ring, b_grp, b_exp):
    """Stream the sorted cache join without allocating a per-edge address vector."""
    n = len(rows)
    off = np.zeros(n + 1, np.int32)
    exposure = np.empty((n, 2), np.int32)
    size = 0
    for i, s in enumerate(rows):
        j = s if s >= 0 else ~s
        src_off, exp = (a_off, a_exp) if s >= 0 else (b_off, b_exp)
        m = src_off[j + 1] - src_off[j]
        if not 0 <= m <= 256 or not 0 <= k[i] <= 127 or exp[j, 0] != k[i] * (k[i] - 1) // 2:
            raise ValueError("misaligned K1/K2 geometry")
        exposure[i, 0] = exp[j, 0]
        exposure[i, 1] = exp[j, 1]
        size += m
        if size >= 2**31:
            raise ValueError("K2 geometry chunk overflow")
        off[i + 1] = size
    ring = np.empty((size, 24), np.uint8)
    group = np.empty(size, np.uint8)
    for i, s in enumerate(rows):
        if s >= 0:
            start, src, labels = a_off[s], a_ring, a_grp
        else:
            start, src, labels = b_off[~s], b_ring, b_grp
        for t in range(off[i], off[i + 1]):
            p = start + t - off[i]
            for d in range(24):
                ring[t, d] = src[p, d]
            group[t] = labels[p]
    return off, ring, group, exposure


def merge(rows, k, old, novel):
    return k2.Inventory(
        *_merge(
            rows,
            k,
            old.ring_off,
            old.ring,
            old.group,
            old.exposure,
            novel.ring_off,
            novel.ring,
            novel.group,
            novel.exposure,
        )
    )


@njit(cache=True, nogil=True)
def _gather(slots, offsets, attrs, side):
    """Tiled CSR gather. Slot zero in the local graph is always padding."""
    out = np.zeros(len(slots) + 2, np.int32)
    n = 0
    for i, s in enumerate(slots):
        n += offsets[s + 1] - offsets[s]
        if n >= 2**31:
            raise ValueError("local K2 chunk overflow")
        out[i + 2] = n
    x = np.empty((n, 24), np.uint8)
    y = np.empty((n, side.shape[1]), side.dtype)
    for i, s in enumerate(slots):
        z = out[i + 1]
        for j in range(offsets[s], offsets[s + 1]):
            for d in range(24):
                x[z, d] = attrs[j, d]
            for d in range(side.shape[1]):
                y[z, d] = side[j, d]
            z += 1
    return out, x, y


def local(virtual, inventory, sel, missing):
    """Address only the novel measurements, keeping virtual row and slot order."""
    use = missing > 0
    slots = missing[use]
    keep = np.r_[np.int32(0), slots]
    compact = np.zeros_like(missing)
    compact[use] = np.arange(1, len(slots) + 1, dtype=np.int32)
    off, cuts, mask = _gather(slots, virtual.cut_off, virtual.cuts, virtual.mask)
    ring_off, ring, group = _gather(slots, inventory.ring_off, inventory.ring, inventory.group[:, None])
    v = SimpleNamespace(
        source=virtual.source,
        owner=virtual.owner[sel],
        channel=virtual.channel[sel],
        heavy=virtual.heavy[sel],
        values=virtual.values[sel],
        whole=virtual.whole[keep],
        cut_off=off,
        cuts=cuts,
        mask=mask,
        index=compact,
    )
    inv = k2.Inventory(ring_off, ring, group.ravel(), inventory.exposure[keep])
    return v, inv


def project(virtual, inventory, reused, prior, start, stop):
    """Rebuild exactly the ordinary virtual K2 records for this row window."""
    sel = slice(start, stop)
    source = virtual.index[sel]
    previous = reused[sel]
    old = prior.bridge
    keep = previous >= 0
    pos = previous[keep]
    active = np.flatnonzero(keep.any(1))
    orig = virtual.owner[sel][active]
    require(
        source.shape == previous.shape
        and np.all(previous >= -1)
        and np.all(pos < old.index.size)
        and np.all(pos // old.index.shape[1] == np.broadcast_to(virtual.owner[sel, None], keep.shape)[keep])
        and np.all(source[keep] > 0)
        and np.array_equal(virtual.sid[source[keep]], old.sid[old.index.ravel()[pos]])
        and np.array_equal(virtual.values[sel][active], old.values[orig])
        and not virtual.heavy[sel][active].any(),
        "crossed cached K2 observation",
    )
    missing = np.where(keep, 0, source)
    v, inv = local(virtual, inventory, sel, missing)
    off, hits, iso = second._events(v, inv, v.index)
    if not len(pos):
        return off, hits, iso
    return first._join(previous.ravel(), prior.paths.off, prior.paths.hits, off, hits, iso)
