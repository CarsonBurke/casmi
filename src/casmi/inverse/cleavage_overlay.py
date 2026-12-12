"""Sparse uncontracted atom statistics for physical bridge and ring endpoints.

Only drawings with merged sites or incomplete adjacency need an overlay.
Address original atoms by cut bytes 2 and 3, retaining the signed packed
candidate and hit coordinates. The atom aggregates support any bond direction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl
from numba import njit

from casmi.inverse import cleavage_environment


def require(ok, why):
    if not ok:
        raise ValueError(why)


@njit(cache=True, nogil=True)
def _affected(sites):
    mask = np.zeros(len(sites), np.bool_)
    for i in range(len(sites)):
        for j in range(48):
            if sites[i, j, 2] >= 64:
                mask[i] = True
                break
    return mask


def affected(bridge, sites):
    """Include the few <=48-atom drawings with degree overflow."""
    require(sites.shape == (len(bridge.sid), 48, 8) and sites.dtype == np.uint8, "wrong site axis")
    mask = _affected(sites)
    require(np.all(mask | (bridge.whole[:, 5] <= 48)) and not mask[0], "unmarked site loss")
    return np.flatnonzero(mask)


@njit(cache=True, inline="always")
def _incoming(out, atom, order):
    for j in range(16):
        out[j] += atom[j]
    if order == 4:
        out[15] += 1
    else:
        out[14] += order - 1


@njit(cache=True, inline="always")
def _continuation(out, neighbor, origin, order, planar):
    # Sum of all outgoing edges at this neighbor excluding its return to us.
    ps = 0
    polar = 0
    for j in range(16):
        value = neighbor[j] - origin[j]
        if j == 3 or j == 4:
            ps += value
        else:
            out[j] += value
        if 1 <= j <= 4:
            polar += value
    out[3] += ps
    if planar:
        out[4] += polar
    if order == 4:
        out[15] -= 1
    else:
        out[14] -= order - 1


@njit(cache=True, inline="always")
def _planar(raw):
    return raw[4] or raw[7] == 1 or raw[7] == 2


@njit(cache=True, nogil=True)
def _fill(rows, slots, offsets, roots, counts, status, ao, atom, bo, bond, feat):
    for k in range(len(rows)):
        row, slot = rows[k], slots[k]
        start, stop = offsets[slot], offsets[slot + 1]
        a = ao[row]
        n = stop - start
        if status[row] or n != ao[row + 1] - a or bo[row + 1] - bo[row] > 3 * n:
            raise ValueError("changed raw molecular graph")
        for i in range(n):
            raw = atom[a + i]
            elem, degree, h, charge, arom, rings, ring_size, hyb = raw[:8]
            if not (
                0 <= elem < 16
                and 0 <= degree <= 6
                and 0 <= h <= 7
                and -8 <= charge <= 23
                and 0 <= arom <= 1
                and 0 <= rings <= 3
                and 0 <= ring_size <= 9
                and 0 <= hyb <= 4
            ):
                raise ValueError("invalid native atom fields")
            root = roots[start + i]
            root[0], root[1] = elem + 1, h + 8 * (charge + 8)
            root[2], root[3] = degree + 8 * arom + 16 * rings, ring_size + 16 * hyb
            # No truncation bits. Degree still follows the original atom table.
            node = counts[start + i, 0]
            node[0] = 1
            node[1], node[2], node[3], node[4] = elem == 2, elem == 3, elem == 4, elem == 5
            node[5], node[6] = elem == 1 or elem >= 6, h
            node[7] = (elem == 2 or elem == 3 or elem == 5) and h > 0
            node[8], node[9], node[10] = charge > 0, charge < 0, arom
            node[11] = 0 if arom else (2 if hyb == 1 else (1 if hyb == 2 else 0))
            node[12], node[13] = rings, max(0, degree - 2)
        for b in range(bo[row], bo[row + 1]):
            u, v = bond[b]
            order = feat[b, 0]
            if not (u < n and v < n and u != v and 1 <= order <= 4):
                raise ValueError("invalid native bond")
            _incoming(counts[start + u, 1], counts[start + v, 0], order)
            _incoming(counts[start + v, 1], counts[start + u, 0], order)
        for b in range(bo[row], bo[row + 1]):
            u, v = bond[b]
            order = feat[b, 0]
            _continuation(
                counts[start + u, 2], counts[start + v, 1], counts[start + u, 0], order, _planar(atom[a + v])
            )
            _continuation(
                counts[start + v, 2], counts[start + u, 1], counts[start + v, 0], order, _planar(atom[a + u])
            )


@dataclass(frozen=True, slots=True)
class Native:
    """Compact totals on sorted local or catalogue drawing IDs, no padding row."""

    sid: np.ndarray
    offsets: np.ndarray
    roots: np.ndarray
    counts: np.ndarray

    def locate(self, bridge, sites):
        which = affected(bridge, sites)
        ids = bridge.sid[which]
        ix = np.searchsorted(self.sid, ids)
        require(
            np.all(ix < len(self.sid))
            and np.array_equal(self.sid[ix], ids)
            and np.array_equal(self.offsets[ix + 1] - self.offsets[ix], bridge.whole[which, 5]),
            "missing or inconsistent raw drawing",
        )
        lookup = np.full(len(bridge.sid), -1, np.int32)
        lookup[which] = self.offsets[ix]
        return lookup


class Builder:
    """One pass over arbitrary raw graph blocks, including mounted observed_sites tiles."""

    def __init__(self, sid, size):
        require(
            sid.ndim == 1
            and sid.dtype.kind == "i"
            and size.shape == sid.shape
            and np.all(sid[1:] > sid[:-1])
            and np.all(sid >= 0)
            and np.all((size >= 1) & (size <= 128))
            and size.sum() < 2**31,
            "bad raw drawing axis",
        )
        ptr = np.r_[np.int32(0), size.cumsum(dtype=np.int32)]
        self.raw = Native(
            sid.astype(np.int32), ptr, np.zeros((ptr[-1], 4), np.uint8), np.zeros((ptr[-1], 3, 16), np.int16)
        )
        self.seen = np.zeros(len(sid), bool)

    def add(self, slots, rows, cols):
        slots, rows = np.asarray(slots, np.int64), np.asarray(rows, np.int64)
        require(
            slots.shape == rows.shape
            and rows.ndim == 1
            and np.all((rows >= 0) & (rows < len(cols["status"])))
            and np.all((slots >= 0) & (slots < len(self.seen)))
            and len(np.unique(slots)) == len(slots)
            and not self.seen[slots].any(),
            "invalid or duplicate raw addresses",
        )
        data = self.raw
        _fill(
            rows,
            slots,
            data.offsets,
            data.roots,
            data.counts,
            *(cols[key] for key in ("status", "atom_off", "atom", "bond_off", "bond", "bond_feat")),
        )
        self.seen[slots] = True

    def finish(self):
        require(self.seen.all(), "incomplete raw drawing coverage")
        return self.raw


def portable(bridge, sites, root, pin):
    """No local training graph needed. Use catalogue IDs, never historical literal IDs."""
    from scripts.discovery import observed_sites

    require(getattr(bridge, "role", "") != "historical", "historical literal IDs are not physical")
    selected = affected(bridge, sites)
    raw = Builder(bridge.sid[selected], bridge.whole[selected, 5])
    if len(selected):
        for span, cols in observed_sites.ordered(root, raw.raw.sid, pin):
            slots = np.arange(span.start, span.stop)
            raw.add(slots, np.arange(len(slots)), cols)
    return raw.finish()


@triton.jit
def _excluding(COUNTS, here, other, extra, live, j):
    total = tl.load(COUNTS + here[:, None] * 48 + 16 + j[None, :], live[:, None], 0).to(tl.int32)
    back = tl.load(COUNTS + other[:, None] * 48 + j[None, :], live[:, None], 0).to(tl.int32)
    return total - back - extra


@triton.jit
def _emit(COUNTS, root, across, near, reverse, live, OUT, lane, j):
    distant = tl.load(COUNTS + root[:, None] * 48 + 32 + j[None, :], live[:, None], 0).to(tl.int32)
    # P and S are distinct at radius 1. Radius 2 keeps their sum plus
    # the number of polar atoms reached via aromatic/sp/sp2 neighbors.
    ps = tl.sum(tl.where((j[None, :] == 3) | (j[None, :] == 4), reverse, 0), 1)
    polar = tl.sum(tl.where((j[None, :] >= 1) & (j[None, :] <= 4), reverse, 0), 1)
    hyb = (across >> 28) & 15
    pi = ((across & (8 << 16)) != 0) | (hyb == 1) | (hyb == 2)
    subtract = tl.where(
        j[None, :] == 3, ps[:, None], tl.where(j[None, :] == 4, tl.where(pi, polar, 0)[:, None], reverse)
    )
    far = (distant - subtract).to(tl.float32)
    close = near.to(tl.float32)
    tl.store(OUT + lane[:, None] * 64 + j[None, :], close / (1.0 + close), live[:, None])
    tl.store(OUT + lane[:, None] * 64 + 16 + j[None, :], far / (1.0 + far), live[:, None])


@triton.jit
def _restore(
    ROOT, COUNTS, LOOKUP, INDEX, CUT, CANDIDATE, LIVE, UV, OUT, N, ENV: tl.constexpr, BLOCK: tl.constexpr
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = tl.load(LIVE + lane, lane < N, 0).to(tl.int1)
    candidate = tl.load(CANDIDATE + lane, active, 0)
    draw = tl.load(INDEX + candidate, active, 0)
    base = tl.load(LOOKUP + draw, active, -1)
    live = base >= 0
    if tl.max(live.to(tl.int32), 0) != 0:
        word = tl.load(CUT + lane * 3, live, 0)
        a = base + ((word >> 16) & 255).to(tl.int32)
        b = base + ((word >> 24) & 255).to(tl.int32)
        u = tl.load(ROOT + a, live, 0)
        v = tl.load(ROOT + b, live, 0)
        tl.store(UV + lane * 2, u, live)
        tl.store(UV + lane * 2 + 1, v, live)
        if ENV:
            order = ((word >> 32) & 255).to(tl.int32)
            j = tl.arange(0, 16)
            extra = tl.where(
                j[None, :] == 14,
                tl.where(order == 4, 0, order - 1)[:, None],
                (j[None, :] == 15).to(tl.int32) * (order[:, None] == 4),
            )
            near = _excluding(COUNTS, a, b, extra, live, j)
            far = _excluding(COUNTS, b, a, extra, live, j)
            _emit(COUNTS, a, v, near, far, live, OUT, lane, j)
            _emit(COUNTS, b, u, far, near, live, OUT + 32, lane, j)


class Overlay:
    """Apply only to a fresh pack, never the store's immutable source arrays."""

    def __init__(self, raw, lookup, device):
        self.lookup = torch.as_tensor(lookup, device=device)
        self.root = torch.as_tensor(raw.roots, device=device)
        self.counts = torch.as_tensor(raw.counts, device=device)
        self.enabled = bool(len(raw.sid) and np.any(lookup >= 0))

    def apply(self, sites, index, cut, candidate, live, roots, *, chemical=True):
        env = cleavage_environment.environment(sites, index, cut, candidate, live) if chemical else None
        if not self.enabled or not len(cut):
            return env
        if cut.device.type != "cuda":
            raise ValueError("raw restoration requires CUDA")
        require(
            roots.is_contiguous()
            and roots.shape == (len(cut), 2, 4)
            and roots.dtype == torch.uint8
            and self.lookup.shape == (len(sites),),
            "wrong roots or drawing axis",
        )
        with torch.cuda.device(cut.device):
            _restore[(triton.cdiv(len(cut), 32),)](
                self.root.view(torch.int32),
                self.counts,
                self.lookup,
                index,
                cut.view(torch.int64),
                candidate,
                live,
                roots.view(torch.int32),
                env,
                len(cut),
                chemical,
                32,
                num_warps=2,
            )
        return env
