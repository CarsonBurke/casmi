"""CPU inputs for candidate-independent scans, direction-specific transitions and native paths.

Amounts and addresses have distinct axes. Keep the full panel scan words indexed by physical
owner. Keep directional transition aliases in virtual cut order. The primary count is stored
once per drawing edge. Graph addresses are local to a drawing until scatter into a GPU batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from casmi.inverse import observed_acquisition, scan_context, trajectory_site_inputs
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_ion_tail as tail
from scripts.discovery import path_ladder_virtual_issue as carriers
from scripts.discovery import path_primary_issue as primary
from scripts.discovery import trajectory_ladder_marks as neutral
from scripts.discovery.observed_bundle import require


def scans(batch, observed, values, *, pool=None):
    """No training file lookup. Verify the inverse map to each original physical occurrence."""
    observed = np.asarray(observed)
    require(
        observed.ndim == 1
        and observed.dtype.kind in "iu"
        and np.all(observed >= 0)
        and observed.sum() < 2**31
        and values.shape == (len(observed), 96, 16)
        and values.dtype == np.float32
        and np.isfinite(values).all(),
        "invalid scan coordinates",
    )
    if batch is None:
        require(not observed.any() and not values.any(), "missing measured input")
        return np.zeros((*values.shape[:2], scan_context.WIDTH), "<u2")
    axis = np.r_[np.int32(0), observed.cumsum(dtype=np.int32)]
    vocab = tuple(batch._vocab)
    require(
        np.array_equal(np.diff(batch.owner_offsets), observed[observed > 0])
        and len(batch.precursor_mz) == axis[-1]
        and len(batch.mz) < 2**31
        and len(vocab) == len(set(vocab))
        and set(vocab) <= set(bridge.ADDUCTS),
        "unknown physical axis",
    )
    code = np.array([(bridge.ADDUCTS.index(k), 1 if k.endswith("+") else -1) for k in vocab], np.int32)
    adduct = code[batch.adduct_id]
    off = np.asarray(batch.peak_off, np.int32)
    parent = np.asarray(batch.precursor_mz, np.float64)
    mz = np.asarray(batch.mz, np.float64)
    require(
        len(off) == len(parent) + 1
        and off[0] == 0
        and np.all(np.diff(off) > 0)
        and off[-1] == len(mz) == len(batch.intensity)
        and batch.ce.shape[1] <= 6,
        "invalid physical measurement offsets",
    )
    ids, total, _, _ = tail._locate(axis, off, parent, mz, batch.intensity, values)
    restored = tail._decode(
        axis, off, parent, mz, batch.intensity, adduct, batch.ce, total, ids, np.arange(len(values))
    )
    require(
        np.array_equal(restored, values)
        and np.array_equal((ids >= 0).sum(1), np.minimum(values.shape[1], np.diff(off[axis]))),
        "changed measured peak or scan",
    )
    x, audit = scan_context.project(
        axis, off, parent, adduct[:, 1], batch.ce, mz, batch.intensity, ids, pool=pool
    )
    require(
        np.array_equal(audit[:, 0], np.diff(off[axis]))
        and np.array_equal(audit[:, 1], (ids >= 0).sum(1))
        and not x[ids < 0].any(),
        "incomplete scan reassignment",
    )
    return scan_context.bf16(x)


def precursor(base, groups, batch, observed, grid, coefficients):
    """Optional fixed-offer signed acquisition correction, after any composition offset."""
    require(
        base.dtype == np.float64
        and base.shape == groups.shape
        and np.isfinite(base).all()
        and not base[groups < 0].any(),
        "invalid precursor prices",
    )
    if coefficients is None:
        return base
    return base + observed_acquisition.correction(batch, observed, grid, groups, coefficients)


def counts(virtual):
    """Integer multiplicity in original drawing order, shared between the two directions."""
    sid, whole, off, cuts = virtual.sid, virtual.whole, virtual.cut_off, virtual.cuts
    require(
        len(sid) == len(whole) == len(off) - 1
        and sid[0] == -1
        and np.all(sid[1:] > sid[:-1])
        and off[0] == off[1] == 0
        and off[-1] == len(cuts)
        and np.all(np.diff(off).astype(np.uint32) <= 127)
        and cuts.shape[1] == whole.shape[1] == 24
        and whole.dtype == cuts.dtype == np.uint8,
        "incorrect directed transition inventory",
    )
    geometry = primary.Geometry(sid, whole.view(np.uint64), off, cuts.view(np.uint64))
    out = np.empty(len(cuts), np.uint8)
    primary._counts(geometry, np.zeros(len(sid), bool), 1, len(sid), out)
    require(np.all(out > 0), "missing primary multiplicity")
    return out


@dataclass(frozen=True, slots=True, eq=False)
class Transitions:
    count: np.ndarray
    alias: np.ndarray
    moments: np.ndarray


def transitions(virtual, *, pool=None):
    """Collapse duplicate signatures across every carrier profile of each physical owner."""
    owners = virtual.owner
    rows = virtual.index
    original = virtual.source.values
    require(
        owners.shape == (len(rows),)
        and owners.dtype.kind == "i"
        and (owners >= 0).all()
        and (owners < len(original)).all()
        and (np.diff(owners) >= 0).all()
        and original.shape[1:] == (96, 16)
        and virtual.values.shape == (len(owners), 96, 16)
        and rows.ndim == 2
        and np.all((rows >= 0) & (rows < len(virtual.sid)))
        and np.array_equal(original[owners, :, :6], virtual.values[..., :6])
        and np.array_equal(original[owners, :, 7:], virtual.values[..., 7:]),
        "incorrect virtual carrier axis",
    )
    carriers._check_carrier(original, owners, virtual.values[..., 6])
    count = counts(virtual)
    active, starts = np.unique(owners, return_index=True)
    bounds = np.r_[starts, len(owners)]
    length = int(np.diff(virtual.cut_off)[rows].sum(dtype=np.int64))
    require(length < 2**31, "too many incidence addresses")
    alias = np.empty(length, np.int32)
    parts = []

    def owner(k):
        slots = rows[bounds[k] : bounds[k + 1]].reshape(-1)
        code, signatures = neutral._group(virtual.cut_off, virtual.cuts, virtual.whole, slots, False)
        return code, neutral.moments(signatures, original[active[k]])[0]

    offset = levels = 0
    for code, moments in (map if pool is None else pool.map)(owner, range(len(active))):
        alias[offset : offset + len(code)] = code + levels
        offset += len(code)
        levels += len(moments)
        parts.append(moments)
    require(offset == len(alias) and levels < 2**28, "incomplete neutral transition projection")
    # The all-empty inventory never addresses this single dummy record.
    table = np.concatenate(parts) if levels else np.zeros((1, 2, 32), np.uint8)
    return Transitions(count, alias, table)


def topology(cols, first, second):
    """Evaluate native paths on one graph block while its raw columns are still present."""
    n = len(first.whole)
    padded = np.zeros((n + 1, 24), np.uint8)
    padded[1:] = first.whole
    raw = SimpleNamespace(whole=padded, cuts=first.cuts, cut_off=np.r_[np.int32(0), first.cut_off])
    rings = SimpleNamespace(ring_off=np.r_[np.int32(0), second.ring_off], ring=second.ring)
    return trajectory_site_inputs.block(raw, rings, cols, np.arange(1, n + 1, dtype=np.int32))


@dataclass(frozen=True, slots=True, eq=False)
class Graph:
    index: np.ndarray
    words: np.ndarray
    span: np.ndarray
    degree: int


class Geometry:
    """Assemble exact per-drawing native edges, following the tile order of the two-boundary store."""

    def __init__(self, count):
        self.index = np.zeros((count, 3), np.int32)
        self.words = [np.empty((0, 2), np.uint32)]
        self.span = [np.empty(0, np.uint16)]
        self.bonds = self.pairs = self.degree = 0
        self.next = 1

    def add(self, start, stop, part):
        bonds = self.bonds + int(part.offset[-1])
        pairs = self.pairs + int(part.pairs[-1])
        require(
            start == self.next < stop <= len(self.index)
            and len(part.offset) == len(part.pairs) == stop - start + 1
            and part.offset[0] == part.pairs[0] == 0
            and 2 * part.offset[-1] == len(part.words)
            and part.pairs[-1] == len(part.span)
            and bonds < 2**30
            and pairs < 2**31,
            "wrong chemistry tile or address overflow",
        )
        self.index[start:stop, 0] = self.bonds + part.offset[:-1]
        self.index[start:stop, 1] = np.diff(part.offset)
        self.index[start:stop, 2] = self.pairs + part.pairs[:-1]
        self.bonds, self.pairs = bonds, pairs
        self.degree = max(self.degree, int(part.degree))
        self.words.append(part.words)
        self.span.append(part.span)
        self.next = stop

    def finish(self, cut_off, ring_off):
        require(
            self.next == len(self.index) == len(cut_off) - 1 == len(ring_off) - 1
            and (self.index[:, 1] >= np.diff(cut_off) + np.diff(ring_off)).all(),
            "incomplete topology",
        )
        return Graph(self.index, np.concatenate(self.words), np.concatenate(self.span), self.degree)
