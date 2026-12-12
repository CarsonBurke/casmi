"""Exact tight-precision incidence, with equal opportunities at the three controls."""

from __future__ import annotations

import numba as nb
import numpy as np

from scripts.discovery import ion_bridge_match as bridge
from scripts.discovery import observed_tail_contrast as windows
from scripts.discovery import prospective_precision_events as ledger
from scripts.discovery.prospective_frame import require

PIN = "04dda633b4b0abbc72746c279edc4bf5d39146f8392fdef724021bcb16be2ca2"
KINDS = ("direct", "joint")
SIDES = ("measured", "positive", "negative")
FIELDS = (("direct", "direct_plus", "direct_minus"), ("joint", "plus", "minus"))
SHIFTS = np.array([[windows.FIELDS.index(x) for x in row] for row in FIELDS], np.int32)


def complete(values):
    """Admission by direct alone implies all precise hits are in the central ledger."""
    product = values[:, :, 0].astype(np.float64)
    pmz = values[:, :, 2].astype(np.float64)
    error = 5e-6 * product + bridge.UNIT * 0.5
    tol = np.maximum(bridge.MIN_DA, bridge.RELATIVE * pmz)
    require(
        np.all(windows.SHIFT + error < tol) and windows.SHIFT == ledger.audit.shadow.OFFSET,
        "residual support truncated",
    )
    return float((tol - error - windows.SHIFT).min())


@nb.njit(cache=True)
def record(target, kind, index, page, origin, position, values, off, hits):
    """Four states per candidate-occurrence, independently at each tolerance and shift."""
    count = np.zeros((len(KINDS), len(SIDES)), np.int64)
    width = index.shape[1]
    for slot, molecule in enumerate(index.ravel()):
        if not molecule:
            if off[slot + 1] != off[slot]:
                raise ValueError("event on padded offer")
            continue
        row, candidate = divmod(slot, width)
        col = position[origin[row], candidate]
        if col < 0:
            raise ValueError("missing drawing")
        col %= width
        q = page[row]
        for p in range(off[slot], off[slot + 1]):
            hit = hits[p]
            j = hit[0]
            if j >= 96 or values[q, j, 0] <= 0:
                raise ValueError("missing physical measurement")
            bits = windows.passband(hit, np.float64(values[q, j, 0]), np.float64(values[q, j, 2]))
            for mode in range(2):
                for side in range(3):
                    if bits & (1 << SHIFTS[mode, side]):
                        count[mode, side] += 1
                        target[mode, side, q, col, kind, j // 8] |= np.uint8(1 << (j % 8))
    return count


def project():
    """Compute six incidence grids, sharing one read of each existing physical event."""
    real, v, two, groups, axis, t, _ = ledger.arrays()
    extra = ledger.load(PIN, axis)
    controls = ledger.audit.controls()
    n = len(groups)
    fine = np.zeros((2, 3, *real.shape), np.uint8)
    active = np.packbits(controls["eligible"], axis=1, bitorder="little")[:, None, None, :]
    counts = {}
    for j, (k, source) in enumerate(zip(ledger.KINDS, extra, strict=True)):
        off, hits = (v.hit_off, v.hits) if not j else (two.off, two.hits)
        counts["prefix_" + k] = record(
            fine[:, :, :n],
            j,
            v.index,
            v.owner,
            np.arange(len(v.index)),
            v.position,
            v.source.values,
            off,
            hits,
        ).tolist()
        counts["extra_" + k] = record(
            fine[:, :, n:],
            j,
            axis.index,
            axis.page,
            axis.origin,
            v.position,
            axis.measured,
            source.off,
            source.hits,
        ).tolist()
    require(
        not np.any(fine[1] & ~fine[0]) and not np.any(fine[0] & ~real),
        "precise incidence escaped broad assignment",
    )
    for z, key in enumerate(SIDES[1:], 1):
        require(
            not np.any(fine[0, z, n:] & ~controls[key] & active),
            "eligible control did not reproduce shifted opportunity",
        )
    stats = dict(limit=min(complete(v.source.values), complete(axis.measured)), counts=counts)
    return real, fine, controls, t, groups, v.source.values, stats


def balanced(support):
    """Predeclared density sensitivity, symmetric in the three endpoints."""
    count = np.count_nonzero(support, axis=1)
    hi, lo = count.max(axis=0), count.min(axis=0)
    return (lo > 0) & (hi - lo <= np.maximum(1, hi // 10))


def controls_at(menu, positions, batch):
    """Select both pairs against measured and one bilateral control with the same budget."""
    selections = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        chosen = menu.choose(positions, batch[a], 16, shadow=batch[b])
        addr = chosen.order
        d1, d2 = chosen.left[addr], chosen.right[addr]
        selected = np.array([d1.mean(), d2.mean(), (d1 - d2).mean()]) / menu.mass.sum()
        totals = (
            np.array([chosen.left.mean(), chosen.right.mean(), (chosen.left - chosen.right).mean()])
            / menu.mass.sum()
        )
        i, j = menu.i[menu.tie], menu.j[menu.tie]
        first, second = batch[a][:, addr], batch[b][:, addr]
        claims = first[i] != first[j]
        rivals = second[i] != second[j]
        selections[(a, b)] = (np.r_[selected, totals], claims.any(1), rivals.any(1))
    return selections
