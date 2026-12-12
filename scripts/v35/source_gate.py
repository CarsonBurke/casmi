"""Transfer supported order changes while preserving the prior's confidence distribution.

This module reads only the authenticated prior and the measured physical scores.
It does not open an answer archive, reader statistics or exposure information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.eval.replay import require
from scripts.v34.catalogue_mass import peak_mass

MODEL = "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35"
READERS = ("conditional", "shared", "raw")
PACKETS = ("direct", "direct_library", "direct_clear")


@dataclass(frozen=True)
class Issue:
    values: dict[str, np.ndarray]
    shifts: np.ndarray
    stats: dict


def _transport(group, d, evidence):
    """Exchange adjacent incumbent slots only on strict agreement at every vertex.

    Mixed scores are linear in the physical logits. A strict ordering at each
    vertex holds over their convex hull. Tied incumbent blocks remain fixed and
    nobody crosses them. Each inverted pair crosses exactly once.
    """
    order = np.lexsort((-d, group))
    split = np.flatnonzero(np.diff(group[order])) + 1
    frozen = np.zeros(len(d), dtype=bool)
    edges = order[1:][(np.diff(d[order]) == 0) & (np.diff(group[order]) == 0)]
    other = order[:-1][(np.diff(d[order]) == 0) & (np.diff(group[order]) == 0)]
    frozen[edges] = frozen[other] = True
    mixed = d[:, None] * 0.5 + evidence * 0.5
    require(np.isfinite(mixed).all(), "invalid mixed scores")
    rank = order.copy()
    swaps = 0
    for row in np.split(rank, split):
        for i in range(1, len(row)):
            k = row[i]
            if frozen[k]:
                continue
            j = i
            while j and not frozen[row[j - 1]] and (mixed[k] > mixed[row[j - 1]]).all():
                row[j] = row[j - 1]
                j -= 1
                swaps += 1
            row[j] = k
    out = np.empty_like(d)
    out[rank] = d[order]
    np.testing.assert_array_equal(out[np.lexsort((-out, group))], d[order])
    return out, swaps


def _leaders(group, d, size):
    peak = np.full(size, -np.inf)
    np.maximum.at(peak, group, d)
    active = np.flatnonzero(d == peak[group])
    count = np.bincount(group[active], minlength=size)
    # Empty cells and tied leaders never supply an endpoint.
    index = np.full(size, -1, dtype=np.int64)
    index[group[active]] = active
    index[count != 1] = -1
    return peak.reshape(-1, 2), index.reshape(-1, 2)


def _changes(owner, formula, generated, direct, transported, evidence):
    """Cap discovery shifts by the weakest reversal before and after local reassignment."""
    groups = 2 * owner + generated
    n = owner[-1] + 1
    d, before = _leaders(groups, direct, n * 2)
    t, after = _leaders(groups, transported, n * 2)
    np.testing.assert_array_equal(d, t)
    rows = np.flatnonzero((before >= 0).all(1) & (after >= 0).all(1))
    same = np.all(formula[before[rows]] == formula[before[rows, 0], None], axis=1)
    np.testing.assert_array_equal(formula[before[rows]], formula[after[rows]])
    rows = rows[same]
    gap = d[rows, 1] - d[rows, 0]
    require(np.isfinite(gap).all(), "nonfinite source gap")
    direction = np.sign(gap)
    weakest = np.full(len(rows), np.inf)
    for pair in (before[rows], after[rows]):
        physical = evidence[pair[:, 1]] * 0.5 - evidence[pair[:, 0]] * 0.5
        supports = -direction[:, None] * (gap[:, None] * 0.5 + physical)
        weakest = np.minimum(weakest, supports.min(1))
    shift = np.zeros(n)
    mask = (weakest > 0) & (direction != 0)
    target = -direction[mask] * np.minimum(abs(gap[mask]), weakest[mask])
    shift[rows[mask]] = target - gap[mask]
    require((abs(shift[rows]) <= 2 * abs(gap)).all(), "unbounded change")
    return shift, len(rows)


def transfer(start, owner, formula, generated, direct, physical):
    """Issue all score vectors on the full offered universe without labels."""
    from scripts.v34.slate_response import Partition

    require(generated.dtype == bool and direct.ndim == 1 and direct.size > 0, "invalid slate")
    require(start.ndim == 1 and start.dtype.kind in "iu" and len(start) > 0, "invalid starts")
    n = np.diff(np.r_[start, len(direct)])
    require(start[0] == 0 and (n > 0).all(), "invalid slate boundaries")
    require(owner.dtype.kind in "iu" and np.array_equal(owner, np.repeat(np.arange(len(n)), n)), "bad owner")
    require(formula.dtype.kind in "iu" and (formula >= 0).all(), "invalid formula")
    require(formula.shape == direct.shape == generated.shape, "different support")
    require(set(physical) == set(READERS), "wrong physical readers")
    require(
        all(
            x.dtype == np.float64 and x.shape == direct.shape and np.isfinite(x).all()
            for x in (direct, *physical.values())
        ),
        "invalid reader input",
    )
    direct = np.asarray(direct, dtype=np.float64)
    evidence = np.column_stack([physical[k] for k in READERS])
    cell = Partition(np.ones(len(direct), bool), owner, formula, generated)
    origin = cell.allocate(direct, 0.5 * (direct + evidence[:, 0]))
    _, peak = peak_mass(start, generated, direct)
    one, n_one = _transport(cell.group, direct, evidence[:, :1])
    within, n_within = _transport(cell.group, direct, evidence)
    shift, n_pairs = _changes(owner, formula, generated, direct, within, evidence)
    add = generated * shift[owner]
    values = dict(origin=origin, peak=peak, one=one, within=within, source=direct + add, joint=within + add)
    stats = dict(
        same_formula_unique=n_pairs,
        shifts=int(np.count_nonzero(shift)),
        to_generated=int((shift > 0).sum()),
        to_catalogue=int((shift < 0).sum()),
        max_abs_shift=float(abs(shift).max()),
        one_inversions=n_one,
        within_inversions=n_within,
    )
    for name, x in values.items():
        require(np.isfinite(x).all(), "nonfinite issuance")
        stats[name + "_slots"] = int((x != direct).sum())
        stats[name + "_owners"] = int(np.logical_or.reduceat(x != direct, start).sum())
        x.setflags(write=False)
    shift.setflags(write=False)
    return Issue(values, shift, stats)


def issue():
    from scripts.v34 import slate_response

    prior, physical, valid, slots = slate_response.inputs(slate_response.ROOT / "model_domains", MODEL)
    require(valid.shape == (34615,) and valid.all(), "wrong physical support")
    fields = tuple(prior[key] for key in ("start", "owner", "formula_id", "generated"))
    packets = {k: transfer(*fields, prior[k], physical) for k in PACKETS}
    return prior, slots, packets
