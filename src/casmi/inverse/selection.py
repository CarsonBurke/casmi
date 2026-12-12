"""Exchangeable sampling from public formula support before a spectrum is seen."""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.e2s.isomers import COCONUT, LITERATURE, LOTUS

NP = COCONUT | LOTUS
POLICIES = ("tilt", "size", "paper", "natural", "formula", "replace")


@njit(cache=True, nogil=True)
def _census(off, reps, flags, denied, prices, use):
    # Iterate in physical order. A disabled row cannot even contribute to
    # batch totals. No raw drawing, alias or formula lookup is needed here.
    totals = np.zeros(3, np.int64)
    active = np.empty((use.sum(), 4), np.float64)
    i = block = 0
    for g in range(len(reps)):
        count = docs = natural = 0
        weight = 0.0
        needed = use[g]
        for r in range(off[g], off[g] + reps[g]):
            while block < len(denied) and denied[block] < r:
                block += 1
            if block < len(denied) and denied[block] == r:
                continue
            count += 1
            docs += int((flags[r] & LITERATURE) != 0)
            natural += int((flags[r] & NP) != 0)
            if needed:
                weight += np.exp(np.float64(prices[r]))
        if needed:
            active[i, 0] = count
            active[i, 1] = docs
            active[i, 2] = natural
            active[i, 3] = weight
            i += 1
        totals[0] += count
        totals[1] += docs
        totals[2] += natural
    return totals, active


def census(off, reps, flags, denied, prices, use):
    if not (
        off.ndim == reps.ndim == flags.ndim == denied.ndim == prices.ndim == use.ndim == 1
        and len(off) == len(reps) + 1
        and off[0] == 0
        and off[-1] == len(flags) == len(prices)
        and np.all((reps > 0) & (reps <= np.diff(off)))
        and flags.dtype == np.uint8
        and use.dtype == bool
        and use.shape == reps.shape
        and (denied >= 0).all()
        and (denied < len(flags)).all()
        and (np.diff(denied) > 0).all()
        and all(a.dtype.kind == "i" for a in (off, reps, denied))
        and prices.dtype in (np.float64, np.float32)
    ):
        raise ValueError("invalid selection census")
    return _census(off, reps, flags, denied, prices, use)


def population(totals, count):
    """Relative mass under a mixture of uniform, literature and natural-product draws.

    Normalize the measure in units of an unannotated catalogue representative.
    In the no-member limit retain one equivalent unit for an unknown formula.
    """
    if not (
        totals.shape == (3,)
        and (totals > 0).all()
        and (totals <= totals[0]).all()
        and count.ndim == 2
        and count.shape[1] == 4
        and np.isfinite(count).all()
        and (count >= 0).all()
        and (count[:, :3] <= count[:, 0:1]).all()
        and np.array_equal(count[:, 3] > 0, count[:, 0] > 0)
    ):
        raise ValueError("invalid population statistics")
    n, paper, natural, aggregate = count.T
    q = count[:, :3] @ (totals[0] / totals)
    size = np.maximum(n, 1)
    log_q = np.log(np.where(n > 0, q, 1))
    base = np.log(np.where(n > 0, aggregate, 1)) - np.log(size)
    return dict(
        tilt=log_q,
        size=np.log(size),
        paper=np.log1p(paper),
        natural=np.log1p(natural),
        formula=log_q - base,
        replace=log_q - base,
    )


def replacement(totals, size, flags, public):
    """Ratio of a registry-mixture draw to existing exp(public) / count."""
    scale = totals[0] / totals
    probability = scale[0] + scale[1] * ((flags & LITERATURE) != 0) + scale[2] * ((flags & NP) != 0)
    return np.log(size) + np.log(probability) - public


def apply(scores, index, direct, table, individual):
    """Use the same formula effect for written keys and catalogue candidates.

    For complete replacement the unknown isomer gets the population's average
    odds over its composition. Formula-scale evidence therefore still applies
    when the generated winner has no catalogue entry.
    """
    if not (
        scores.shape == index.shape == direct.shape
        and direct.dtype == bool
        and index.dtype.kind == "i"
        and np.isfinite(scores[direct]).all()
        and np.array_equal(index >= 0, np.isfinite(scores))
        and np.isneginf(scores[index < 0]).all()
        and tuple(table) == POLICIES
        and len(set(map(len, table.values()))) == 1
        and all(x.ndim == 1 and np.isfinite(x).all() for x in table.values())
        and (index < len(table["tilt"])).all()
        and individual.shape == (direct.sum(),)
        and np.isfinite(individual).all()
    ):
        raise ValueError("invalid selection decision")
    live = index >= 0
    out = {}
    for arm, update in table.items():
        y = scores.copy()
        y[live] += update[index[live]]
        if arm == "replace":
            y[direct] = scores[direct] + individual
        out[arm] = y
    return out
