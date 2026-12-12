"""Measure exhaustive FIT rival mass and analytic tail uncertainty before a new fit."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import fit_structure_issue, rel_bank
from scripts.discovery.refit_model_data import require

HEADS = (0, 1, 2, 4, 8, 16, 32)


def variance_factor(n, h, draws=32):
    """E[(1-k/M)/k] over the hypergeometric overlap. Exhaustive tails have zero variance."""
    n = np.asarray(n, dtype=np.int64)
    require(n.ndim == 1 and (n >= 0).all() and 0 <= h <= draws and draws > 0, "invalid inventory")
    out = np.zeros(len(n))
    live = n > draws
    count = n[live]
    tail = count - h
    lo = np.maximum(0, draws - tail)
    weight = np.ones(len(count))
    mass = np.zeros_like(weight)
    norm = np.zeros_like(weight)
    for j in range(h + 1):
        # Begin at the first nonempty term. Its normalizing constant cancels.
        use = j >= lo
        k = max(draws - j, 1)
        mass += use * weight * (1 / k - 1 / tail)
        norm += use * weight
        weight[use] *= (h - j) * (draws - j) / ((j + 1) * (tail[use] - draws + j + 1))
    out[live] = mass / norm
    return out


def row_stats(prices, target, allowed, heads=HEADS):
    """Work in units of the denominator including only the exact measured target."""
    require(
        prices.ndim == 1
        and prices.shape == allowed.shape
        and 0 <= target < len(prices)
        and allowed.dtype == np.bool_
        and not allowed[target]
        and np.isfinite(prices).all(),
        "invalid target and catalogue",
    )
    z = float(prices[target])
    rank = 1 + int(np.count_nonzero(prices > z))
    rest = prices[allowed].astype(float)
    n = len(rest)
    center = max(z, rest.max(initial=z))
    rest -= center
    np.exp(rest, out=rest)
    cut = max(0, n - max(1, max(heads)))
    if cut:
        rest.partition(cut)
    first = rest[cut:]
    first.sort()
    # At each exact head depth read the suffix moments without subtracting two
    # almost equal totals. This matters when a single rival owns most mass.
    suffix = np.r_[rest[:cut].sum(), first].cumsum()
    sq = np.r_[rest[:cut] @ rest[:cut], first * first].cumsum()
    size = np.maximum(n - np.asarray(heads), 0)
    j = np.maximum(len(first) - np.asarray(heads), 0)
    denom = np.exp(z - center) + suffix[-1]
    fraction = suffix[j] / denom
    top = first[-1] / denom if n else 0.0
    # M² * finite-population variance of normalized weights. The overlap
    # expectation is a function of the inventory size alone, applied later.
    spread = sq[j] - suffix[j] ** 2 / np.maximum(1, size)
    variation = np.maximum(0, spread) * size**2 / np.maximum(1, size - 1) / denom**2
    return n, rank, top, fraction, np.where(size > 1, variation, 0)


def summary(n, occupied, fraction, variation, top):
    x = fraction[occupied]
    v = variation[occupied]
    total = x[:, 0].sum()
    return dict(
        owners=int(occupied.sum()),
        rivals=float(n[occupied].mean()),
        pressure=float(x[:, 0].mean()),
        strongest=float(top[occupied].mean()),
        captured=(1 - x.sum(0) / total).tolist(),
        median_relative_variance=np.median(v, axis=0).tolist(),
        fraction_above_point_one=(v > 0.1).mean(0).tolist(),
        mean_relative_variance=v.mean(0).tolist(),
    )


def run():
    started = perf_counter()
    bank, layout = rel_bank.open_bank()
    tape, _ = fit_structure_issue.tape()
    targets = rel_bank.answers(bank)
    present = np.flatnonzero(targets >= 0)
    eligible = np.ones(bank.off[-1], dtype=bool)
    eligible[targets[present]] = False
    require(len(present) == 69112 and eligible.sum() == 31_766_682, "changed FIT registry")
    n = np.zeros(len(present), dtype=int)
    rank = np.zeros_like(n)
    top = np.zeros(len(n))
    fractions = np.empty((len(n), len(HEADS)))
    variation = np.empty_like(fractions)
    for j, i in enumerate(present):
        lo, hi = bank.off[bank.group[i] : bank.group[i] + 2]
        row = tape[layout.scores[i] : layout.scores[i + 1]]
        n[j], rank[j], top[j], fractions[j], variation[j] = row_stats(row, targets[i] - lo, eligible[lo:hi])
    unique, ix = np.unique(n, return_inverse=True)
    for i, h in enumerate(HEADS):
        variation[:, i] *= variance_factor(unique, h)[ix]
    require(np.isfinite(variation).all() and np.all(variation >= 0), "nonfinite variance")
    print("Heads", HEADS, "missing", len(targets) - len(n), "empty", int((n == 0).sum()))
    for label, mask in dict(
        all=n >= 0, broad=n >= 10000, small=n < 2048, wrong=rank > 1, paid=rank <= 25
    ).items():
        print(label, json.dumps(summary(n, mask, fractions, variation, top), allow_nan=False))
    print("Seconds", perf_counter() - started)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
