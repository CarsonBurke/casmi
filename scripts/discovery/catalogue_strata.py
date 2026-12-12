"""Exact FIT uncertainty for eight independent rank strata over thirty-one leaders."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import crossfit_mass as mass
from scripts.discovery import fit_structure_issue, rel_bank
from scripts.discovery.refit_model_data import require

WIDTHS = (1, 1, 2, 3, 4, 5, 7, 8)
DEPTHS = tuple(range(sum(WIDTHS) + 1))


def partition(n, fraction, variation, *, widths=WIDTHS, draws=32, passes=24):
    """Return exact relative variances for fixed logits. Each row is one inventory.

    Column h contains the fraction of full mass outside h exact leaders
    and the normalised squared population spread of that residual.
    """
    n = np.asarray(n)
    depth = sum(widths)
    require(
        min(widths) > 0
        and passes > 0
        and draws > depth
        and n.ndim == 1
        and fraction.shape == variation.shape == (len(n), depth + 1),
        "invalid partition",
    )
    counts, inverse = np.unique(n, return_inverse=True)
    fixed = variation[:, len(widths)] * mass.variance_factor(counts, len(widths), draws)[inverse]
    residual = variation[:, depth] * mass.variance_factor(counts, depth, draws)[inverse]
    active = n > draws
    head = np.zeros_like(fixed)
    cycled = np.zeros_like(fixed)
    expected = fraction[:, depth].copy()
    start = 0
    for d in widths:
        # Difference successive suffix sums to recover individual ranks.
        p = -np.diff(fraction[:, start : start + d + 1], axis=1)
        samples = d * p
        mean = samples.mean(axis=1)
        expected += mean
        centered = samples - mean[:, None]
        head += (centered**2).mean(axis=1)
        # Complete rotations have zero exposure variance at fixed prices.
        # The remaining positions are contiguous in cyclic rank order.
        r = passes % d
        if r:
            partial = sum(np.roll(centered, -i, axis=1) for i in range(r))
            cycled += ((partial / passes) ** 2).mean(axis=1)
        start += d
    expected[~active] = fraction[~active, 0]
    head[~active] = cycled[~active] = 0.0
    err = np.abs(expected - fraction[:, 0])
    v = np.stack((fixed, head + residual, head, residual, cycled), axis=1)
    require(
        np.isfinite(v).all() and (v >= 0).all() and not v[~active].any() and err.max(initial=0.0) < 2e-14,
        "inconsistent mass or exhaustive variance",
    )
    return v, err


def summary(v):
    base, strata, head, residual, cycled = v.T
    delta = strata - base
    return dict(
        n=len(v),
        median=np.median(v, axis=0).tolist(),
        mean=v.mean(axis=0).tolist(),
        over_point_one=(v[:, :2] > 0.1).mean(axis=0).tolist(),
        improved=int((delta < -1e-14).sum()),
        worsened=int((delta > 1e-14).sum()),
        most_increase=float(delta.max()),
        cycle_vs_head=float(cycled.sum() / head.sum()) if head.sum() else 0.0,
    )


def run():
    start = perf_counter()
    bank, layout = rel_bank.open_bank()
    tape, _ = fit_structure_issue.tape()
    targets = rel_bank.answers(bank)
    present = np.flatnonzero(targets >= 0)
    eligible = np.ones(bank.off[-1], dtype=bool)
    eligible[targets[present]] = False
    require(len(present) == 69112 and eligible.sum() == 31766682, "different FIT witnesses")
    n = np.zeros(len(present), dtype=int)
    rank = np.empty_like(n)
    fraction = np.empty((len(present), len(DEPTHS)))
    variation = np.empty_like(fraction)
    for j, i in enumerate(present):
        lo, hi = bank.off[bank.group[i] : bank.group[i] + 2]
        row = tape[layout.scores[i] : layout.scores[i + 1]]
        n[j], rank[j], _, fraction[j], variation[j] = mass.row_stats(
            row, targets[i] - lo, eligible[lo:hi], DEPTHS
        )
    v, error = partition(n, fraction, variation)
    require((n == 0).sum() == 23 and (n >= 10000).sum() == 11551, "changed population")
    print(
        "Missing",
        len(targets) - len(present),
        "empty",
        int((n == 0).sum()),
        "exhaustive",
        int((n <= 32).sum()),
    )
    print("Max relative partition mean error", error.max())
    print("Variance order: exact8, stratified, strata_only, tail_only, strata_24_pass_mean")
    for label, mask in dict(
        all=n >= 0,
        broad=n >= 10000,
        small=n < 2048,
        wrong=rank > 1,
        paid=rank <= 25,
        nearly_full=(n > 32) & (n <= 64),
    ).items():
        print(label, json.dumps(summary(v[mask]), allow_nan=False))
    print("seconds", perf_counter() - start)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
