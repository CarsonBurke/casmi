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


def log_bound(variance, log_floor):
    """Sharp upper bound on -E log X from X >= exp(log_floor), E X=1 and Var X."""
    variance, log_floor = np.broadcast_arrays(variance, log_floor)
    require(
        np.isfinite(variance).all()
        and np.isfinite(log_floor).all()
        and (variance >= 0).all()
        and (log_floor <= 0).all()
        and np.all((variance == 0) | (log_floor < 0)),
        "impossible moments",
    )
    live = variance > 0
    gap = np.zeros(variance.shape, dtype=float)
    v = variance[live]
    lower = log_floor[live]
    left = -np.expm1(lower)
    right = v / left
    # Remove the (mean-zero) linear term from both supporting values before
    # summation. The limiting case near one then avoids cancellation.
    gap[live] = (v * (-lower - left) + left**2 * (right - np.log1p(right))) / (v + left**2)
    return gap


def envelopes(n, fraction, variation, fixed_and_strata, target):
    """Bound the log gaps for all three proposals without additional sampling."""
    uniform = variation[:, 0] * mass.variance_factor(n, 0)
    absent = fraction[:, -1].copy()
    begin = 0
    for d in WIDTHS:
        p = -np.diff(fraction[:, begin : begin + d + 1], axis=1)
        absent += (p - p.min(axis=1, keepdims=True)).sum(axis=1)
        begin += d
    floors = np.column_stack((target, np.log1p(-fraction[:, len(WIDTHS)]), np.log1p(-absent)))
    v = np.column_stack((uniform, fixed_and_strata[:, :2]))
    gap = log_bound(v, floors)
    require(np.isfinite(gap).all() and (gap >= 0).all() and not gap[n <= 32].any(), "invalid bound")
    return gap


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
    target = np.empty(len(n))
    fraction = np.empty((len(present), len(DEPTHS)))
    variation = np.empty_like(fraction)
    for j, i in enumerate(present):
        lo, hi = bank.off[bank.group[i] : bank.group[i] + 2]
        row = tape[layout.scores[i] : layout.scores[i + 1]]
        n[j], rank[j], _, fraction[j], variation[j] = mass.row_stats(
            row, targets[i] - lo, eligible[lo:hi], DEPTHS
        )
        if fraction[j, 0] < 1 - 1e-8:
            target[j] = np.log1p(-fraction[j, 0])
        else:
            # Avoid losing very small target probabilities to rounding when
            # subtracting the competitors' mass from one.
            z = float(row[targets[i] - lo])
            others = row[eligible[lo:hi]].astype(float)
            target[j] = -np.logaddexp(0.0, np.logaddexp.reduce(others - z))
    v, error = partition(n, fraction, variation)
    bound = envelopes(n, fraction, variation, v, target)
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
    print("Upper log-gap order: uniform, exact8, stratified")
    for label, mask in dict(
        all=n >= 0,
        broad=n >= 10000,
        small=n < 2048,
        wrong=rank > 1,
        paid=rank <= 25,
        nearly_full=(n > 32) & (n <= 64),
    ).items():
        print(label, json.dumps(summary(v[mask]), allow_nan=False))
        b = bound[mask]
        print(
            label,
            "log_gap_bound",
            json.dumps(
                dict(
                    mean=b.mean(axis=0).tolist(),
                    median=np.median(b, axis=0).tolist(),
                    improved=int((b[:, 2] < b[:, 1] - 1e-14).sum()),
                    worsened=int((b[:, 2] > b[:, 1] + 1e-14).sum()),
                ),
                allow_nan=False,
            ),
        )
    print("seconds", perf_counter() - start)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
