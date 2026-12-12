"""Exact survival probabilities and gradient intervals under stationary ordinal rankings."""

import numpy as np

from casmi import usage
from scripts.discovery import risk_bounds
from scripts.discovery.refit_model_data import require


def intervals(target, rival, rest, count, *, visits=24, packet=32):
    """Bound the strongest rival's first and second moments, averaged over visits."""
    t, x, r, n = (np.asarray(a, float).reshape(-1, 1) for a in (target, rival, rest, count))
    require(
        visits >= 1 and packet >= 1 and (n >= 1).all() and (t > 0).all() and (x > 0).all() and (r >= 0).all(),
        "invalid stationary catalogue",
    )
    b = np.minimum(n, packet * np.arange(visits))
    fresh = np.minimum(n - b, packet)
    w = (n - b) / np.maximum(fresh, 1)
    full = x / (t + x + r)
    # The remainder charge varies with the realized permutation. The
    # conditional mean is exact within the subset still to be sampled.
    charged = w * x
    mean_other = (n - w) * r / np.maximum(1, n - 1)
    first_lo = charged / (t + charged + mean_other)
    first_hi = charged / (t + charged)
    known_hi = x / (t + x)
    per_visit = []
    for power in (1, 2):
        for scheduled, discovered in ((full, first_lo), (known_hi, first_hi)):
            bounded = (b * scheduled**power + fresh * discovered**power) / n
            per_visit.append(np.where(n <= packet, full**power, bounded))
    return full.ravel(), np.stack(per_visit)


def catalogue():
    bank, layout, tape, credit, answers, present, width = risk_bounds.population()
    mass = np.zeros((len(answers), 3))
    for i in np.flatnonzero(present & (width > 1)):
        row = tape[layout.scores[i] : layout.scores[i + 1]]
        k = answers[i] - bank.off[bank.group[i]]
        require(0 <= k < len(row) and np.isfinite(row).all(), "unknown competition")
        values = np.exp(row.astype(float) - row.max())
        t, values[k] = values[k], 0.0
        j = int(values.argmax())
        x, values[j] = values[j], 0.0
        if values.max() < x:
            mass[i] = t, x, values.sum()
    unique = mass[:, 1] > 0
    print(
        "singletons",
        int((present & (width == 1)).sum()),
        "tied",
        int((present & (width > 1) & ~unique).sum()),
    )
    return (*mass[unique].T, width[unique], credit[unique])


def run():
    t, x, r, width, credit = catalogue()
    full, bounds = intervals(t, x, r, width - 1)
    for name, keep in (
        ("all", width > 0),
        ("wide", width >= 10000),
        ("wide_paid", (width >= 10000) & (credit > 0)),
        ("small", width < 2048),
    ):
        means = bounds[:, keep].mean(1)
        print(name, keep.sum(), "mean_full", float(full[keep].mean()))
        for period, values in (
            ("first", means[:, 0]),
            ("mean", means.mean(1)),
            ("last", means[:, -1]),
        ):
            print(period, (values[:2] / full[keep].mean()).tolist(), values[2:].tolist())


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
