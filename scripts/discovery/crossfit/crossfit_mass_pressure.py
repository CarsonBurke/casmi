"""Separate full native log loss into exposure-group placement and within-group ordering."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import catalogue_replay, crossfit_mass_bank, rel_bank
from scripts.discovery import crossfit_mass_grade as grade
from scripts.discovery.refit_model_data import require

CATEGORIES = ("other", "uniform", "prefix_only", "leaders", "measured")
METRICS = ("nll", "group", "within", "slope", *CATEGORIES)


def partition(native, target, table, bank):
    """Map complete physical intervals. Measured outranks leaders, prefix, uniform and other."""
    mark = np.zeros(len(native.bits), np.uint8)
    mark[table.slots[table.maps[:, :-1]]] = 1
    prefix = table.prefix[table.population[table.groups] > 32]
    mark[table.slots[prefix]] = 2
    mark[table.slots[prefix[:, :8]]] = 3
    positives = target[target >= 0]
    require(not mark[positives].any(), "measured slot visible as rival")
    mark[positives] = 4
    result = np.zeros(bank.off[-1], np.uint8)
    lookup = np.searchsorted(native.rep_start, bank.rep_start)
    for g, j in enumerate(lookup):
        if j == len(native.rep_start) or native.rep_start[j] != bank.rep_start[g]:
            continue
        a, b = bank.off[g : g + 2]
        lo, hi = native.off[j : j + 2]
        require(
            b - a == hi - lo and np.array_equal(bank.formula[g], native.formula[j]), "misaligned inventory"
        )
        result[a:b] = mark[lo:hi]
    return result


def row(prices, answer, groups):
    x = prices.astype(np.float64)
    x -= x.max()
    mass = np.exp(x)
    total = mass.sum()
    mass /= total
    by_group = np.bincount(groups, weights=mass, minlength=len(CATEGORIES))
    full = np.log(total) - x[answer]
    group = -np.log(by_group[groups[answer]])
    slope = mass @ x - x[answer]
    return full, group, full - group, slope, *by_group


def run(pin, fit):
    rows, proof, _ = grade.release(pin, fit)
    c = catalogue_replay.prepare(grade.lab.judge.CONTROL)
    require(len(c.answers) == 18038 and (c.answers < 0).sum() == 446, "wrong exposed sample")
    native, _ = rel_bank.open_bank()
    groups = partition(native, rel_bank.answers(native), crossfit_mass_bank.read(proof["bank"]), c.bank)
    owners = np.flatnonzero(c.answers >= 0)
    classes = groups[c.answers[owners]]
    require(not np.any(classes == 4), "training-positive overlap")
    values = np.empty((len(owners), len(grade.ARMS), len(METRICS)))
    for k, prices in enumerate(rows):
        for j, i in enumerate(owners):
            lo, hi = c.layout.scores[i : i + 2]
            a, b = c.layout.starts[i], c.layout.ends[i]
            values[j, k] = row(prices[lo:hi], c.answers[i] - a, groups[a:b])
    require(
        np.isfinite(values).all()
        and np.min(values[:, :, :3]) >= -1.0e-9
        and np.allclose(values[:, :, 4:].sum(2), 1, atol=1e-12, rtol=0),
        "invalid mass or loss",
    )
    delta = values[:, 2:] - values[:, 1:2]
    _, bands = grade.lab.intervals(c.family[owners], delta)
    summary = dict(
        arms=grade.ARMS,
        statistics=METRICS,
        counts=np.bincount(classes, minlength=len(CATEGORIES)).tolist(),
        means=values.mean(0).tolist(),
        effects=delta.mean(0).tolist(),
        simultaneous95=bands.tolist(),
        within_class_means={
            name: values[classes == i, :, :4].mean(0).tolist()
            for i, name in enumerate(CATEGORIES)
            if np.any(classes == i)
        },
    )
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--issue", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(args.issue, args.fit)
    print(usage.process(), scope.report())
