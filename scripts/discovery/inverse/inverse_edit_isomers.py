"""Separate productive edit selection and within-edit donor isomer selection."""

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import inverse_edit_grade as g
from scripts.discovery import inverse_edit_issue as issue
from scripts.discovery.refit_model_data import digest, require

ARMS = ("identity", "transport", "phase", "temperature", "calibrated")
PAIRS = (g.PRIMARY, ("transport", "identity"), ("transport", "phase"))
METRICS = ("formula", "shift", "donor", "fixed_shift_nll", "fixed_shift_rr")


def groups(owner, target, shift, positive):
    """Return rows of each productive event with physical address order as its tie break."""
    order = np.lexsort((shift, target, owner))
    cuts = np.r_[
        True, (np.diff(owner[order]) != 0) | (np.diff(target[order]) != 0) | (np.diff(shift[order]) != 0)
    ]
    group = np.cumsum(cuts) - 1
    live = np.logical_or.reduceat(positive[order], np.flatnonzero(cuts))
    selected = order[live[group]]
    mask = np.zeros(len(owner), bool)
    mask[selected] = True
    first = np.flatnonzero(cuts[live[group]])
    key = owner[selected[first]]
    count = np.diff(np.r_[first, len(selected)])
    rival = count > np.add.reduceat(positive[selected].astype(int), first)
    return mask, selected, np.repeat(np.arange(len(count)), count), key, count, rival


def metrics(z, owner, positive, layout, full):
    mask, selected, group, key, count, _ = layout
    n = len(full)
    successful = g._mass(z, owner, positive, n)
    offered = g._mass(z, owner, mask, n)
    isomer = offered - successful
    remaining = full[:, 5] - isomer
    require(
        np.minimum(isomer, remaining).min() > -1e-8
        and np.allclose(full[:, 4] + isomer + remaining, full[:, 3]),
        "inconsistent set decomposition",
    )
    score = z[selected]
    hit = positive[selected]
    all_rows = np.ones(len(score), bool)
    nll = g._mass(score, group, all_rows, len(count)) - g._mass(score, group, hit, len(count))
    rank = g.rank(group, score, all_rows, hit, len(count))
    den = np.bincount(key, minlength=n)
    require(np.all(den > 0) and np.all(rank > 0), "unassigned positive shift")
    return np.column_stack(
        (full[:, 4], remaining, isomer, np.bincount(key, nll) / den, np.bincount(key, 1.0 / rank) / den)
    )


def run(pin):
    grade = g.read_receipt(g.ROOT / "grade.json", pin)
    raw_pin = grade["binding"]["treatment"]
    require(grade["binding"] == g.contract(raw_pin, issue), "different source")
    raw, _ = issue.load(raw_pin)
    h, _, active = g.layout()
    g.attached(h, raw)
    lock = g.read_receipt(g.ROOT / "lock.json", grade["lock"])
    require(
        lock["binding"] == grade["binding"] and lock["eligible"] == g.io.sha(active.row),
        "different calibration",
    )
    held = np.load(g.checked(g.ROOT / "held.npy", lock["files"]["held.npy"]), mmap_mode="r")
    with np.load(g.checked(g.ROOT / "values.npz", grade["values"])) as z:
        values = z["values"]
    _, truth = g.donors.load(g.mix.fit.labels.LABEL)
    _, y = g.mix.fit.labels.load(g.judge.TARGETS)
    labels = truth["labels"]
    axis, covered, use = g.compact(active, labels[active.row])
    row = axis.row
    positive = labels[row]
    layout = groups(axis.owner, h["target"][row], h["shift"][row], positive)
    _, _, _, key, count, rival = layout
    outcomes = []
    for name in ARMS:
        z = (
            raw[name][row] + h["evidence"][row, 1]
            if name in raw
            else held[use, g.ARMS.index(name) - len(g.RAW)]
        )
        outcomes.append(
            metrics(z.astype(float), axis.owner, positive, layout, values[covered, g.ARMS.index(name)])
        )
    table = np.stack(outcomes, axis=1)
    reports = {}
    for name, panel in g.populations(h, y).items():
        keep = panel[covered]
        group = keep[key]
        reports[name] = dict(
            owners=int(keep.sum()),
            groups=int(group.sum()),
            single=int((count[group] == 1).sum()),
            rival=int(rival[group].sum()),
            with_rival=len(np.unique(key[group & rival])),
            means=table[keep].mean(0).tolist(),
            effects=g.comparisons(ARMS, PAIRS, y["family"][covered[keep]], table[keep]),
        )
    return dict(grade=pin, source=digest(__file__), arms=ARMS, pairs=PAIRS, metrics=METRICS, panels=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grade", required=True)
    with usage.Scope() as scope:
        report = run(parser.parse_args().grade)
    report.update(scope=scope.report(), process=usage.process())
    g.io.stamp(g.ROOT / "isomers.json", report)
    print(report["panels"]["unindexed"])
    print(report["process"], report["scope"])
