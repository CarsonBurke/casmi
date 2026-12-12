"""Measure ranking changes caused by a repeated issue of the same model state."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import yield_counts, yield_reader_issue
from scripts.discovery.refit_model_data import require

PINS = {
    "receiver": "b6340c2e62b71a157b0146e04f7e12ad0ad8b4f20e1c2c5854b49a16afb0d3c4",
    "historical": "9532aa8cff09b3fe786fe416165f82c6730bf02a213be17d613430a22bcc8711",
}


def positions(a, b, target, lexical=None):
    """Track all ordering changes, the paid prefix and all target-pair reversals."""
    valid = np.isfinite(a)
    n, width = a.shape
    require(
        a.shape == b.shape
        and np.array_equal(valid, np.isfinite(b))
        and valid.any(1).all()
        and np.isneginf(a[~valid]).all()
        and np.isneginf(b[~valid]).all()
        and np.all((target >= 0) & (target <= width)),
        "wrong ranking positions",
    )
    tie = np.broadcast_to(np.arange(width), valid.shape) if lexical is None else lexical
    require(tie.shape == valid.shape, "misaligned tie rule")
    x, y = (np.lexsort((tie, -z), axis=1) for z in (a, b))
    row = np.arange(n)
    moved = x != y
    eligible = target < width
    best = np.where(eligible, target, 0)
    truth = row[eligible]
    obs = target[eligible]
    require(valid[truth, obs].all(), "answer in padding")
    changes = (
        np.sign(a[truth, obs, None] - a[eligible]) != np.sign(b[truth, obs, None] - b[eligible])
    ) & valid[eligible]
    old, new = (np.argmax(z == best[:, None], axis=1) for z in (x, y))
    top = min(25, width)
    order_x, order_y = np.empty_like(x), np.empty_like(y)
    order_x[row[:, None], x] = np.arange(width)
    order_y[row[:, None], y] = np.arange(width)
    shift = np.abs(order_x - order_y)
    replaced = np.sum((order_x < top) & (order_y >= top), axis=1)
    difference = a[valid].astype(float) - b[valid]
    return dict(
        owners=n,
        candidates=len(difference),
        changed=int((difference != 0).sum()),
        maximum=float(np.abs(difference).max()),
        rms=float(np.sqrt(np.square(difference).mean())),
        above_0_0001=int((np.abs(difference) > 1e-4).sum()),
        above_0_001=int((np.abs(difference) > 1e-3).sum()),
        ordered_changes=int(moved.any(1).sum()),
        changed_positions=int(moved.sum()),
        displacement=int(shift.max()),
        first_changes=int(moved[:, 0].sum()),
        top25_orders=int(moved[:, :top].any(1).sum()),
        top25_positions=int(moved[:, :top].sum()),
        top25_sets=int((replaced != 0).sum()),
        top25_replacements=int(replaced.sum()),
        changed_truth_pairs=int(changes.sum()),
        changed_truth_owners=int(changes.any(1).sum()),
        changed_truth_rank=int(((old != new) & eligible).sum()),
    )


def run(role):
    ref = grade.context.reference(role)
    doc, prior = audit.reopen(audit.path_reader_issue, role, yield_counts.SOURCE[role], ref)
    _, current = audit.reopen(yield_reader_issue, role, PINS[role], ref)
    require(doc["fit"] == yield_reader_issue.PARENT, "wrong control fit")
    keys = ("independent", "independent_joint")
    lexical = None
    if role == "historical":
        h = grade.live.inputs.load(ref["menu"])
        lexical = h.keys[h.selected()]
    frames = [
        (origin, tape, tape.arms.index(label))
        for label in keys
        for origin, tape in (("old_" + label, prior), ("new_" + label, current))
    ]
    repeated = SimpleNamespace(
        arms=tuple(k for k, _, _ in frames),
        logits=np.stack([t.logits[i] for _, t, i in frames]),
        miss=np.stack([t.miss[i] for _, t, i in frames]),
    )
    population = grade.population(role, repeated, ref)
    m = population.metrics
    result = {}
    for i, key in enumerate(keys):
        a, b = 2 * i, 2 * i + 1
        change = positions(repeated.logits[a], repeated.logits[b], population.target, lexical)
        affected = (m.rank[:, a] != m.rank[:, b]).any(1)
        require(
            change["first_changes"] == int((m.first[:, a] != m.first[:, b]).sum()),
            "different first decision",
        )
        risk = m.risk[:, b] - m.risk[:, a]
        change.update(
            changed_credit=int(affected.sum()),
            nll_delta=float(risk[:, 0].mean()),
            nll_max=float(np.abs(risk[:, 0]).max()),
            rr_delta=float(population.weight @ (m.rank[:, b, 0] - m.rank[:, a, 0])),
        )
        result[key] = change
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
