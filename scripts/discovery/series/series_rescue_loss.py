"""Postgrade support diagnostic. Emits no identities or per-case choices."""

from collections import Counter

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import series_grade as grade
from scripts.discovery import series_rescue as issue
from scripts.discovery import series_rescue_grade as judge

io, ROOT = grade.io, grade.ROOT
PIN = "e01c3feec60ead9416fbf3880eeb08c388c85a5bf9baf77f87fca1e7f9ed9849"


def run(scope):
    checked(ROOT / "rescue_grade.json", PIN)
    x, prices, _ = grade.load()
    old, _, _ = issue.incumbent()
    _, (_, _, owner, centers, _) = grade.products.issue.precursors()
    mass = issue.masses(x.raw, x.off)
    skeleton = grade.export.skeletons(x.raw, x.off)
    offset = 0
    results = {}
    for role in io.ROLES:
        family, truth, known, _, target = grade.labels.receivers(role)
        z, masks = judge.baseline(role, truth, family)
        table = x.idx[0, offset : offset + len(truth)]
        match = (table >= 0) & ((skeleton[table] == 0) | (skeleton[table] == target[:, None]))
        ids, back = np.unique(table[match], return_inverse=True)
        texts = grade.export.literals(x.raw, x.off, ids, grant())
        keys = chem.metric_keys([s or None for s in texts], workers=grant())
        hit = np.zeros_like(match)
        hit[match] = keys[back.ravel()] == truth[np.nonzero(match)[0]]
        gate = masks["C3_np" if role == "history" else "unindexed"]
        tally = Counter()
        for j in np.flatnonzero(gate & hit.any(1)):
            row = offset + j
            valid = table[j] >= 0
            idx, first, count = np.unique(table[j, valid], return_index=True, return_counts=True)
            order = np.lexsort((-prices[0, row, first], -count))
            correct = np.flatnonzero(hit[j, first[order]])[0]
            actual = mass[idx[order[correct]]]
            display = old[row]
            close = np.abs(display - actual) <= 1.0e-5
            channel = centers[owner == row]
            error = np.min(np.abs(actual - channel) / np.maximum(0.0005, 1.0e-6 * channel))
            other = np.min(np.abs(display[:, None] - channel) / np.maximum(0.0005, 1.0e-6 * channel))
            rank = np.min(np.abs(mass[idx[order], None] - display), axis=1) > 1.0e-5
            tally.update(
                dict(
                    found=1,
                    unknown=int(known[j] < 0),
                    paid=int(z[j] > 0),
                    leader_mass=int(close[0]),
                    shown_mass=int(close.any()),
                    within_2=int(error <= 2),
                    outside_gate=int(other <= 8),
                    top3=int(correct < 3),
                    new_mass_top3=int(not close.any() and rank[:correct].sum() < 3),
                    unpaid_no_mass=int(z[j] == 0 and not close.any()),
                    unpaid_new_mass_top3=int(z[j] == 0 and not close.any() and rank[:correct].sum() < 3),
                )
            )
        io.require(tally["found"] == (79 if role == "history" else 10), "wrong contacts")
        results[role] = dict(tally)
        print(role, dict(tally), flush=True)
        offset += len(truth)
    io.publish(
        ROOT / "rescue_loss.json",
        scope,
        program=io.digest(__file__),
        receipt=PIN,
        counts=results,
        oracle=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
