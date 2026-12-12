"""Independently check six-term arithmetic and isolate its effect on leader sets."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from casmi.usage import Scope, process
from scripts.v34 import slate_inputs, slate_prior
from scripts.v35 import common_calibration as cal
from scripts.v35 import common_calibration_archive as archive
from scripts.v35 import common_calibration_issue as issue
from scripts.v35.common_calibration import checked, digest, require

PINS = {
    "v8": "76c9aa928b9a4fa8fe55db68719e47138165d44f16ba74bb23a5f22c5da558fc",
    "v10_48": "94985801243157d433405b086eba663909fa3984ef5a2d84dad9d6487912c638",
}


def audit(owner, writer, single, x, table, theta, regime, published):
    start = np.r_[0, 1 + np.flatnonzero(np.diff(owner))]
    slopes = theta[np.arange(len(start)), regime]
    require((slopes > 0).all(), "non-positive coefficient would change order")
    anchor = x * slopes[owner]

    def terms(col):
        observed = table[:, col]
        diff = np.nan_to_num(observed - table[:, 0], nan=0.0)
        return np.minimum(20, np.maximum(-20, diff)) * theta[owner, col + 2]

    aux = [terms(j) for j in (1, 2, 3)]
    delta = abs(sum(aux, start=anchor) - published)
    require(delta.max() < 1e-10, "auxiliary or E projection changed")

    def winner(y):
        return y == np.maximum.reduceat(y, start)[owner]

    def share(top):
        positive = np.add.reduceat((writer & top).astype(int), start)
        return positive / np.add.reduceat(top.astype(int), start)

    old = winner(x)
    require(np.array_equal(old, winner(anchor)), "positive scalar changed winner")
    current = winner(published)
    changed = np.logical_or.reduceat(current != old, start)
    require(not changed[single].any(), "one-scan order changed")
    before, after = share(old), share(current)
    movement = after - before
    amount = np.empty(8)
    amount[0] = before.sum()
    amount[7] = after.sum()
    for mask in range(1, 7):
        score = sum((a for j, a in enumerate(aux) if mask & (1 << j)), start=anchor)
        amount[mask] = share(winner(score)).sum()
    effects = np.zeros(3)
    for order in itertools.permutations(range(3)):
        mask = 0
        for j in order:
            larger = mask | (1 << j)
            effects[j] += (amount[larger] - amount[mask]) / 6
            mask = larger
    np.testing.assert_allclose(effects.sum(), movement.sum(), rtol=0, atol=1e-10)
    return dict(
        max_abs=float(delta.max()),
        owners=len(start),
        single=int(single.sum()),
        changed=int(changed.sum()),
        writer_before=float(before.sum()),
        writer_after=float(after.sum()),
        writer_net=float(movement.sum()),
        gained=float(np.maximum(movement, 0).sum()),
        lost=float(-np.minimum(movement, 0).sum()),
        effects=dict(zip(cal.TERMS[3:], effects.tolist(), strict=True)),
    )


def verify():
    meta = json.loads(checked(archive.ARCHIVE, issue.OPERATOR).read_bytes())
    panel = json.loads(checked(slate_inputs.ROOT / "receipt.json", cal.PROJECTION).read_bytes())
    owner = issue._array(slate_inputs.ROOT, panel, "owner")
    single = np.bincount(issue._array(slate_inputs.ROOT, panel, "scan_owner")) == 1
    prior = slate_prior.receipt(archive.ARCHIVED)
    require(panel["slots"] == prior["slots"] == cal.SLOTS, "different roster")
    with np.load(checked(slate_prior.ROOT / "prior.npz", prior["predictions"]), allow_pickle=False) as d:
        writer = d["channel"] == 2
    theta = np.asarray(meta["recovered"])[np.asarray(meta["fold"])]
    control = np.broadcast_to(cal.all_data(archive.FULL), theta.shape)
    result = {}
    for arm, sha in PINS.items():
        receipt = json.loads(checked(cal.ROOT / arm / "receipt.json", sha).read_bytes())
        values = issue.load(sha, arm, engineering=True)
        table = issue.summaries(arm, receipt["forward"], panel, np.asarray(meta["mh"]))
        result[arm] = {
            k: audit(
                owner, writer, single, values["log_L_E"], table, coef, np.asarray(meta["regime"]), values[k]
            )
            for k, coef in (("ll_E", theta), ("full_ll_E", control))
        }
    return result


if __name__ == "__main__":
    with Scope() as scope:
        read = verify()
    report = dict(arms=read, pins=PINS, source=digest(Path(__file__)), usage=process(), scope=scope.report())
    path = cal.ROOT / "verification.json"
    with path.open("x") as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
    print(digest(path), report["usage"], read)
