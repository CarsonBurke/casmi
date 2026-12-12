"""Separate the direct Forward anchor shift from the change in learned residual."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi.usage import Scope, process
from scripts.discovery import choice_inputs, choice_observations
from scripts.discovery import common_e as e
from scripts.discovery.common_e import require
from scripts.v34 import slate_inputs
from scripts.v35.likelihood_proxy import pairs


def attribution(owner, channel, formula, old, delta, new):
    known = channel != 2
    require(
        np.array_equal(np.isfinite(old), known) and np.array_equal(np.isfinite(delta), known),
        "unknown historic anchor",
    )
    a, b, same = pairs(owner, formula, known, np.where(channel == 1, 0, -1))
    start = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]
    anchor = old - delta
    margin = old[a] - old[b]
    use = same & (margin != 0)

    def top(x):
        return x == np.maximum.reduceat(x, start)[owner]

    def count(x):
        return np.add.reduceat(x.astype(int), start)

    actual = top(np.where(known, old, -np.inf))
    shared = count(actual & (channel == 1)) > 0
    result = {}
    for label, values in (
        ("new_anchor", new["ll_fwd"] + delta),
        ("new_residual", anchor + new["delta_ll_E"]),
        ("both", new["log_L_E"]),
    ):
        winner = top(np.where(known, values, -np.inf))
        ties = count(winner)
        credit = count(winner & actual) / ties
        diff = values[a] - values[b]
        changed = margin[use] * diff[use]
        result[label] = dict(
            pairs=len(changed),
            reversed=int((changed < 0).sum()),
            tied=int((changed == 0).sum()),
            retained=float(credit.sum()),
            shared=float(credit[shared].sum()),
            tie_owners=int((ties > 1).sum()),
            changed_mae=float(abs(values[known] - old[known]).mean()),
        )
    winner = top(new["log_L_E"])
    original = top(new["ll_fwd"])

    def writer(w):
        return count(w & ~known) / count(w)

    result["union"] = dict(
        tied_owners=int((count(winner) > 1).sum()),
        tied_forward=int((count(original) > 1).sum()),
        writer_before=float(writer(original).sum()),
        writer_after=float(writer(winner).sum()),
        newly_writer=float((writer(winner) * (1 - writer(original))).sum()),
        lost_writer=float((writer(original) * (1 - writer(winner))).sum()),
        writer_delta_avg=float(new["delta_ll_E"][~known].mean()),
        shared_delta_avg=float(new["delta_ll_E"][channel == 1].mean()),
        exclusive_delta_avg=float(new["delta_ll_E"][channel == 0].mean()),
    )
    return result


def run(v8, v10):
    from scripts.v35.common_calibration_archive import historical

    ids, _, _, rows, _ = choice_inputs.inputs()
    require(choice_observations.slot_hash(rows["uid"], rows["mk"]) == e.SLOTS, "changed slots")
    d, _ = slate_inputs.load(e.PROJECTION)
    require(rows["uid"].equals(ids.gather(d["owner"])), "changed ownership")
    old, delta = rows["log_L_E"].to_numpy(), rows["delta_ll_E"].to_numpy()
    known = np.isfinite(old)
    channel = (~known).astype(int) + rows["writer_rank"].is_not_null().to_numpy().astype(int)
    archived = historical(rows, known)[:, 0]
    gap = np.abs(archived - (old - delta)[known])
    require(np.isfinite(gap).all(), "invalid archive")
    result = {"anchor_median_p99_max": np.quantile(gap, [0.5, 0.99, 1]).tolist()}
    for arm, pin in (("v8", v8), ("v10_48", v10)):
        now = e.load(pin, arm)
        result[arm] = attribution(d["owner"], channel, d["formula_id"], old, delta, now)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v8")
    parser.add_argument("v10")
    args = parser.parse_args()
    with Scope() as scope:
        result = run(args.v8, args.v10)
    print(json.dumps(dict(**result, usage=process(), scope=scope.report()), allow_nan=False))
