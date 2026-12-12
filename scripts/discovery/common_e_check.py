"""Compare measured raw E likelihood order before and after changing the rival set.

This separate consumer reads existing scores and routes, never an identification
target. Source and outcome distinctions here do not feed the issuer.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi.usage import Scope, process
from scripts.discovery import choice_inputs, choice_observations
from scripts.discovery import common_e as e
from scripts.discovery.common_e import require
from scripts.v34 import slate_inputs
from scripts.v35 import likelihood_proxy as lp


def compare(owner, channel, formula, old, now):
    known, shared = channel != 2, channel == 1
    require(np.all(np.isfinite(old) == known) and np.isfinite(now).all(), "different score support")
    start = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]
    require(
        np.array_equal(owner, np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(owner)])))
        and np.add.reduceat((channel == 0).astype(int), start).min() > 0,
        "incomplete or reordered owners",
    )
    a, b, same = lp.pairs(owner, formula, known, np.where(shared, 0, -1))
    require(
        shared[a].all() and (channel[b] == 0).all() and np.array_equal(owner[a], owner[b]),
        "bad cross-source pair",
    )
    old_margin = old[a] - old[b]
    new_margin = now[a] - now[b]
    valid = old_margin != 0
    credit = (1 + np.sign(old_margin) * np.sign(new_margin)) / 2

    def concordance(mask):
        use = valid & mask
        return {
            "pairs": int(use.sum()),
            "credit": float(credit[use].sum()),
            "rate": float(credit[use].mean()) if use.any() else None,
        }

    def leaders(scores):
        return scores == np.maximum.reduceat(scores, start)[owner]

    prior = leaders(np.where(known, old, -np.inf))
    renewed = leaders(np.where(known, now, -np.inf))
    combined = leaders(now)
    touched = np.logical_or.reduceat(shared & prior, start)
    shared_owner = np.logical_or.reduceat(shared, start)

    def count(mask):
        return np.add.reduceat(mask.astype(int), start)

    def winner(leader):
        successes = count(leader & prior) / count(leader)
        return dict(
            all=float(successes.sum()),
            shared_owners=float(successes[shared_owner].sum()),
            shared_leaders=float(successes[touched].sum()),
            new_writer_only=float((count(leader & ~known) / count(leader)).sum()),
        )

    def center(x):
        mean = np.add.reduceat(np.where(known, x, 0.0), start) / count(known)
        return x - mean[owner]

    err = now - old
    centered = center(now) - center(old)
    return dict(
        owners=len(start),
        supported=int(known.sum()),
        shared=int(shared.sum()),
        owners_with_shared=int(shared_owner.sum()),
        old_shared_leaders=int(touched.sum()),
        all_pairs=concordance(valid),
        same=concordance(same),
        near=concordance(np.abs(old_margin) <= 1),
        recomputed=winner(renewed),
        union=winner(combined),
        hidden_replacement=lp.top(owner, known, np.where(shared, 0, -1), old, now),
        uncentered_mae=float(np.abs(err[known]).mean()),
        centered_mae=float(np.abs(centered[known]).mean()),
        shared_centered_mae=float(np.abs(centered[shared]).mean()),
        bias=float(err[known].mean()),
        shared_bias=float(err[shared].mean()),
    )


def check(arm, pin):
    now = e.load(pin, arm)
    ids, _, _, rows, _ = choice_inputs.inputs()
    require(choice_observations.slot_hash(rows["uid"], rows["mk"]) == e.SLOTS, "changed Direct support")
    d, _ = slate_inputs.load(e.PROJECTION)
    owner = d["owner"]
    require(rows["uid"].equals(ids.gather(owner)), "changed ownership")
    known = rows["score"].is_not_null().to_numpy()
    writer = rows["writer_rank"].is_not_null().to_numpy()
    channel = (~known).astype(int) + writer.astype(int)
    old = rows["log_L_E"].to_numpy()
    require(np.bincount(channel).tolist() == [21125, 3105, 10385], "changed source census")
    report = compare(owner, channel, d["formula_id"], old, now["log_L_E"])
    require(report["old_shared_leaders"] == 332, "changed legacy winner support")
    return dict(receipt=pin, arm=arm, **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=e.ARMS)
    parser.add_argument("pin")
    args = parser.parse_args()
    with Scope() as scope:
        report = check(args.arm, args.pin)
    print(json.dumps(dict(**report, process=process(), scope=scope.report()), allow_nan=False))
