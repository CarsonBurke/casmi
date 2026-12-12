"""Judge-only exact limits for movement of the retained Direct score slots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.metric import expected_rr, place
from casmi.usage import Scope, process
from scripts.v34 import slate_inputs as grid

PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
ANCESTRY = "c9e8e16464c1b034bda0245e38ad2f77bb7847e15a6a9bb0455f37dc7dc01c6b"


def rr_slots(start, score):
    """All possible truth placements. The multiset of scores is invariant to any permutation."""
    if not np.isfinite(score).all() or start[0] != 0 or not (np.diff(np.r_[start, len(score)]) > 0).all():
        raise ValueError("invalid Direct geometry")
    out = np.empty(len(score), np.float64)
    for left, right in zip(start, np.r_[start[1:], len(score)], strict=True):
        s = score[left:right]
        above, tied = place(s, s[:, None])
        out[left:right] = expected_rr(above.sum(axis=1), tied.sum(axis=1) - 1)
    return out


def limits(start, values, truth, prior, move):
    """Unreachable, excluded and immobile truths never move. Rival exchanges cannot affect those grades."""
    if np.any(np.add.reduceat(truth.astype(int), start) > 1):
        raise ValueError("non-unique metric key")
    active = np.logical_or.reduceat(move & truth, start)
    best = np.maximum.reduceat(np.where(move, values, 0), start)
    worst = np.minimum.reduceat(np.where(move, values, 1), start)
    count = np.add.reduceat(move.astype(int), start)
    average = np.add.reduceat(np.where(move, values, 0), start) / np.maximum(1, count)
    return tuple(np.where(active, v - prior, 0) for v in (best, worst, average))


def measured(gain, loss, random, family, weight, masked):
    if (gain < -1e-12).any() or (loss > 1e-12).any():
        raise ValueError("baseline absent from attainable assignments")
    amount = gain * weight
    groups = np.bincount(family, weights=amount)
    total = groups.sum()
    return dict(
        improvable=int((gain > 1e-12).sum()),
        exposed=int((loss < -1e-12).sum()),
        families=int((groups > 1e-12).sum()),
        effective=float(total**2 / (groups @ groups)) if total > 0 else 0,
        gain=float(total),
        risk=float(-(loss @ weight)),
        random=float(random @ weight),
        masked_gain=float(amount[masked].sum()),
        member_gain=float(amount[~masked].sum()),
        top_ten_share=float(np.sort(groups)[-10:].sum() / total) if total > 0 else 0,
    )


def scopes(d, masks):
    every = np.ones(len(d["start"]), bool)
    yield "all", every, every[d["owner"]]
    for name, resp, fwd in (
        ("strict", "", ""),
        ("skeleton", "_skeleton", ""),
        ("unseen_formula", "", "_formula"),
    ):
        owners = masks["response_owner" + resp] & masks["forward_owner" + fwd]
        eligible = masks["response_endpoint" + resp] & masks["forward_endpoint" + fwd]
        complete = owners & np.logical_and.reduceat(eligible, d["start"])
        yield name + "_owner", owners, every[d["owner"]]
        yield name, owners, eligible
        yield name + "_complete", complete, every[d["owner"]]
        yield name + "_condition", owners & masks["condition_owner"], eligible
        yield name + "_complete_condition", complete & masks["condition_owner"], every[d["owner"]]
        legacy = masks["response_endpoint" + resp + "_legacy"] & masks["forward_endpoint" + fwd + "_legacy"]
        yield name + "_legacy", owners, legacy
        yield (
            name + "_legacy_complete",
            owners & np.logical_and.reduceat(legacy, d["start"]),
            every[d["owner"]],
        )


def compute(d, grade, masks):
    start = d["start"]
    owner = d["owner"]
    prior, truth = grade["prior_rr"], grade["truth"]
    v = rr_slots(start, grade["score"])
    baseline = np.add.reduceat(v * truth, start)
    np.testing.assert_allclose(baseline, prior, rtol=0, atol=1e-12)
    answer = np.maximum.reduceat(np.where(truth, np.arange(len(v)), 0), start)
    formula = d["formula_id"] == d["formula_id"][answer[owner]]
    channel = d["generated"] == d["generated"][answer[owner]]
    policies = dict(free=True, formula=formula, channel=channel, both=formula & channel)
    family = np.unique(grade["family"], return_inverse=True)[1]
    stats = {}
    for scope, held, endpoints in scopes(d, masks):
        rows = {}
        for name, permitted in policies.items():
            move = held[owner] & endpoints & permitted
            bounds = limits(start, v, truth, prior, move)
            rows[name] = measured(*bounds, family, grade["weight"], grade["masked"])
        stats[scope] = dict(owners=int(held.sum()), masked=int((held & grade["masked"]).sum()), effects=rows)
    return stats


def run():
    root = grid.ROOT
    receipt = json.loads(grid.checked(root / "receipt.json", PROJECTION).read_bytes())
    audit = json.loads(grid.checked(root / "ancestry.json", ANCESTRY).read_bytes())
    if audit["projection"] != PROJECTION:
        raise ValueError("different projection")
    with np.load(grid.checked(root / "masks.npz", audit["masks"]), allow_pickle=False) as f:
        masks = dict(f)
    with np.load(grid.checked(root / "judge.npz", receipt["judge"]), allow_pickle=False) as f:
        grade = dict(f)
    d = {}
    for k in ("start", "owner", "formula_id", "generated"):
        file = k + ".npy"
        d[k] = np.load(grid.checked(root / file, receipt["files"][file]), allow_pickle=False)
    report = dict(
        projection=PROJECTION,
        ancestry=ANCESTRY,
        code=grid.sha(Path(__file__)),
        baseline=float(grade["weight"] @ grade["prior_rr"]),
        results=compute(d, grade, masks),
    )
    path = root / "power.json"
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(grid.sha(path), report["baseline"], process())
    for name, value in report["results"].items():
        r = value["effects"]
        print(
            name,
            value["owners"],
            value["masked"],
            r["free"]["improvable"],
            *(round(b["gain"], 6) for b in r.values()),
            *(round(r["free"][k], 6) for k in ("risk", "random", "masked_gain", "effective")),
        )


if __name__ == "__main__":
    with Scope() as usage:
        run()
    print(usage.report())
