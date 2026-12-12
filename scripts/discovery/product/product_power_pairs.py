"""Contrast recovery of the shared acquisition and discrimination among fixed rivals.

Previously exposed grades and aggregate support counts are mandatory inputs.
Never replay on a new population, and emit no individual decisions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from casmi.inverse import product_power
from scripts.discovery import observed_product_power_grade as observed
from scripts.discovery import product_power_issue as trial
from scripts.discovery import product_power_opportunity as census
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_product_power_pairs_20261212")
CONTROL = {
    "receiver": "643438abb5381b08b052689308c73c5bc71db48b45e3acb58ebfb17e16d6e3bc",
    "history": "e81445b09bfaba6969a916f7e3509c2466710e19d2ac1a856fa8ba1beed70b31",
    "prospective": "a99ba2150f0588828f0f419cae1229dc8111e8a30d82899fc041a4b88e43b385",
}
SUPPORT = {
    "receiver": "9cb860ff9cbdb0f010eda48f899b4a5456959660005297c295279e59c64e1d3f",
    "history": "92db63c0a88e2d050715d3c390dacbcb5bc7fa7f99141d4d46bd1b8054667d7a",
    "prospective": "076a06d2af2ee1c896b5b4da0e7be1a3b7156122463381cb69fc9e2aae569fee",
}


def released(role):
    require(role in CONTROL, "unauthorized role")
    if role == "receiver":
        from scripts.discovery import event_grade

        path = event_grade.ROOT / "product_power" / role / "grade.json"
    else:
        run = observed.event.trial(observed.TRIAL)
        path = run.root / f"{role}_grade.json"
    baseline = census.ROOT / f"{role}.json"
    require(
        data.digest(path) == CONTROL[role] and data.digest(baseline) == SUPPORT[role],
        "unrecognized development release",
    )
    receipt = json.loads(path.read_bytes())
    require(receipt["allow_promotion"] is False and receipt["role"] == role, "unauthorized grade")
    previous = json.loads(baseline.read_bytes())
    if role == "receiver":
        tape = trial.load(receipt["issue"], receipt["fit"], role)
        prices = {k: tape.logits[tape.arms.index(k + "_joint")] for k in trial.MODELS}
        query = census.supplied()
    else:
        effects, _ = observed.direct.load(run, receipt["fit"], receipt["pin"])
        query = census.raw(role)
        prices = {
            k: query.prices["seed"] + z
            for k, z in zip(observed.event.arms(run), effects[role]["products"], strict=True)
        }
    require(query.pin == previous["pin"], "unexpected previous census")
    return query, prices, previous["by_seed"]


def edges(offsets, hits, slots, columns, *, two=False):
    """Deduplicate peak support, separating two-tree cuts from ring arcs."""
    flat = slots.ravel()
    start = offsets[flat].astype(np.int64)
    lengths = offsets[flat + 1] - start
    q = np.repeat(np.arange(len(flat)), lengths)
    index = start[q] + np.arange(len(q)) - (lengths.cumsum() - lengths)[q]
    record = hits[index]
    kind = (record[:, 1] >> 6) if two else np.zeros(len(index), np.uint8)
    out = np.zeros((len(flat), 2 if two else 1, columns), bool)
    out[q, kind, record[:, 0]] = True
    return out.reshape(*slots.shape, -1, columns)


def rotation(values):
    """Quantify mass actually displaced. Distinguish swapping equal powers from motion."""
    amount = []
    for start in range(0, len(values), 256):
        x = torch.from_numpy(np.ascontiguousarray(values[start : start + 256]))
        state = product_power.Allocation(x, x[:, 0, 9], controls=True)
        delta = (state.observed - state.rotated).abs()
        total = state.observed.sum(1)
        eligible = (state.observed * (delta > 0)).sum(1)
        amount.append(torch.stack((total, eligible, delta.sum(1) / 2), 1).numpy())
    return np.vstack(amount).astype(float)


def describe(changes):
    """Widen before taking each difference and report near-ties separately."""
    margin = changes[:, 0] - changes[:, 1]
    good = margin > 1e-4
    bad = margin < -1e-4
    ties = ~(good | bad)
    return dict(
        truth=float(changes[:, 0].mean()),
        rival=float(changes[:, 1].mean()),
        margin=float(margin.mean()),
        median=float(np.median(margin)),
        abs_margin=float(np.abs(margin).mean()),
        win=int(good.sum()),
        tie=int(ties.sum()),
        loss=int(bad.sum()),
        accuracy=float(good.mean() + ties.mean() / 2),
    )


def summary(prices, ids, movement):
    z = {k: v[ids] for k, v in prices.items()}
    total, moved, tv = movement[ids].sum(0)
    answer = z["assisted"] - z["deleted"]
    null = z["rotated"] - z["deleted"]
    change = z["assisted"] - z["rotated"]
    require(np.allclose(answer - null, change, rtol=0, atol=1e-10), "inconsistent allocation")
    return dict(
        n=int(ids.sum()),
        mass=float(total),
        moved=float(moved),
        distance=float(tv),
        actual=describe(answer),
        rotated=describe(null),
        centered=describe(z["centered"] - z["deleted"]),
        difference=describe(change),
        margins={k: describe(v) for k, v in z.items()},
    )


def analyze(query, prices, proof):
    k = query.groups.shape[1]
    hit = query.target < k
    target = np.where(hit, query.target, 0)
    own = query.groups[np.arange(len(hit)), target]
    alt = (query.groups == own[:, None]) & (np.arange(k) != target[:, None]) & hit[:, None]
    q = np.flatnonzero(alt.any(1))
    a = target[q]
    b = np.where(alt[q], query.prices["seed"][q], -np.inf).argmax(1)
    slots = np.column_stack((query.original[q, a], query.original[q, b]))
    rows = slots // query.physical.index.shape[1]
    require(
        len(q) == proof["rivals"]
        and hit.sum() == proof["offered"]
        and (slots >= 0).all()
        and np.array_equal(rows[:, 0], rows[:, 1]),
        "different comparison",
    )
    values = query.physical.values[rows[:, 0]]
    movement = rotation(values)
    acquisition = census.Acquisition(values)
    p = values.shape[1]
    one = edges(query.physical.hit_off, query.physical.hits, slots, p)
    second = edges(query.secondary.off, query.secondary.hits, slots, p, two=True)
    typed = np.concatenate((one, second), 2) & acquisition.product[:, None, None, :]
    shared = typed[:, 0] & typed[:, 1]
    primary = acquisition.summary(shared[:, 0])["owners2"]
    both = acquisition.summary(shared.any(1))["owners2"]
    equal = primary & (typed[:, 0, 0] == typed[:, 1, 0]).all(1)
    same = both & (typed[:, 0] == typed[:, 1]).all((1, 2))
    counts = typed.any(2).sum(2)
    z = {
        k: np.column_stack((v[q, a], v[q, b])).astype(float)
        for k, v in dict(prices, seed=query.prices["seed"], original=query.prices["cross"]).items()
    }
    require(all(np.isfinite(v).all() for v in z.values()), "nonfinite decisions")
    delta = z["cross"] - z["original"]
    root = dict(maximum=float(abs(delta).max()), rms=float(np.sqrt(np.mean(delta**2))))
    masks = dict(all=np.ones(len(q), bool), **{k: v[q] for k, v in query.strata.items()})
    for label, ids in masks.items():
        require(
            ids.sum() == proof["strata"][label]["pairs"]
            and (ids & equal).sum() == proof["strata"][label]["one"]["same2"]["pairs"],
            "changed support controls",
        )
        selections = dict(
            pairs=ids,
            equal_one=ids & equal,
            equal_typed=ids & same,
            changed_typed=ids & both & ~same,
            more=ids & (counts[:, 0] > counts[:, 1]),
            less=ids & (counts[:, 0] < counts[:, 1]),
            same_counts=ids & (counts[:, 0] == counts[:, 1]),
            equal_moved=ids & same & (movement[:, 2] > 0),
        )
        root[label] = {name: summary(z, mask, movement) for name, mask in selections.items() if mask.any()}
    return root


def run(role):
    return dict(
        role=role,
        code=data.digest(__file__),
        grade=CONTROL[role],
        support=SUPPORT[role],
        allow_promotion=False,
        result=analyze(*released(role)),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=tuple(CONTROL))
    args = cli.parse_args()
    with usage.Scope() as scope:
        doc = run(args.role)
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{args.role}.json"
    with path.open("x") as target:
        json.dump(doc, target, allow_nan=False)
    print(path, data.digest(path), path.stat().st_size, usage.process(), scope.report())
