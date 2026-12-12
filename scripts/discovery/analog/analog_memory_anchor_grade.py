"""Contrast reference-free coverage against reference-conditioned support on the same menu."""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    analog_memory_anchors as candidate,
)
from scripts.discovery import (
    analog_memory_anchors_release as inputs,
)
from scripts.discovery import (
    analog_memory_balance as old,
)
from scripts.discovery import (
    analog_memory_grade,
    cleavage_issue,
    rel_reader_grade,
    round_grade,
)
from scripts.discovery import (
    analog_memory_historical as archive,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = candidate.ROOT
CLEAVAGE = "754b5f67d19ad0f6f0d4a1b7f58b0d47dc45c0914822047177c8c24b65e002ca"
FEATS = tuple(k.removeprefix("anchor_") for k in candidate.kernel.NAMES)
PARENTS = ("power", "reliable")
ADDITIONS = ("shared_peak", "inventory", "vote", "localized", "displaced", "specific")
CODES = (*FEATS, *ADDITIONS[:-1])
TABLES = {**{x: (x,) for x in FEATS}, **{f"{x}_{y}": (x, y) for x in PARENTS for y in ADDITIONS}}
OLD = (
    "structure",
    "shared_peak",
    "inventory",
    "vote",
    "localized",
    "ratio_inventory",
    "ratio_shared_peak",
    "ratio_vote",
    "ratio_localized",
)
CONTRASTS = (
    ("power", "structure"),
    ("power", "shared_peak"),
    ("count", "power"),
    ("sqrt", "power"),
    ("reliable", "sqrt"),
    ("specific", "sqrt"),
    ("distinct", "reliable"),
    *((f"ratio_{x}", "structure") for x in FEATS),
    ("ratio_power", "ratio_inventory"),
    ("ratio_power", "ratio_shared_peak"),
    ("ratio_reliable", "ratio_power"),
    ("ratio_power_inventory", "ratio_inventory"),
    *((f"ratio_{x}_{y}", f"ratio_{x}") for x in PARENTS for y in ADDITIONS),
    *((f"ratio_{x}_inventory", f"ratio_{x}_displaced") for x in PARENTS),
)


def binding():
    return dict(
        schema="casmi.discovery.anchor-assay.v1",
        projection=[inputs.FIT, inputs.RECEIVER],
        reference=analog_memory_grade.PIN,
        raw=archive.FIT,
        paired=CLEAVAGE,
        producer=data.digest(__file__),
        source=data.digest(candidate.__file__),
        bins=old.BINS.tolist(),
        mass=old.MASS,
        comparisons=[list(v) for v in CONTRASTS],
        promotion=False,
    )


def extend(pack, role):
    features = candidate.load(role)
    require(
        features.menu == pack.menu.sha256 and np.array_equal(features.owners, pack.menu.owners),
        "different support",
    )
    for j, name in enumerate(FEATS):
        require(name not in pack.features, "ambiguous candidate term")
        pack.features[name] = features.values[:, :, j]
    return pack


def counts():
    train = extend(old.inputs("fit"), "fit")
    labels = old.TARGET.read_bytes()
    require(hashlib.sha256(labels).hexdigest() == old.TARGET_SHA, "changed FIT labels")
    answer = np.frombuffer(labels, np.uint8)
    valid = train.menu.valid
    keep = np.flatnonzero(answer < valid.shape[1])
    require(len(keep) == 64325 and valid[keep, answer[keep]].all(), "changed FIT support")
    ledger = {k: np.zeros((2, (len(old.BINS) + 1) ** len(v))) for k, v in TABLES.items()}
    for start in range(0, len(keep), 2048):
        rows = keep[start : start + 2048]
        prior = old.prior(train.menu.scores[rows], valid[rows])
        codes = {k: old.code(train.features[k][rows], prior) for k in CODES}
        for k, terms in TABLES.items():
            labels, n = old.cells(codes, terms)
            actual = labels[np.arange(len(rows)), answer[rows]]
            ledger[k][0] += np.bincount(actual, minlength=n)
            ledger[k][1] += np.bincount(labels.ravel(), weights=prior.ravel(), minlength=n)
    require(
        all(np.allclose(x.sum(1), len(keep), atol=1e-7, rtol=0) for x in ledger.values()),
        "lost decision mass",
    )
    return {k: v.tolist() for k, v in ledger.items()}


def release(ledger):
    pack, old_prices = old.load(analog_memory_grade.PIN)
    pack = extend(pack, "receiver")
    prices = {k: old_prices[k] for k in OLD}
    del old_prices
    valid = pack.menu.valid
    prior = old.prior(pack.menu.scores, valid)
    for k in FEATS:
        prices[k] = np.where(valid, pack.features[k], -np.inf)
    codes = {k: old.code(pack.features[k], prior) for k in CODES}
    for k, terms in TABLES.items():
        labels, n = old.cells(codes, terms)
        actual, expected = np.asarray(ledger[k])
        require(len(actual) == len(expected) == n, "wrong table")
        ratio = np.log((actual + old.MASS) / (expected + old.MASS)).astype(np.float32)
        prices["ratio_" + k] = prices["structure"] + ratio[labels]
    tape = cleavage_issue.load(CLEAVAGE, archive.FIT, "receiver")
    require(tape.menu == pack.menu.sha256, "other paired support")
    for family in ("paired", "paired_joint"):
        prices[family] = tape.logits[tape.arms.index(family)]
    require(
        all(np.array_equal(np.isfinite(x), valid) and np.isneginf(x[~valid]).all() for x in prices.values()),
        "different scored support",
    )
    return pack, prices


def freeze(scope):
    proof = binding()
    ledger = counts()
    _, arm = release(ledger)
    payload = dict(
        header=proof,
        ledger=ledger,
        prices={k: data.sha(x) for k, x in arm.items()},
        scope=scope.report(),
        process=usage.process(),
    )
    require(binding() == proof, "changed source")
    dest = ROOT / "frozen.json"
    with dest.open("x") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Sealed", data.digest(dest), len(arm))


def intervals(family, delta):
    point, joint = round_grade.intervals(family, delta)
    mean = delta.mean(0)
    return [
        dict(avg=mean[i].tolist(), point=point[i].tolist(), simultaneous=joint[i].tolist())
        for i in range(len(mean))
    ]


def grade(pin):
    from scripts.discovery import rel_issue_grade

    raw = (ROOT / "frozen.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed anchor ledger")
    proof = json.loads(raw)
    require(proof["header"] == binding(), "other assay protocol")
    pack, arm = release(proof["ledger"])
    require({k: data.sha(v) for k, v in arm.items()} == proof["prices"], "price identity failed")
    y = rel_issue_grade.attach(pack.menu)
    target = y.target
    family = y.family
    keep = np.flatnonzero(target < pack.menu.sid.shape[1])
    require(len(keep) == 16850 and (~y.indexed).sum() == 446, "missing receiver owner")
    credit = {k: rel_reader_grade.positions(v, target)[0] for k, v in arm.items()}
    diff = np.stack([credit[a] - credit[b] for a, b in CONTRASTS], axis=1)
    paired = dict(zip((f"{a} - {b}" for a, b in CONTRASTS), intervals(family, diff), strict=True))
    gradients = {}
    for name in ("structure", "paired", "paired_joint"):
        p = old.prior(arm[name], pack.menu.valid)
        updates = []
        for k in CODES:
            vals = pack.features[k]
            updates.append(vals[keep, target[keep]] - np.einsum("ij,ij->i", p, vals)[keep])
        deltas = np.stack(updates, axis=1)[:, :, None]
        gradients[name] = dict(zip(CODES, intervals(family[keep], deltas), strict=True))
    result = dict(
        seal=pin,
        labels=y.sha256,
        positions=len(target),
        retained=len(keep),
        metrics=["rr25", "first", "paid"],
        means={k: v.mean(0).tolist() for k, v in credit.items()},
        compare=paired,
        gradients=gradients,
        promotion=False,
    )
    path = ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Grade", data.digest(path))
    for k, v in result["means"].items():
        print(k, round(v[0], 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        if args.grade:
            grade(args.grade)
        else:
            freeze(scope)
    print(usage.process(), scope.report())
