"""Count factual versus native expected mass in fixed evidence bins, before opening receiver labels.

The diagnostic prices use a closed-form probability ratio from disjoint FIT
queries. No learned ranker or score-grid choice participates in this assay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    analog_memory,
    analog_memory_issue,
    analog_memory_local,
    analog_memory_local_release,
    analog_memory_release,
    rel_issue,
    rel_issue_release,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = analog_memory_issue.ROOT / "balance"
TARGET = Path("data/tmp/discovery_rel_reader_20261212/fit-targets.u8")
TARGET_SHA = "f300332826a52fdbba0bc84d0399920a45de8f0cae89eed98e08907b2cd39ac8"
RAW = (
    "vote",
    "nearest",
    "best_joint",
    "best_direct",
    "best_shift",
    "both",
    "displaced",
    "shared_peak",
    "inventory",
    "rooted",
    "root_fraction",
    "localized",
    "two_sided",
)
BINS = np.array([-0.18, -0.08, -0.03, -0.01, -0.002, 0.002, 0.01, 0.03, 0.08, 0.18])
MASS = 16
CONTRASTS = {
    **{
        x: (x,)
        for x in (
            "vote",
            "best_joint",
            "displaced",
            "shared_peak",
            "inventory",
            "rooted",
            "root_fraction",
            "localized",
        )
    },
    "paired": ("vote", "root_fraction"),
}
ARMS = ("structure", *RAW, *("ratio_" + k for k in CONTRASTS))


def contract():
    return dict(
        schema="casmi.discovery.analog-balancing.v1",
        role_inputs={
            role: {
                module.__name__: getattr(module, role.upper())
                for module in (rel_issue_release, analog_memory_release, analog_memory_local_release)
            }
            for role in ("fit", "receiver")
        },
        targets=TARGET_SHA,
        arms=list(ARMS),
        bins=BINS.tolist(),
        mass=MASS,
        producer=data.digest(__file__),
        promotion=False,
    )


def inputs(role):
    menu = getattr(rel_issue, "load_" + role)()
    features = {}
    for module in (analog_memory, analog_memory_local):
        for controls in (False, True):
            x = module.load(role, controls=controls)
            require(np.array_equal(x.owners, menu.owners) and x.menu == menu.sha256, "unaligned evidence")
            for i, name in enumerate(x.names):
                key = name.removeprefix("memory_")
                require(key not in features, "duplicated analog column")
                features[key] = x.values[:, :, i]
    require(set(features) >= set(RAW), "missing declared channel")
    return SimpleNamespace(menu=menu, features=features)


def prior(z, valid):
    require(valid.any(axis=1).all() and np.isfinite(z[valid]).all(), "empty or invalid prior")
    price = np.where(valid, z, -np.inf)
    w = np.exp((price - price.max(axis=1, keepdims=True)).astype(np.float64))
    w /= w.sum(axis=1, keepdims=True)
    return w


def code(values, probability):
    center = np.einsum("ij,ij->i", probability, values)
    return np.searchsorted(BINS, values - center[:, None]).astype(np.uint8)


def cells(parts, labels):
    width = len(BINS) + 1
    require(0 < len(labels) <= 2 and width ** len(labels) <= 256, "unsupported evidence dimensionality")
    y = parts[labels[0]]
    if len(labels) == 2:
        y = y * np.uint8(width) + parts[labels[1]]
    return y, width ** len(labels)


def ledger(pack, *, profile=False):
    raw = TARGET.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == TARGET_SHA and pack.menu.role == "fit", "not issued FIT labels"
    )
    target = np.frombuffer(raw, np.uint8)
    live = pack.menu.valid
    n, depth = live.shape
    require(
        target.shape == (n,)
        and (target == depth).sum() == 6577
        and (target <= depth).all()
        and live[np.flatnonzero(target < depth), target[target < depth]].all(),
        "changed FIT targets",
    )
    fields = {k for group in CONTRASTS.values() for k in group}
    tally = {k: np.zeros((2, (len(BINS) + 1) ** len(x)), np.float64) for k, x in CONTRASTS.items()}
    reached = np.flatnonzero(target < depth)
    if profile:
        reached = reached[::8]
    for start in range(0, len(reached), 2048):
        keep = reached[start : start + 2048]
        prob = prior(pack.menu.scores[keep], live[keep])
        parts = {k: code(pack.features[k][keep], prob) for k in fields}
        for k, labels in CONTRASTS.items():
            assignments, width = cells(parts, labels)
            y = assignments[np.arange(len(keep)), target[keep]]
            tally[k][0] += np.bincount(y, minlength=width)
            tally[k][1] += np.bincount(assignments.ravel(), weights=prob.ravel(), minlength=width)
    require(
        all(np.allclose(block.sum(1), len(reached), atol=1e-7, rtol=0) for block in tally.values()),
        "lost mass",
    )
    return {name: value.tolist() for name, value in tally.items()}


def prices(pack, table):
    """All 128-way prices on one fixed support. Outside events retain zero reward."""
    require(pack.menu.role == "receiver", "not a receiver assay")
    valid = pack.menu.valid
    z = pack.menu.scores
    baseline = np.where(valid, z, -np.inf)
    result = {"structure": baseline}
    for name in RAW:
        result[name] = np.where(valid, pack.features[name], -np.inf)
    p = prior(z, valid)
    fields = {k for group in CONTRASTS.values() for k in group}
    parts = {k: code(pack.features[k], p) for k in fields}
    for name, labels in CONTRASTS.items():
        bins, width = cells(parts, labels)
        observed, expected = np.asarray(table[name])
        require(len(observed) == len(expected) == width, "changed reference counts")
        offset = np.log((observed + MASS) / (expected + MASS)).astype(np.float32)
        result["ratio_" + name] = baseline + offset[bins]
    require(
        tuple(result) == ARMS
        and all(
            np.array_equal(np.isfinite(x), valid) and np.isneginf(x[~valid]).all() and x.dtype == np.float32
            for x in result.values()
        ),
        "incorrect counterfactual support",
    )
    return result


def seal(profile, scope):
    spec = contract()
    training = inputs("fit")
    table = ledger(training, profile=profile)
    del training
    pack = inputs("receiver")
    arm = prices(pack, table)
    stamp = {k: data.sha(v) for k, v in arm.items()}
    if profile:
        print("Count profile", len(table), len(stamp))
        return
    require(not ROOT.exists() and not ROOT.is_symlink() and contract() == spec, "existing or changed assay")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "ledger"
        stage.mkdir()
        proof = dict(header=spec, counts=table, prices=stamp, process=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print("Sealed", data.digest(ROOT / "receipt.json"))


def load(pin):
    path = ROOT / "receipt.json"
    require(ROOT.resolve() == Path.cwd() / ROOT and not path.is_symlink(), "aliased assay")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed balance ledger")
    doc = json.loads(raw)
    require(doc["header"] == contract(), "unregistered pricing or evidence")
    pack = inputs("receiver")
    arm = prices(pack, doc["counts"])
    require({k: data.sha(v) for k, v in arm.items()} == doc["prices"], "price regeneration changed")
    return pack, arm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue"))
    args = parser.parse_args()
    with usage.Scope() as scope:
        seal(args.mode == "profile", scope)
    print(usage.process(), scope.report())
