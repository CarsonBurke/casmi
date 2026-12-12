"""Reproduce historical prior placement before and after admission, without serving data."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import path_marginal
from scripts.discovery import observed_upgrade_reader as service
from scripts.discovery import selection_admit as proof
from scripts.discovery.observed_upgrade_weights import ROOT
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "2638738bf944876f36c119f212ee9f96260032e829f42a68d4f7f2c143763a72"
REPLAY = ROOT / "historical-density.json"


def run(scope):
    receipt = proof.ROOT / "receipt.json"
    require(not REPLAY.exists() and digest(receipt) == PIN, "wrong control")
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == proof.binding(), "control changed")
    role = "history"
    control = doc["reports"][role]
    original, effects, _, owners = proof.activity()[role]
    prior = proof.schema.load(proof.TABLE).dense()
    corrected = service.shift(original.scores, original.groups, prior)
    fixed = path_marginal.prices(original.groups, corrected, effects)
    require(
        sha(corrected) == control["hashes"]["post"]
        and sha(fixed) == control["hashes"]["both"]
        and owners == control["owners"],
        "physical posterior differs",
    )
    g = proof.gate
    bank, layout, z, _ = g.rank.open_all(role, *g.source.PINS[role])
    routes = bank.search.routes
    require(sha(bank.ids) == owners, "wrong selection roster")
    energies = g.sweep.load(g.previous.SWEEP)
    certs = g.bundle.Certificates(g.sweep.ASSETS / "identity", g.sweep.PINS["identity"])
    coeff = float(g.basis.load_weights()[0])
    inc = service.shift(g.model.adjustments(role, routes)["products"], routes.group, prior)
    t = perf_counter()
    result, _ = g.early.order(
        bank,
        layout,
        z,
        energies[role],
        energies["public"],
        coeff,
        certs,
        certs.resolve,
        arms=("products",),
        adjustment={"products": inc},
    )
    elapsed = perf_counter() - t
    path = proof.ROOT / "history.npz"
    require(digest(path) == control["file"], "changed selection")
    with np.load(path, allow_pickle=False) as locked:
        require(
            set(result) == set(locked) and all(sha(v[0]) == sha(locked[k]) for k, v in result.items()),
            "early posterior differs",
        )
    report = dict(
        producer=digest(__file__),
        implementation=digest(service.__file__),
        receipt=PIN,
        early=control["file"],
        fixed=sha(fixed),
        observations=int(layout.offsets[-1]),
        order_seconds=elapsed,
        scope=scope.report(),
        process=usage.process(),
    )
    with REPLAY.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(REPLAY), report, flush=True)


if __name__ == "__main__":
    with usage.Scope() as account:
        run(account)
