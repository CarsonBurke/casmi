"""Authenticate every owner-address comparison before reading any target slot."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import selection_physical as run
from scripts.discovery.refit_model_data import digest, require, sha

inputs = run.inputs
gate = inputs.admission
ROOT = inputs.ROOT
PIN = "900438b2d955f77f8ccfcee15e0ca3c14b6a72718be50ec2b27e0c41307c2dee"
COMPARISONS = (
    ("both", "activity"),
    ("both", "density"),
    ("both", "native"),
    ("activity", "native"),
    ("density", "native"),
    ("post", "pre"),
    ("admitted", "pre"),
    ("admitted", "post"),
    ("new_both", "both"),
    ("new_density", "density"),
    ("new_both", "activity"),
    ("new_density", "native"),
    ("support", "native"),
    ("support_activity", "activity"),
)


def project():
    controls = gate.load(inputs.ISSUE)
    owner, slot, request, coverage = inputs.demands(controls)
    o, p, sid, delta = run.load(PIN)
    require(
        np.array_equal(owner, o) and np.array_equal(slot, p) and np.array_equal(request, sid),
        "price inputs changed",
    )
    d = gate.schema.load(gate.TABLE).dense()
    results = {}
    locked = {}
    start = 0
    for role in inputs.ROLES:
        (old, effects, _, owners), fresh, stable = controls[role]
        take = gate.offers.ext.alignment(old, fresh)
        this = (owner >= start) & (owner < start + len(old.sid))
        channels = inputs.assemble(effects, take, owner[this] - start, slot[this], delta[:, this], fresh.sid)
        baseline = fresh.scores - gate.schema.density.project(d, fresh.groups)
        new = dict(
            admitted=fresh.scores,
            new_density=fresh.scores + channels[0],
            new_both=gate.path_marginal.prices(fresh.groups, fresh.scores, channels),
            support=baseline + channels[0],
            support_activity=gate.path_marginal.prices(fresh.groups, baseline, channels),
        )
        row, col = np.nonzero(take >= 0)
        error = float(
            np.max(abs(new["support"][row, col] - stable["native"][row, take[row, col]]), initial=0)
        )
        require(
            error < 1e-10 and all(np.isfinite(a).all() and not a[~fresh.valid].any() for a in new.values()),
            "shared price changed",
        )
        results[role] = (old, fresh, stable, new)
        locked[role] = dict(
            owners=owners,
            old=sha(old.sid),
            fresh=sha(fresh.sid),
            effects=sha(channels),
            support=coverage[role],
            shared_error=error,
            prices={k: sha(x) for k, x in {**stable, **new}.items()},
        )
        start += len(old.sid)
    doc = dict(
        sources=[inputs.ISSUE, run.PIN, PIN],
        producer=digest(__file__),
        roles=locked,
        comparisons=[list(x) for x in COMPARISONS],
        allow_promotion=False,
    )
    return results, doc


def load(pin):
    path = ROOT / "prices.json"
    require(path.absolute() == path.resolve() and digest(path) == pin, "different physical decisions")
    data = json.loads(path.read_bytes())
    results, doc = project()
    require(doc == data["release"], "changed issued policy")
    return results, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        _, doc = project()
    path = ROOT / "prices.json"
    with path.open("x") as f:
        json.dump(
            dict(release=doc, scope=scope.report(), usage=usage.process()), f, indent=2, allow_nan=False
        )
    print(digest(path), [v["shared_error"] for v in doc["roles"].values()], usage.process(), scope.report())
