"""Registry opportunity scoring on existing, sealed K2 decisions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.inverse import selection_capture as model
from scripts.discovery import selection_prior as market
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_selection_capture_20261212")
PIN = "3aa41a2e6190bbf25014d8e096fec10f705cc7e8f211b17a4d3987fa7f997388"
PRIMARY = ("writer.capture", "writer.base")


def route_check(routes):
    active = routes.active
    q = routes.owner[active]
    v = routes.visible[active]
    mass = routes.evidence[active]
    raw = v * np.exp(mass)
    denominator = np.bincount(q, weights=raw)
    log_p = np.log(routes.probability[active]) - np.log(v)
    residual = log_p - (mass - np.log(denominator[q]))
    err = float(np.max(np.abs(residual), initial=0))
    require(
        np.allclose(raw / denominator[q], routes.probability[active], atol=0, rtol=1e-12) and err < 1e-10,
        "prior count did not cancel",
    )
    return dict(count=len(q), max_nats=err)


def project():
    old, proof = market.load(PIN)
    grid = market.observed_search.catalogue()
    denied = market.observed_search.exclusions("history")
    tags = market.lookup.ISO / "flags.npy"
    require(digest(tags) == proof["binding"]["public"]["flags"], "wrong visibility contract")
    flags = np.load(tags, allow_pickle=False, mmap_mode="r")
    counts = model.omissions(grid.off, grid.reps, flags, denied)
    hidden = model.coincidence(counts)
    total = np.asarray(proof["totals"], np.int64)
    out = {}
    reports = {}
    for role in market.ROLES:
        group, base = old[role]
        raw = market.observed_search.load(role, market.observed_issue_release.PINS[role][0])
        control = route_check(raw.routes)
        scores = model.apply(group, base, total, counts, hidden)
        live = np.isfinite(base["base"])
        require(
            tuple(scores) == model.ARMS
            and all(np.array_equal(np.isfinite(v), live) for v in scores.values())
            and all(np.array_equal(scores[k][:, :128], base["base"][:, :128]) for k in model.SOURCE_ARMS),
            "altered visible or invalid keys",
        )
        written = live.copy()
        written[:, :128] = False
        touched = hidden[group[written]] > 0
        control.update(
            owner=sha(raw.ids),
            group=sha(group),
            scores={k: sha(v) for k, v in scores.items()},
            written=int(written.sum()),
            supported=int(touched.sum()),
            increments=np.quantile(
                (scores["capture"][written] - base["base"][written]), [0, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
            ).tolist(),
        )
        out[role] = (group, scores)
        reports[role] = control
    audit = dict(
        single_and_both=counts.sum(0).tolist(),
        populated=int((counts.sum(1) > 0).sum()),
        overlap=int((counts[:, 2] > 0).sum()),
        missing=float(hidden.sum()),
        positive=int((hidden > 0).sum()),
        max=float(hidden.max()),
    )
    doc = dict(
        schema="casmi.registry.coincidence.v1",
        prior=PIN,
        source=digest(__file__),
        model=digest(model.__file__),
        totals=total.tolist(),
        reports=reports,
        audit=audit,
        counts=sha(counts),
        hidden=sha(hidden),
        primary=list(PRIMARY),
        allow_promotion=False,
    )
    return out, doc


def load(pin):
    path = ROOT / "receipt.json"
    require(path.resolve() == path.absolute() and digest(path) == pin, "changed registry prices")
    receipt = json.loads(path.read_bytes())
    out, doc = project()
    require(doc == receipt["release"], "wrong registry correction")
    return out


if __name__ == "__main__":
    with usage.Scope() as scope:
        _, doc = project()
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "receipt.json"
    with path.open("x") as f:
        json.dump(
            dict(release=doc, scope=scope.report(), usage=usage.process()), f, indent=2, allow_nan=False
        )
    print(doc["audit"], digest(path), usage.process(), scope.report())
