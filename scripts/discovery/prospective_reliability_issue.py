"""Apply every frozen reliability law to both predeclared raw controls without labels."""

from __future__ import annotations

import json

from casmi import usage
from scripts.discovery import observed_search_chemistry as search
from scripts.discovery import prospective_regate_calibration as transfer
from scripts.discovery import prospective_regate_issue as reference
from scripts.discovery import prospective_reliability_fit as fit
from scripts.discovery import refit_model_data as data
from scripts.discovery.prospective_frame import require, sha

FIT = "cf24da77c6966ddd8f59e8a8c587c522053231ba22589bc5f2dcca7586e5f9fd"
OLD = "4c2a88b13822bc24d2d30020a4cbcfbf7986e1be064de6df1c518ba0ca0275d2"
FILE = fit.ROOT / "issue.json"


def training():
    doc = fit.prior.read(fit.ROOT / "calibration.json", FIT)
    require(doc["binding"] == fit.binding(), "different reliability fit")
    return doc


def contrasts():
    pairs = [(k, z) for k in fit.law.MODES for z in ("half", "triple")]
    pairs.extend([("joint", "context"), ("joint", "response")])
    return [(reader + "." + a, reader + "." + b) for reader in fit.READERS for a, b in pairs]


def binding():
    return dict(
        script=sha(__file__),
        fit=FIT,
        comparator=OLD,
        released={r: search.PINS[r] for r in reference.ROLES},
        pairs=[list(pair) for pair in contrasts()],
        **reference.BOUNDS,
    )


def open_reference():
    anchor = fit.prior.read(transfer.FILE, OLD)
    require(anchor["binding"] == transfer.contract(), "wrong earlier controls")
    orders, effects, proof = reference.reader.load(reference.READER)
    changes, _ = reference.density.load(reference.SHIFT, orders)
    require(
        proof["binding"]["deployment_only"] and not proof["binding"]["allow_evaluation"], "wrong authority"
    )
    return (orders, effects, changes), proof, anchor


def score(role, arrays, proof, anchor, models, grid):
    require(role in reference.ROLES, "unsupported role")
    panel = fit.observed_search.load(role, search.PINS[role])
    require(data.sha(panel.ids) == proof["checks"][role]["owners"], "wrong acquisition axis")
    m, base, signal = reference.components(arrays, role, "balanced", "like", "D")
    frame = fit.law.prepare(
        m.groups, m.native.astype(float) * reference.portable.NATIVE, base, signal, panel.ions.values, grid
    )
    scores = {}
    for name in fit.READERS:
        for arm in ("half", "triple"):
            key = name + "." + arm
            settings = "half" if arm == "half" else anchor["binding"]["models"][key]
            z = reference.portable.price(m.groups, m.native, base, signal, settings)
            alias = "D.half" if arm == "half" else "D." + key
            require(
                anchor["roles"][role][alias] == dict(scores=data.sha(z), slots=reference.support(m)),
                "lost control",
            )
            scores[key] = z
        for mode in fit.law.MODES:
            scores[name + "." + mode] = fit.law.price(frame, mode, models[name][mode]["weights"])
    return m, scores


def describe(m, scores):
    return dict(slots=reference.support(m), prices={k: data.sha(z) for k, z in scores.items()})


def issue():
    cfg = binding()
    models = training()["models"]
    inputs = open_reference()
    grid = fit.observed_search.catalogue()
    return dict(binding=cfg, roles={r: describe(*score(r, *inputs, models, grid)) for r in reference.ROLES})


if __name__ == "__main__":
    require(not FILE.exists(), "already issued")
    with usage.Scope() as scope:
        report = issue()
    report.update(scope=scope.report(), process=usage.process())
    with FILE.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(sha(FILE), report["process"])
