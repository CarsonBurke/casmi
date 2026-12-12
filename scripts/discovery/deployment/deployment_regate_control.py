"""Real baseline profile, including prior gate and frozen chemistry parity. No answers."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import deployment_regate as gate
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = gate.ROOT / "control.json"


def check(role, projector, old, raw):
    start = perf_counter()
    bank, layout, z, reference = gate.rank.open_all(role, *gate.observed_issue_release.PINS[role])
    graph = projector.read(role)
    adjustment = gate.search.adjustments(role, bank.search.routes)["products"]
    ready = perf_counter()
    orders, audit = projector.orders(bank, layout, z, graph, adjustment)
    ranked = perf_counter()
    require(data.sha(bank.ids) == raw["owners"], "changed prior roster")
    expected = dict(**reference, **{k: m[0] for k, m in old.items()})
    for policy, m in orders.items():
        require(
            all(np.array_equal(getattr(expected[policy], field), getattr(m, field)) for field in gate.FIELDS),
            "failed historical gate replay " + policy,
        )
    locked = gate.lock(orders, old)
    for k, record in locked["fixed"].items():
        require(
            all(raw["locked"][k]["prices"][name] == digest for name, digest in record["prices"].items()),
            "changed chemistry baseline",
        )
    return dict(
        owners=data.sha(bank.ids),
        locked=locked,
        positions=int(layout.offsets[-1]),
        audit=audit,
        load_s=ready - start,
        rank_s=ranked - ready,
        elapsed_s=perf_counter() - start,
    )


def binding():
    return dict(**gate.binding(), schema="casmi.deployment.regate.control.v1", producer=data.digest(__file__))


def run(scope):
    begin = perf_counter()
    require(not ROOT.exists() and ROOT.resolve() == ROOT.absolute(), "existing or indirect control")
    cfg = binding()
    frozen, signed = gate.physical.load(gate.FIT, gate.PHYSICAL)
    projector = gate.Sweep()
    results = {}
    for role in gate.ROLES:
        x = check(role, projector, frozen[role], signed["reports"][role])
        print(role, x["audit"], x["positions"], x["load_s"], x["rank_s"], flush=True)
        results[role] = x
    require(cfg == binding(), "source drift during control")
    doc = dict(
        binding=cfg,
        reports=results,
        cost=scope.report(),
        process=usage.process(),
        elapsed_s=perf_counter() - begin,
        coefficients=projector.coeffs,
    )
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    with ROOT.open("x") as f:
        f.write(json.dumps(doc, allow_nan=False, sort_keys=True) + "\n")
    print(data.digest(ROOT), doc["process"], doc["cost"], flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
