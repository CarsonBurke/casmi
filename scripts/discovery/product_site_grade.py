"""Grade all attention treatments jointly on the previous two charge populations."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import charge_flux_grade as previous
from scripts.discovery import observed_matched_grade as matched
from scripts.discovery import product_site_prices as issued
from scripts.discovery.refit_model_data import digest, require, sha

GRADES = {
    "history": "016e016ac2d898836da565fce2b56998c8e32388633f71f6edada943982fdf90",
    "prospective": "5202979a62793523501face37919ae25755e10fd3bea5cffc2aa2df9526f1245",
}


def masks(m, t, signature):
    """Out-of-range answer slots denote unreached owners and produce no contrasts."""
    n, k = m.sid.shape
    require(
        t.dtype.kind == "i"
        and t.shape == (n,)
        and np.all((t >= 0) & (t <= k))
        and signature.shape == (n, k)
        and np.array_equal(m.valid, signature >= 0),
        "invalid occupancy axis",
    )
    i = np.flatnonzero(t < k)
    j = t[i]
    require(m.valid[i, j].all(), "invalid retained answer")
    rivals = np.zeros_like(m.valid)
    rivals[i] = m.valid[i] & (m.groups[i] == m.groups[i, j, None])
    rivals[i, j] = False
    same = np.zeros_like(m.valid)
    same[i] = rivals[i] & (signature[i] == signature[i, j, None])
    return dict(formula=rivals, same=same, different=rivals & ~same)


def grade(role, pin):
    require(role in GRADES, "unregistered population")
    values, proof = issued.load(pin)
    active = values.pop(role)
    del values
    menus, prices, owners = active
    path = issued.prior.ROOT / (role + "_grade.json")
    require(path.absolute() == path.resolve() and digest(path) == GRADES[role], "changed charge reference")
    ref = json.loads(path.read_bytes())
    require(ref["pin"] == issued.REFERENCE and ref["owners"] == owners, "wrong reference support")
    signatures, labels, _, _ = previous.roster.orders(role, active)
    require(sha(labels.family) == ref["family"] and sha(labels.truth_key) == ref["truth"], "changed witness")
    rows, slots, losses = {}, {}, {}
    for p, m in menus.items():
        slots[p] = matched.ladder.target_slots(m, labels)
        rows[p] = matched.common.outcomes(prices[p], m, slots[p])
        losses[p] = matched.audit.costs(m, prices[p], slots[p], rows[p])
    raw = {p + "." + k: v["rr"] for p, r in rows.items() for k, v in r.items()}
    points, contrasts = matched.common.intervals(role, labels.family, labels.cells, raw, issued.COMPARISONS)
    for p in menus:
        for arm in ("flux", "scalar"):
            key = p + "." + arm
            require(abs(points[key] - ref["prices"][key]) < 1e-12, "prior rank drift")
    details = {
        name: {p: previous.summarize(r, losses[p], cell) for p, r in rows.items()}
        for name, cell in previous.populations.strata(labels).items()
    }
    conditional = {
        p: matched.objective.intervals(labels.family, r["flux"]["match"], losses[p], issued.PAIRS)
        for p, r in rows.items()
    }
    m = menus["products"]
    t = slots["products"]
    questions = masks(m, t, signatures)
    transfer = previous.probe.grade(m, prices["products"], questions, t, labels.family, pairs=issued.PAIRS)
    for name in questions:
        old = ref["transfer"]["group"][name]
        new = transfer["group"][name]
        require(
            old["n"] == new["n"]
            and old["pairs"] == new["pairs"]
            and all(old["scores"][k] == new["scores"][k] for k in ("flux", "scalar")),
            "altered reference competition",
        )
    return dict(
        role=role,
        pin=pin,
        raw=proof["raw"],
        fit=proof["fit"],
        owners=owners,
        family=sha(labels.family),
        truth=sha(labels.truth_key),
        reference=GRADES[role],
        prices=points,
        contrasts=contrasts,
        conditional=conditional,
        details=details,
        transfer=transfer,
        draws=8192,
        allow_promotion=False,
        program=digest(__file__),
        sources={
            m.__name__: digest(m.__file__)
            for m in (
                issued,
                previous,
                previous.roster,
                previous.populations,
                previous.probe,
                matched,
                matched.common,
                matched.audit,
                matched.ladder,
                matched.objective,
                matched.judge,
                matched.round_grade,
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    parser.add_argument("role", choices=tuple(GRADES))
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = grade(args.role, args.pin)
    report.update(usage=usage.process(), scope=scope.report())
    path = issued.ROOT / (args.role + "_grade.json")
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(digest(path), report["prices"], report["scope"], report["usage"])
