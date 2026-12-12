"""Judge all frozen odds decisions and adjacent same-support mechanisms."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_innovation_grade as previous
from scripts.discovery import observed_matched_grade as matched
from scripts.discovery import observed_odds_prices as issued
from scripts.discovery import observed_odds_sensitivity as sensitivity
from scripts.discovery import observed_support_innovation_grade as support
from scripts.discovery.refit_model_data import digest, require, sha


def summary(rows, losses, mask):
    """Correct first/paid turnover includes support misses as unchanged zeros."""
    base = rows["scalar"]
    hit = mask & base["match"]
    result = {}
    for k, v in rows.items():
        require(np.array_equal(v["match"], base["match"]), "changed retention")
        diff = v["rr"][mask] - base["rr"][mask]
        s, f = losses[k]
        cross = ~base["correct_group"]
        add = (v["rank"] == 1) & (base["rank"] != 1) & hit
        drop = (v["rank"] != 1) & (base["rank"] == 1) & hit
        result[k] = dict(
            rr=float(v["rr"][mask].mean()),
            first=float(v["first"][mask].mean()),
            paid=float(v["paid"][mask].mean()),
            within_rr=float(v["within"][mask].mean()),
            structure=float(s[hit].mean()) if hit.any() else None,
            formula=float(f[hit].mean()) if hit.any() else None,
            total=float(v["nll"][hit].mean()) if hit.any() else None,
            first_gained=int(add.sum()),
            first_lost=int(drop.sum()),
            formula_rescues=int((add & cross).sum()),
            formula_losses=int((drop & ~v["correct_group"]).sum()),
            paid_gained=int(((v["ordered"] > 0) & (base["ordered"] == 0) & hit).sum()),
            paid_lost=int(((v["ordered"] == 0) & (base["ordered"] > 0) & hit).sum()),
            rr_wins=int((diff > 0).sum()),
            rr_losses=int((diff < 0).sum()),
            rr_gain=float(np.maximum(diff, 0).mean()),
            rr_cost=float(np.minimum(diff, 0).mean()),
        )
    return dict(n=int(mask.sum()), retained=int(hit.sum()), scores=result)


def verify_prior(role, owner, points, details):
    path = issued.base.ROOT / (role + "_grade.json")
    require(path.resolve() == path.absolute() and digest(path) == support.CONTROL[role], "changed ancestor")
    old = json.loads(path.read_bytes())
    require(old["grade_pin"] == issued.support.PIN and old["owner"] == owner, "changed exposed role")
    for p, policy in details["all"].items():
        for arm in issued.ANCHORS:
            raw = p + "." + arm
            before = old["details"]["all"][p]["scores"][arm]
            after = policy["scores"][arm]
            require(
                abs(points[raw] - old["prices"][raw]) < 1e-12
                and all(
                    abs(before[k] - after[k]) < 1e-10
                    for k in ("rr", "first", "paid", "within_rr", "structure", "formula")
                ),
                "changed published control",
            )


def grade(role, pin):
    require(role in support.CONTROL, "unknown exposed role")
    closed, proof = issued.load(pin)
    menus, values, owners, signature, scalar = closed.pop(role)
    del closed
    classes, y, heavy, _ = previous.orders(role, (menus, values, owners))
    require(np.array_equal(signature, classes), "changed support classes")
    slots = {}
    rows = {}
    losses = {}
    for p, m in menus.items():
        slots[p] = matched.ladder.target_slots(m, y)
        rows[p] = matched.common.outcomes(values[p], m, slots[p])
        losses[p] = matched.audit.costs(m, values[p], slots[p], rows[p])
    rr = {f"{p}.{k}": r["rr"] for p, policy in rows.items() for k, r in policy.items()}
    points, ci = matched.common.intervals(role, y.family, y.cells, rr, issued.COMPARISONS)
    cells = dict(y.cells, heavy_pmz=heavy, other=~y.cells["tims"])
    details = {
        k: {p: summary(rows[p], losses[p], mask) for p in menus} for k, mask in cells.items() if mask.any()
    }
    verify_prior(role, owners, points, details)
    intervals = {
        p: matched.objective.intervals(y.family, rows[p]["scalar"]["match"], losses[p], issued.PAIRS)
        for p in menus
    }
    m = menus["products"]
    offers = values["products"]
    t = slots["products"]
    rivals = matched.competition(m, offers, t, y.family, issued.PAIRS)
    for level in rivals.values():
        for comparison in level["contrasts"].values():
            comparison["above_frozen_prior"] = comparison.pop("physical")
    audit = sensitivity.audit(m, offers["scalar"], classes, scalar, t, y.family)
    return dict(
        role=role,
        owner=owners,
        family=sha(y.family),
        grade_pin=pin,
        raw=proof["raw"],
        fit=proof["fit"],
        previous=support.CONTROL[role],
        primary=list(issued.PRIMARY),
        draws=8192,
        calibration=proof["coefficients"],
        prices=points,
        contrasts=ci,
        conditional_intervals=intervals,
        details=details,
        rivals=rivals,
        local_derivative=audit,
        program=digest(__file__),
        sources={
            m.__name__: digest(m.__file__)
            for m in (
                issued,
                previous,
                support,
                sensitivity,
                matched,
                matched.common,
                matched.audit,
                matched.objective,
                matched.ladder,
                matched.judge,
                matched.rivals,
                matched.round_grade,
            )
        },
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    parser.add_argument("role", choices=tuple(support.CONTROL))
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = grade(args.role, args.pin)
    report.update(usage=usage.process(), scope=scope.report())
    path = issued.ROOT / (args.role + "_grade.json")
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(args.role, digest(path), report["usage"], report["scope"])
    print(report["prices"], report["contrasts"]["products.rank - products.scalar"])
    print(report["local_derivative"])
