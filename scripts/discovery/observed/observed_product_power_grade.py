"""Replay the raw cross-formula control before exposing any development labels."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_cross_grade as audit
from scripts.discovery import observed_cross_scale as reference
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import product_power_issue as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = "product_power_issue"
PINS = {
    "history": "09f6e4c055a80c8584c9553a911216e1fd835855ee4cc7709e91f100777b8c25",
    "prospective": "bbeb46ae4d0c750ff7624660c7c7b2f810e22d71fdf671007a791ccb67fd7f63",
}


def replay(run, fit, pin):
    old = event.trial(audit.cross.TRIAL)
    before, parent = direct.load(old, reference.FIT, reference.PIN)
    after, receipt = direct.load(run, fit, pin)
    audit.prior.references(
        after,
        event.arms(run).index("cross"),
        before,
        event.arms(old).index("cross"),
        parent["reports"],
        receipt["reports"],
    )
    del before, after
    prices, menus, doc = direct.prices(run, fit, pin)
    require(receipt == doc, "changed current scores")
    return prices, menus, doc


def comparisons():
    return tuple((f"{p}.{a}", f"{p}.{b}") for p in direct.POLICIES for a, b in issue.PAIRS)


def components(family, rows, losses):
    """Simultaneous paired bands across components of every registered contrast."""
    hit = rows["cross"]["match"]
    columns = {}
    for a, b in issue.PAIRS:
        dx, dy = (u - v for u, v in zip(losses[a], losses[b], strict=True))
        for k, change in (("within", dx), ("formula", dy), ("total", dx + dy)):
            columns[f"{a} - {b} {k}"] = change[hit]
    values = np.column_stack(list(columns.values()))
    ci, limit = audit.round_grade.intervals(family[hit], values[..., None], draws=8192)
    return {
        k: dict(delta=float(x.mean()), ci95=ci[i, 0].tolist(), simultaneous95=limit[i, 0].tolist())
        for i, (k, x) in enumerate(columns.items())
    }


def assess(run, fit, pin, role):
    require(
        role in event.ROLES and role in PINS and run.name == TRIAL and run.PRIMARY == issue.PRIMARY,
        "unauthorized development role",
    )
    prices, menus, doc = replay(run, fit, pin)
    path = event.ROOT / audit.cross.TRIAL / f"{role}_grade.json"
    require(data.digest(path) == PINS[role], "changed prior grade")
    old = json.loads(path.read_bytes())
    bank, layout, z, original = audit.rank.open_all(role, *audit.judge.closure()[role])
    del z
    owners = data.sha(bank.ids)
    require(owners == old["owners"] == doc["reports"][role]["owners"], "changed roster")
    labels = audit.judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        old["pin"] == reference.PIN
        and old["family"] == data.sha(labels.family)
        and old["truth"] == data.sha(labels.truth_key),
        "changed prior assignment",
    )
    rows, losses = {}, {}
    for p in direct.POLICIES:
        menu = menus[role][p]
        slots = audit.ladder.target_slots(menu, labels)
        scores = prices[role][p]
        rows[p] = audit.common.outcomes(scores, menu, slots)
        losses[p] = audit.audit.costs(menu, scores, slots, rows[p])
    rr = {f"{p}.{a}": r["rr"] for p, z in rows.items() for a, r in z.items()}
    points, bands = audit.common.intervals(role, labels.family, labels.cells, rr, comparisons())
    audit.grade.reference(role, labels, points, owners)
    require(
        all(abs(points[f"{p}.cross"] - old["prices"][f"{p}.cross"]) < 1e-12 for p in direct.POLICIES),
        "changed reference credit",
    )
    result = dict(
        role=role,
        owners=owners,
        family=old["family"],
        truth=old["truth"],
        reference=PINS[role],
        primary=list(issue.PRIMARY),
        draws=8192,
        prices=points,
        contrasts=bands,
        nll={p: components(labels.family, rows[p], losses[p]) for p in direct.POLICIES},
        details={
            k: {p: audit.previous.describe(cell, rows[p], losses[p], "cross") for p in direct.POLICIES}
            for k, cell in labels.cells.items()
            if cell.any()
        },
        decisions={
            p: {
                f"{a} - {b}": audit.decision(labels.cells["all"], rows[p], losses[p], a, b)
                for a, b in issue.PAIRS
            }
            for p in direct.POLICIES
        },
        grader=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                audit,
                audit.prior,
                reference,
                issue,
                direct,
                audit.common,
                audit.grade,
                audit.round_grade,
                audit.audit,
                audit.ladder,
                audit.anchored,
                audit.previous,
            )
        },
        allow_promotion=False,
    )
    audit.anchored.verify(role, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fit")
    cli.add_argument("pin")
    cli.add_argument("role", choices=event.ROLES)
    args = cli.parse_args()
    trial = event.trial(TRIAL)
    with usage.Scope() as scope:
        result = assess(trial, args.fit, args.pin, args.role)
    audit.grade.report(trial, args.fit, args.pin, args.role, result, scope)
    for k in comparisons():
        if k[0] == "products.assisted":
            key = " - ".join(k)
            print(key, result["contrasts"][key])
