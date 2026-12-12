"""Development outcomes on both actual searches after every treatment was issued."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as base
from scripts.discovery import observed_withheld_grade as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

FIT = "2e6af9ede669b2a94ffc6892d96e2a1525c1256a37de34c1784bd66a4b7b1b50"
PIN = "0d3c923a707328bd192a6cb9627705f79ad49b1deb07a9b169fae284bc048a8c"


def nominations(menu, score):
    """Leader and runner-up on its own formula and identity of the top 25."""
    valid = menu.sid >= 0
    x = np.where(valid, score, -np.inf)
    top = np.argsort(-x, kind="stable", axis=1)
    i = np.arange(len(top))
    j = top[:, 0]
    group = menu.groups[i, j]
    ok = valid & (menu.groups == group[:, None])
    ok[i, j] = False
    second = np.max(np.where(ok, score, -np.inf), 1)
    both = np.isfinite(second)
    close = both.copy()
    close[both] = x[i[both], j[both]] - second[both] <= 2
    ranked = np.take_along_axis(menu.sid, top[:, :25], axis=1)
    return ranked, group, close


def changes(menu, scores):
    a, ga, close = nominations(menu, scores["repeat"])
    b, gb, _ = nominations(menu, scores["geodesic"])
    diff = a[:, 0] != b[:, 0]
    common = ((a[:, :, None] == b[:, None, :]) & (a[:, :, None] >= 0)).any(2).sum(1)
    return (
        dict(close=close, changed=diff, changed_formula=ga != gb, changed_structure=diff & (ga == gb)),
        dict(
            first=int(diff.sum()),
            formula=int(np.count_nonzero(ga != gb)),
            retained_paid=int(common.sum()),
            paid_slots=int((a >= 0).sum()),
            repeat=data.sha(a),
            geodesic=data.sha(b),
        ),
    )


def assess(run, role):
    require(role in event.ROLES and run.PRIMARY == ("geodesic", "repeat"), "wrong development grade")
    values, menus, doc = prior.replay(run, FIT, PIN)
    path = event.ROOT / "yield_reader_issue" / f"{role}_grade.json"
    require(data.digest(path) == prior.CONTROL[role], "invalid repeated-ion control")
    previous = json.loads(path.read_bytes())
    summaries = {}
    groups = {}
    for policy in direct.POLICIES:
        menu = menus[role][policy]
        masks, summaries[policy] = changes(menu, values[role][policy])
        if policy == "products":
            groups = masks
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(owner == previous["owners"] == doc["reports"][role]["owners"], "changed physical roster")
    heavy = bank.search.ions.values[:, :, 2].max(axis=1) >= 550
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        previous["pin"] == prior.PARENT
        and previous["truth"] == data.sha(labels.truth_key)
        and previous["family"] == data.sha(labels.family),
        "changed answer or family",
    )
    rows, losses = {}, {}
    for policy in direct.POLICIES:
        m = menus[role][policy]
        target = base.target_slots(m, labels)
        scores = values[role][policy]
        rows[policy] = common.outcomes(scores, m, target)
        losses[policy] = audit.costs(m, scores, target, rows[policy])
    rr = {f"{p}.{k}": v["rr"] for p, terms in rows.items() for k, v in terms.items()}
    for k in run.PRIMARY:
        rr["within." + k] = rows["products"][k]["within"]
    pairs = grade.comparisons("geodesic", tuple(rows["products"]), direct.POLICIES)
    points, ci = common.intervals(
        role, labels.family, labels.cells, rr, pairs + (("within.geodesic", "within.repeat"),)
    )
    grade.reference(role, labels, points, owner)
    require(
        all(abs(points[p + ".repeat"] - previous["prices"][p + ".repeat"]) < 1e-12 for p in direct.POLICIES),
        "repeat credit changed",
    )
    a, b = (rows[t]["repeat"]["match"] for t in ("products", "full"))
    cells = dict(
        labels.cells,
        product_only=a & ~b,
        early_only=b & ~a,
        both=a & b,
        heavy_pmz=heavy,
        heavy_close=heavy & groups["close"],
        **groups,
    )
    report = dict(
        owners=owner,
        truth=previous["truth"],
        family=previous["family"],
        role=role,
        nominations=summaries,
        prices=points,
        contrasts=ci,
        reference=prior.CONTROL[role],
        primary=list(run.PRIMARY),
        draws=8192,
        details={
            k: {p: prior.describe(mask, rows[p], losses[p], "repeat") for p in direct.POLICIES}
            for k, mask in cells.items()
            if mask.any()
        },
        sources={m.__name__: data.digest(m.__file__) for m in (audit, common, grade, anchored, prior)},
        grader=data.digest(__file__),
        allow_promotion=False,
    )
    anchored.verify(role, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=event.ROLES)
    args = parser.parse_args()
    run = event.trial("trajectory_site_issue")
    with usage.Scope() as scope:
        doc = assess(run, args.role)
    grade.report(run, FIT, PIN, args.role, doc, scope)
    for name in (*direct.POLICIES, "within"):
        print(name, doc["contrasts"][f"{name}.geodesic - {name}.repeat"])
