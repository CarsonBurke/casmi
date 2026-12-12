"""Independent exposed grades and conditional precision effects. No fitting."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import conditional_precision_raw as issue
from scripts.discovery import deployment_repeat_grade as scope_tools
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_objective_grade as audit
from scripts.discovery import observed_path_mass_grade as hierarchy
from scripts.discovery import path_gradient as pg
from scripts.discovery import products_opportunity_grade as publication
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_data import require

PIN = "f5080f6fd6a98ef936be31eade91a4f7970b1e3773782e3b96a616f8a8a5f84a"
ANCHOR = dict(
    history="f43dfa02b6410fcf07564a0a916d9f9850861c8433657da2a93735426ff9eba3",
    prospective="71cbea0705ae78cc92e210d706987a8b0a91594811039c25ad9021a74168d9cf",
)


def attach(role):
    require(role in ANCHOR, "unapproved exposure")
    released, doc = issue.load(PIN)
    owners = doc["reports"][role]["owners"]
    path = grade.event.ROOT / "scan_marks_issue" / (role + "_grade.json")
    old = json.loads(rel_issue._read(path, ANCHOR[role], 16 << 20))
    require(
        old["owners"] == owners and old["pin"] == issue.CONTROL and old["fit"] == issue.issued.PARENT,
        "prior changed",
    )
    bank, layout, z, raw = grade.rank.open_all(role, *grade.judge.closure()[role])
    require(data.sha(bank.ids) == owners, "wrong owners")
    del z
    labels = grade.judge.labels(bank, layout, raw)
    require(
        data.sha(labels.truth_key) == old["truth"] and data.sha(labels.family) == old["family"],
        "wrong grading labels",
    )
    return released[role], labels, old


def summarize(mask, labels, rows, loss, pressure, pack, truth):
    hit = mask[truth.rows]
    i, j = truth.rows[hit], labels[truth.rows[hit]]
    controls = rows["quality"]
    result = {}
    for key, row in rows.items():
        rescue = mask & (controls["rank"] != 1) & (row["rank"] == 1)
        spoiled = mask & (controls["rank"] == 1) & (row["rank"] != 1)
        result[key] = dict(
            rr=float(row["rr"][mask].mean()),
            first=float(row["first"][mask].mean()),
            paid=float(row["paid"][mask].mean()),
            within=float(row["within"][mask].mean()),
            nll=loss[key][hit].mean(0).tolist() if len(i) else None,
            pressure=pressure[key][hit].mean(0).tolist() if len(i) else None,
            rescued=int(rescue.sum()),
            spoiled=int(spoiled.sum()),
            cross_rescue=int((rescue & ~controls["correct_group"]).sum()),
            cross_spoil=int((spoiled & ~row["correct_group"]).sum()),
        )
    powers = {}
    if len(i):
        for j0, name in enumerate(issue.cp.ARMS):
            beta = pack[3 * j0 + 1 : 3 * j0 + 3, i, j]
            powers[name] = dict(
                mean=beta.mean(1).tolist(),
                p10_p50_p90=np.quantile(beta, [0.1, 0.5, 0.9], axis=1).tolist(),
                opposed=int(((beta[0] - 1) * (beta[1] - 1) < 0).sum()),
            )
    return dict(n=int(mask.sum()), retained=len(i), scores=result, powers=powers)


def analyze(m, pack, labels, masks):
    prices = issue.prices(m, pack)
    slot = grade.grade.target_slots(m, labels)
    g = pg.geometry(m.groups)
    truth = pg.answers(g, slot)
    rows = grade.common.outcomes(prices, m, slot)
    decomposed = hierarchy.costs(m, prices, slot, rows)
    loss, pressure = {}, {}
    for arm, z in prices.items():
        loss[arm], pressure[arm] = scope_tools.movement(g, truth, z, m.scores)
        require(np.allclose(loss[arm][:, 2], rows[arm]["nll"][truth.rows], atol=1e-10, rtol=0), "cost drift")
    for name, i in (("formula", 0), ("structure", 1)):
        require(
            np.allclose(loss[name][:, i], loss["stability"][:, i], atol=1e-10, rtol=0)
            and np.allclose(loss[name][:, 1 - i], loss["erased"][:, 1 - i], atol=1e-10, rtol=0),
            "changed untargeted conditional odds",
        )
    masks = dict(masks)
    first = np.argmax(m.valid, 1)
    mask = (m.valid & (m.groups != m.groups[np.arange(len(first)), first, None])).any(1)
    masks.update(competing=mask, one_or_fewer=~mask)
    summaries = {
        k: summarize(v, slot, rows, loss, pressure, pack, truth) for k, v in masks.items() if v.any()
    }
    ci = audit.intervals(labels.family, rows["quality"]["match"], decomposed, issue.PAIRS)
    return {k: y["rr"] for k, y in rows.items()}, summaries, ci


def run(role, scope):
    views, labels, old = attach(role)
    masks = scope_tools.strata(labels)
    rr, details, ci = {}, {}, {}
    pairs = []
    for policy, inputs in views.items():
        scores, details[policy], ci[policy] = analyze(*inputs, labels, masks)
        rr.update({policy + "." + k: v for k, v in scores.items()})
        pairs.extend((policy + "." + a, policy + "." + b) for a, b in issue.PAIRS)
    points, contrasts = grade.common.intervals(role, labels.family, labels.cells, rr, pairs)
    require(
        all(abs(points[k + ".quality"] - old["prices"][k + ".quality"]) < 1e-12 for k in views),
        "changed old scores",
    )
    primary = contrasts["products.stability - products.quality"]
    result = dict(
        fit=issue.FIT,
        issue=PIN,
        reference=ANCHOR[role],
        truth=old["truth"],
        family=old["family"],
        owners=old["owners"],
        prices=points,
        primary=primary,
        contrasts=contrasts,
        draws=8192,
        details=details,
        conditional_intervals=ci,
        grader=data.digest(__file__),
        terms=["formula", "structure", "total"],
        power_order=["within", "formula"],
    )
    print("primary", primary, flush=True)
    publication.publish(issue.ROOT.parent / role, role, scope, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(ANCHOR))
    with usage.Scope() as meter, threadpool_limits(limits=1):
        run(parser.parse_args().role, meter)
