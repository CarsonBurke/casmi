"""Contrast the raw emitter with fixed bounded evidence, on exposed outcomes only."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import observed_event_grade as judge
from scripts.discovery import path_contamination as trial
from scripts.discovery import path_gradient as pg
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "db94d88b669927f849c47c8c788a196c08bbec359b492ff2fa43f9f5dba90333"
CELLS = (
    "all",
    "np250",
    "heavy550_notwin",
    "v13_C1",
    "v13_C2_np",
    "enveda-np-examples",
    "enveda-180",
    "gnps",
    "massbank",
)
REFERENCE = "independent"


def attach(role):
    require(
        role in trial.ROLES
        and trial.ROOT.absolute() == trial.ROOT.resolve()
        and not trial.LOCK.is_symlink()
        and data.digest(trial.LOCK) == PIN,
        "unsealed role",
    )
    proof, prices, orders = trial.release()
    require(proof == json.loads(trial.LOCK.read_bytes())["binding"], "altered issuer")
    run = trial.source.direct.event.trial(trial.source.MODEL)
    path = run.root / f"{role}_grade.json"
    require(data.digest(path) == pg.signed.GRADES[role], "unauthenticated grade")
    anchor = json.loads(path.read_bytes())
    owner = proof["roles"][role]["owners"]
    require(
        anchor["owners"] == owner
        and anchor["pin"] == trial.source.CONTROL
        and anchor["fit"] == trial.source.FIT,
        "incorrect raw response",
    )
    bank, layout, z, raw = judge.rank.open_all(role, *judge.judge.closure()[role])
    require(data.sha(bank.ids) == owner, "changed owners")
    del z
    labels = judge.judge.labels(bank, layout, raw)
    require(
        anchor["truth"] == data.sha(labels.truth_key) and anchor["family"] == data.sha(labels.family),
        "incorrect labels",
    )
    return prices[role], orders[role], labels, anchor


def losses(g, values, truth, rows):
    table = {}
    for key, z in values.items():
        outcome = pg.loss(pg.probabilities(g, z), truth)
        require(
            np.allclose(outcome[:, 2], rows[key]["nll"][truth.rows], atol=1e-10, rtol=0),
            "nonconserved likelihood",
        )
        if key not in ("hazard", "coupled", REFERENCE):
            require(
                np.allclose(table[REFERENCE][:, 1], outcome[:, 1], rtol=0, atol=1e-10),
                "different isomer likelihood",
            )
        table[key] = outcome
    return table


def shifts(family, table):
    names = [k for k in table if k != REFERENCE]
    matrix = np.column_stack([(table[k] - table[REFERENCE])[:, 0] for k in names])[:, :, None]
    ci, bands = pg.round_grade.intervals(family, matrix, draws=8192)
    return {
        k: dict(
            delta=float(matrix[:, j, 0].mean()), ci95=ci[j, 0].tolist(), simultaneous95=bands[j, 0].tolist()
        )
        for j, k in enumerate(names)
    }


def compare(mask, rows, truth, table):
    """Credit the original rank treatment and track agreement with fixed prior."""
    answered = mask[truth.rows]
    covered = mask & rows[REFERENCE]["match"]
    k2 = rows[REFERENCE]
    prior = rows["fixed"]
    gains = mask & (k2["rank"] == 1) & (prior["rank"] != 1)
    lost = mask & (k2["rank"] != 1) & (prior["rank"] == 1)
    answers = {}
    for k, x in rows.items():
        ok = x["rank"] == 1
        mean = table[k][answered].mean(0).tolist() if answered.any() else None
        answers[k] = dict(
            rr=float(x["rr"][mask].mean()),
            first=float(x["first"][mask].mean()),
            within=float(x["within"][mask].mean()),
            ties=int((mask & (k2["within"] != x["within"])).sum()),
            wrong_group=int((covered & ~x["correct_group"]).sum()),
            cost=mean,
            over_five=int((table[k][answered, 0] > 5).sum()),
            rescued=int((mask & ok & (k2["rank"] != 1)).sum()),
            spoiled=int((mask & ~ok & (k2["rank"] == 1)).sum()),
            preserves=int((gains & ok).sum()),
            repairs=int((lost & ok).sum()),
            changed=int((mask & (x["top"] != k2["top"])).sum()),
        )
    return dict(
        n=int(mask.sum()),
        retained=int(answered.sum()),
        vs_fixed_gains=int(gains.sum()),
        vs_fixed_losses=int(lost.sum()),
        scores=answers,
    )


def run(role, scope):
    prices, menus, labels, anchor = attach(role)
    reports = {}
    credits = {}
    pairs = []
    for policy in trial.POLICIES:
        menu = menus[policy]
        target = judge.grade.target_slots(menu, labels)
        offer = prices[policy]
        rows = judge.common.outcomes(offer, menu, target)
        g = pg.geometry(menu.groups)
        truth = pg.answers(g, target)
        table = losses(g, offer, truth, rows)
        nll = shifts(labels.family[truth.rows], table)
        before = pg.probabilities(g, menu.scores)
        after = pg.probabilities(g, offer[REFERENCE])
        cells = {k: v for k, v in labels.cells.items() if k in CELLS}
        cells.update(changed=before.top != after.top, unchanged=before.top == after.top)
        details = {k: compare(v, rows, truth, table) for k, v in cells.items() if v.any()}
        reports[policy] = dict(formula_deltas=nll, cells=details)
        for key, v in rows.items():
            name = policy + "." + key
            credits[name] = v["rr"]
            if key != REFERENCE:
                pairs.append((name, policy + "." + REFERENCE))
    points, bands = judge.common.intervals(role, labels.family, labels.cells, credits, pairs)
    for policy in trial.POLICIES:
        for k in (REFERENCE, "coupled", "hazard"):
            name = policy + "." + k
            require(abs(anchor["prices"][name] - points[name]) < 1e-11, "wrong raw control")
    result = dict(
        prices=points,
        comparisons=bands,
        summary=reports,
        levels=pg.LEVELS,
        owners=anchor["owners"],
        truth=anchor["truth"],
        family=anchor["family"],
        reference=pg.signed.GRADES[role],
        grader=data.digest(__file__),
        issue=PIN,
    )
    pg.signed.k1.publish(trial.ROOT / role, role, scope, result)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("role", choices=list(trial.ROLES))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(args.parse_args().role, scope)
