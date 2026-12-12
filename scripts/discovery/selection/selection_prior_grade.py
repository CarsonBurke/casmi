"""Score immutable selection policies on all exposed product-policy measurements."""

from __future__ import annotations

import json

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_completion_raw_k2_grade as writer
from scripts.discovery import selection_prior as issue
from scripts.discovery.refit_model_data import require
from scripts.discovery.round_grade import intervals

PIN = "3aa41a2e6190bbf25014d8e096fec10f705cc7e8f211b17a4d3987fa7f997388"
JUDGE = "5d8c9a4cebf6b8c490d5e8575c21315dbdba357a6b0a474f1db3acf4c33bc363"


def grade_keys():
    root = issue.order.ROOT
    identity = root / "grade.json"
    require(
        data.digest(identity) == JUDGE and identity.absolute() == identity.resolve(),
        "changed reference outcomes",
    )
    doc = json.loads(identity.read_bytes())
    path = root / "grade.npz"
    require(
        path.absolute() == path.resolve()
        and doc["pin"] == issue.ORDER
        and doc["reader"] == data.digest(writer.__file__)
        and data.digest(path) == doc["sha"],
        "incorrect grade projection",
    )
    with np.load(path, allow_pickle=False) as arrays:
        return {
            role: (
                {k.removeprefix(role + "_"): v for k, v in arrays.items() if k.startswith(role + "_")},
                doc["results"][role]["points"],
            )
            for role in issue.ROLES
        }


def losses(scores, truth, groups):
    active = truth & np.isfinite(scores)
    i, j = np.nonzero(active)
    x = scores[i]
    keep = groups[i] == groups[i, j, None]
    conditional = logsumexp(np.where(keep, x, -np.inf), axis=1)
    y = np.zeros((len(groups), 3))
    y[i, 0] = 1
    y[i, 1] = logsumexp(x, axis=1) - conditional
    y[i, 2] = conditional - x[np.arange(len(i)), j]
    return y


def summary(mask, family, y, cost, chain, controls):
    """Family simultaneous confidence intervals apply to all declared contrasts per cell."""
    compare = tuple((a, b) for a, b in controls.items() if a != b)
    merge = np.column_stack([y[a][:, 0] - y[b][:, 0] for a, b in compare])
    draws = np.unique(family[mask]).size
    if draws >= 2:
        ci, lim = intervals(family[mask], merge[mask, :, None], draws=8192)
    table = {}
    for k, arm in y.items():
        values = arm[mask]
        ref = y[controls[k]][mask]
        delta = values[:, 0] - ref[:, 0]
        count, f, s = cost[k][mask].sum(0)
        row = dict(
            rr=float(values[:, 0].mean()),
            first=int(values[:, 1].sum()),
            paid=int(values[:, 2].sum()),
            delta=float(delta.mean()),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            gained=int(((values[:, 1] > 0) & (ref[:, 1] == 0)).sum()),
            dropped=int(((values[:, 1] == 0) & (ref[:, 1] > 0)).sum()),
            reached=int(count),
            formula_nll=f / count if count else None,
            structure_nll=s / count if count else None,
            within_rr=float((arm[:, 0] + chain[k][:, 3])[mask].mean()),
        )
        if k != controls[k] and draws >= 2:
            j = compare.index((k, controls[k]))
            row.update(ci95=ci[j, 0].tolist(), simultaneous95=lim[j, 0].tolist())
        table[k] = row
    return dict(n=int(mask.sum()), families=int(draws), scores=table)


def assess(role, group, scores, reference):
    labels, previous = reference
    family = labels["family"]
    known = labels["known"]
    masks = {k.removeprefix("cell_"): v for k, v in labels.items() if k.startswith("cell_")}
    target = labels["target"]
    correct = labels["correct"]
    require(
        correct.shape == (len(family), 128)
        and group.shape == (len(family), 256)
        and (target <= 128).all()
        and (target >= 0).all()
        and masks["all"].all(),
        "bad historical axis",
    )
    truth = np.column_stack((np.arange(128) == target[:, None], correct))
    credits = {}
    controls = {}
    cost = {}
    chain = {}
    for prefix, width in (("writer", 256), ("catalogue", 128)):
        for mode, z in scores.items():
            name = prefix + "." + mode
            controls[name] = prefix + ".base"
            x, t, g = z[:, :width], truth[:, :width], group[:, :width]
            credits[name], chain[name] = writer.decompose(x, t, g, known)
            cost[name] = losses(x, t, g)
            require(np.isfinite(cost[name]).all(), "nonfinite scores")
    pairs = [(a, b) for a, b in controls.items() if a != b]
    rr = {k: v[:, 0] for k, v in credits.items()}
    prices, contrast = common.intervals(role, family, masks, rr, pairs)
    require(
        abs(prices["writer.base"] - previous[issue.WRITER]) < 1e-12
        and abs(prices["catalogue.base"] - previous["independent"]) < 1e-12,
        "different historical or raw baseline",
    )
    cell = {k: summary(v, family, credits, cost, chain, controls) for k, v in masks.items() if v.any()}
    return dict(prices=prices, contrasts=contrast, details=cell, draws=8192)


def grade():
    predictions, receipt = issue.load(PIN)
    labels = grade_keys()
    reports = {}
    for role in issue.ROLES:
        group, scores = predictions[role]
        reports[role] = assess(role, group, scores, labels[role])
        print(
            role, reports[role]["prices"], reports[role]["contrasts"][" - ".join(issue.PRIMARY)], flush=True
        )
    return dict(results=reports, pin=PIN, judge=JUDGE, program=data.digest(__file__), allow_promotion=False)


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = grade()
    report.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(data.digest(path), report["usage"], report["scope"])
