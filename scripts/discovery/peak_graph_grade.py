"""Compare sealed residual scores with tie credit and paired family uncertainty."""

import argparse
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    deployment_repeat_grade,
    observed_context_grade,
    observed_innovation_grade,
    round_grade,
)
from scripts.discovery import peak_graph_issue as issue
from scripts.discovery.refit_model_data import digest, require, sha

CONTRASTS = (("reader", "scalar"), ("reader", "no_sites"), ("reader", "no_marks"))


def open_all(pin):
    path = issue.ROOT / "issue.json"
    require(digest(path) == pin, "changed price tape")
    receipt = json.loads(path.read_bytes())
    require(
        receipt["program"] == digest(issue.__file__)
        and receipt["base"] == issue.BASE
        and tuple(receipt["arms"]) == issue.ARMS
        and receipt["marks"] == issue.inputs.PINS
        and receipt["fit"] == digest(issue.ROOT / "train.json"),
        "changed scoring inputs",
    )
    views = {}
    for role, menus, base, marks in issue.prior():
        locked = receipt["roles"][role]
        path = issue.ROOT / f"{role}.npz"
        require(locked["archive"] == digest(path) and locked["owners"] == marks["owners"], "changed roles")
        m = menus["products"]
        with np.load(path, allow_pickle=False) as archive:
            scores = archive["scores"]
            require(
                sha(scores) == locked["scores"]
                and np.array_equal(scores[0], base)
                and np.array_equal(archive["sid"], m.sid)
                and np.array_equal(archive["groups"], m.groups)
                and locked["rows"] == sha(m.sid)
                and locked["groups"] == sha(m.groups),
                "changed axes",
            )
        views[role] = (menus, dict(zip(issue.ARMS, scores, strict=True)), marks["owners"])
    require(tuple(views) == issue.ROLES, "missing panel")
    return views


def paired(rows, family, selected):
    names = ("within", "win", "structure")
    matrix = np.array(
        [[rows[a][field][selected] - rows[b][field][selected] for field in names] for a, b in CONTRASTS]
    ).transpose(2, 0, 1)
    low, simultaneous = round_grade.intervals(family[selected], matrix, draws=8192)
    return {
        a + " - " + b: {
            k: dict(
                delta=float(matrix[:, i, j].mean()),
                ci95=low[i, j].tolist(),
                simultaneous95=simultaneous[i, j].tolist(),
            )
            for j, k in enumerate(names)
        }
        for i, (a, b) in enumerate(CONTRASTS)
    }


def analyze(m, y, scores):
    rows = observed_context_grade.outcomes(scores, m, y)
    idx = np.arange(len(y))
    same = m.valid & (m.groups == m.groups[idx, np.minimum(y, 127), None])
    menu = SimpleNamespace(sid=np.where(same, m.sid, -1), groups=m.groups)
    within = observed_context_grade.outcomes({k: np.where(same, z, 0) for k, z in scores.items()}, menu, y)
    for arm, row in rows.items():
        require(np.array_equal(row["within"], within[arm]["rr"]), "conditional credit drift")
        row.update(win=within[arm]["first"], structure=within[arm]["nll"])
    return rows


def cell(rows, mask):
    hit = rows["scalar"]["match"] & mask
    out = dict(n=int(mask.sum()), retained=int(hit.sum()), measures={})
    for name, row in rows.items():
        out["measures"][name] = dict(
            **{key: float(row[key][mask].mean()) for key in ("rr", "first", "paid")},
            **{
                key: float(row[key][hit].mean()) if hit.any() else None
                for key in ("within", "win", "structure")
            },
            leaders_changed=int(((row["top"] != rows["scalar"]["top"]) & mask).sum()),
            improved=int(((row["rr"] > rows["scalar"]["rr"]) & mask).sum()),
            hurt=int(((row["rr"] < rows["scalar"]["rr"]) & mask).sum()),
        )
    return out


def grade(role, view):
    menus, scores, owners = view
    _, labels, _, _ = observed_innovation_grade.orders(role, view)
    m = menus["products"]
    y = observed_innovation_grade.matched.ladder.target_slots(m, labels)
    rows = analyze(m, y, scores)
    rr = {k: v["rr"] for k, v in rows.items()}
    points, ci = observed_context_grade.intervals(role, labels.family, labels.cells, rr, CONTRASTS)
    anchor = 0.545285 if role == "history" else 0.757743
    require(abs(points["scalar"] - anchor) < 0.000001, "different benchmark")
    masks = deployment_repeat_grade.strata(labels)
    selected = masks["all"] if role == "history" else masks["enveda-180"]
    selected = selected & rows["scalar"]["match"]
    strata = {k: cell(rows, mask) for k, mask in masks.items()}
    if role == "prospective":
        require(
            selected.sum() == 651
            and abs(rows["scalar"]["within"][selected].mean() - 0.907889377647442) < 1e-11,
            "different E180 control",
        )
    return dict(
        scores=points,
        contrasts=ci,
        conditional=paired(rows, labels.family, selected),
        strata=strata,
        target=sha(y),
        family=sha(labels.family),
        owners=owners,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    pin = parser.parse_args().pin
    with usage.Scope() as scope, threadpool_limits(limits=1):
        views = open_all(pin)
        results = {role: grade(role, view) for role, view in views.items()}
    out = dict(
        results=results, issue=pin, program=digest(__file__), scope=scope.report(), process=usage.process()
    )
    path = issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(digest(path), out["process"])
    for role, doc in results.items():
        print(role, doc["scores"], doc["contrasts"]["reader - scalar"], doc["conditional"]["reader - scalar"])
