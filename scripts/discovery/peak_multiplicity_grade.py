"""Compare sealed residual scores with tie credit and paired family uncertainty."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    deployment_repeat_grade,
    observed_context_grade,
    observed_innovation_grade,
    round_grade,
)
from scripts.discovery import directed_peak_grade as directed
from scripts.discovery import peak_multiplicity_issue as issue
from scripts.discovery.peak_graph_grade import analyze, cell
from scripts.discovery.refit_model_data import digest, require, sha

CONTRASTS = (("reader", "scalar"), ("reader", "directed"))


def open_all(pin):
    p = issue.ROOT / "issue.json"
    require(digest(p) == pin, "wrong multiplicity issue")
    doc = json.loads(p.read_bytes())
    require(
        doc["issuer"] == digest(issue.__file__)
        and doc["fit"] == digest(issue.ROOT / "train.json")
        and doc["control"] == issue.CONTROL,
        "different control",
    )
    views = {}
    for role, (menus, scores, owners) in directed.open_all(issue.CONTROL).items():
        path = issue.ROOT / f"{role}.npy"
        d = doc["roles"][role]
        m = menus["products"]
        require(
            d["owners"] == owners
            and d["rows"] == sha(m.sid)
            and d["groups"] == sha(m.groups)
            and d["digest"] == digest(path),
            "wrong multiplicity panel",
        )
        views[role] = (
            menus,
            dict(scalar=scores["scalar"], directed=scores["reader"], reader=np.load(path)),
            owners,
        )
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
