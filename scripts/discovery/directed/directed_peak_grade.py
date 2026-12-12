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
from scripts.discovery import directed_peak_issue as issue
from scripts.discovery.peak_graph_grade import analyze, cell
from scripts.discovery.refit_model_data import digest, require, sha

CONTRASTS = (("reader", "scalar"), ("reader", "no_sites"), ("reader", "no_power"), ("reader", "matched"))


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


def diversity(role, m, y, scores):
    """Truth vs highest-priced other same-formula drawing, scalar ties by menu order."""
    scalar = scores["scalar"]
    root = issue.ROOT / role
    path = issue.ROOT / "held.json"
    require(digest(path) == issue.inputs.PINS["held"], "different contacts")
    doc = json.loads(path.read_bytes())["values"][role]
    require(all(digest(root / name) == doc[name] for name in ("count", "order", "state")), "changed contacts")
    order = np.fromfile(root / "order", dtype=np.int32)
    require(np.array_equal(order, np.arange(len(y))), "noncanonical held ordering")
    n = len(order)
    codes = np.memmap(root / "count", dtype=np.int8, mode="r", shape=(n, 128, 96, 2))
    states = np.memmap(root / "state", dtype=np.int8, mode="r", shape=(doc["states"], 16))
    idx = np.arange(n)
    t = np.clip(y, 0, 127)
    others = m.valid & (m.groups == m.groups[idx, t, None]) & (np.arange(128) != t[:, None])
    chosen = np.flatnonzero((y >= 0) & (y < 128) & others.any(1))
    rival = np.where(others, scalar, -np.inf).argmax(1)
    count = np.count_nonzero(codes, axis=(2, 3))
    offset = count.cumsum().reshape(count.shape) - count

    def read(slot):
        j = slot[chosen]
        c = codes[chosen, j]
        live = c.reshape(len(j), -1) > 0
        address = live.cumsum(1) + offset[chosen, j, None] - 1
        word = states[np.where(live, address, 0)].reshape(*c.shape, 16)
        return c, word

    a, x = read(t)
    b, z = read(rival)
    same = (a == b).all(2) & (a > 0).any(2)
    diff = same & (x != z).any((2, 3))
    margin = scalar[chosen, t[chosen]] - scalar[chosen, rival[chosen]]

    change = scores["reader"] - scores["matched"]
    gain = change[chosen, t[chosen]] - change[chosen, rival[chosen]]

    def summarize(sel):

        return dict(
            mean_gain=float(gain[sel].mean()),
            mean_abs_gain=float(abs(gain[sel]).mean()),
            n=int(sel.sum()),
            same=int(same[sel].sum()),
            different=int(diff[sel].sum()),
            n_same=int(same[sel].any(1).sum()),
            n_different=int(diff[sel].any(1).sum()),
        )

    return dict(
        all=summarize(np.ones(len(chosen), bool)),
        strictly_lower=summarize(margin < 0),
        strictly_higher=summarize(margin > 0),
        ties=int((margin == 0).sum()),
    )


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
        diversity=diversity(role, m, y, scores),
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
