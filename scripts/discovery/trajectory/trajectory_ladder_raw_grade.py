"""Separate gate changes from local physical order using identical final logits."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import (
    observed_context_grade as common,
)
from scripts.discovery import (
    observed_issue_grade as judge,
)
from scripts.discovery import (
    observed_issue_rank as source,
)
from scripts.discovery import (
    observed_transfer_grade as grade,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    trajectory_ladder_raw_path as path,
)
from scripts.discovery.refit_model_data import require

REFERENCE = {
    "prospective": "28b4a1ca26be0b7b47a154397e570475d2bd5fa34ec798ef453874a8fb3be46e",
    "history": "1fe7677796a80ddcfdc38e7b3941d234760a968383c79671f4066cccfb5cf671",
}
PAIRS = (
    ("direct", "products"),
    ("ladder", "products"),
    ("ladder", "direct"),
    ("ladder", "reversed"),
    ("late_ladder", "late_direct"),
    ("late_ladder", "late_reversed"),
    ("direct", "late_direct"),
    ("ladder", "late_ladder"),
    ("ladder_independent", "products_independent"),
    ("ladder_coupled", "products_coupled"),
    ("ladder_independent", "ladder"),
    ("ladder_coupled", "ladder"),
    ("ladder_coupled", "ladder_independent"),
)
REACH = (("ladder", "direct"), ("direct", "products"), ("ladder", "products"))


def assess(menu, final, labels):
    rows = {}

    def add(name, inputs):
        m = menu[name]
        target = grade.target_slots(m, labels)
        rows.update(common.outcomes(inputs, m, target))

    for name in path.rank.POLICIES:
        inputs = {name: menu[name].gate}
        if name == "products":
            inputs.update({"late_" + k: v for k, v in zip(path.rank.issue.ARMS, menu["late"], strict=True)})
        if name in final:
            inputs.update({name + "_" + k: v for k, v in final[name].items()})
        add(name, inputs)
    return rows


def metrics(rows, cell):
    result = {}
    for key, x in rows.items():
        hit = x["match"] & cell
        result[key] = dict(
            retained=int(hit.sum()),
            firsts=int(np.sum((x["rank"] == 1) & cell)),
            paid_count=int(np.sum((x["ordered"] > 0) & cell)),
            nll=float(x["nll"][hit].mean()) if hit.any() else None,
            **{k: float(x[k][cell].mean()) for k in ("rr", "first", "paid", "within", "ordered", "oracle")},
        )
    return result


def changed(x, y, cell):
    """The new policy can gain by keeping a missed answer or changing its rivals."""
    both = x["match"] & y["match"]
    plus = x["match"] & ~y["match"]
    minus = ~x["match"] & y["match"]
    delta = x["rr"] - y["rr"]
    gain = np.maximum(delta, 0)
    loss = np.maximum(-delta, 0)

    def count(mask):
        return int(np.sum(mask & cell))

    def score(value, mask):
        return float((value * mask)[cell].mean())

    return dict(
        added=count(plus),
        removed=count(minus),
        shared=count(both),
        paid_added=count(plus & (x["rr"] > 0)),
        paid_removed=count(minus & (y["rr"] > 0)),
        first_added=count(plus & (x["rank"] == 1)),
        first_removed=count(minus & (y["rank"] == 1)),
        gained=count(delta > 0),
        lost=count(delta < 0),
        added_rr=score(gain, plus),
        removed_rr=score(loss, minus),
        shared_gain=score(gain, both),
        shared_loss=score(loss, both),
        delta=float(delta[cell].mean()),
    )


def reference(role, owner, labels, points):
    run = path.observed_event.trial("path_reader_issue")
    file = run.root / (role + "_grade.json")
    require(data.digest(file) == REFERENCE[role], "changed baseline")
    anchor = json.loads(file.read_bytes())
    require(
        anchor["owners"] == owner
        and anchor["pin"] == path.PRIOR
        and anchor["fit"] == path.FIT
        and anchor["family"] == data.sha(labels.family)
        and anchor["truth"] == data.sha(labels.truth_key)
        and all(abs(anchor["prices"]["products." + k] - points["products_" + k]) < 1e-12 for k in path.ARMS),
        "different reference outcome",
    )


def run(role, pin):
    require(role in REFERENCE, "development role only")
    menus, prices, spec, doc = path.load(pin)
    owner = spec["reports"][role]["owners"]
    bank, layout, z, old = source.open_all(role, *judge.closure()[role])
    require(data.sha(bank.ids) == owner, "different raw roster")
    del z
    labels = judge.labels(bank, layout, old)
    del bank, layout, old
    rows = assess(menus[role], prices[role], labels)
    rr = {k: v["rr"] for k, v in rows.items()}
    match = {k: v["match"].astype(np.float64) for k, v in rows.items() if k in path.rank.POLICIES}
    points, ci = common.intervals(role, labels.family, labels.cells, rr, PAIRS)
    reference(role, owner, labels, points)
    retention, reach = common.intervals(role, labels.family, labels.cells, match, REACH)
    previous = rows["products"]["match"]
    current = rows["ladder"]["match"]
    cells = dict(
        labels.cells,
        only_old=previous & ~current,
        only_ladder=current & ~previous,
        overlap=current & previous,
        neither=~current & ~previous,
        catalogue_visible=labels.visible,
        uncovered=labels.visible & ~labels.cells["offered"],
    )
    return dict(
        schema="casmi.discovery.gate-isolation.v1",
        pin=pin,
        role=role,
        owner=owner,
        menu=doc["binding"]["gate"],
        reference=REFERENCE[role],
        truth=data.sha(labels.truth_key),
        family=data.sha(labels.family),
        prices=points,
        contrasts=ci,
        retention=retention,
        reach=reach,
        draws=8192,
        details={
            k: dict(
                n=int(c.sum()),
                scores=metrics(rows, c),
                changes={a + " - " + b: changed(rows[a], rows[b], c) for a, b in PAIRS},
            )
            for k, c in cells.items()
            if c.any()
        },
        code=data.digest(__file__),
        allow_promotion=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=REFERENCE)
    p.add_argument("--pin", required=True)
    a = p.parse_args()
    with usage.Scope() as scope:
        doc = run(a.role, a.pin)
        doc.update(scope=scope.report(), process=usage.process())
        target = path.ROOT / (a.role + "_grade.json")
        with target.open("x") as f:
            json.dump(doc, f, allow_nan=False, indent=2)
        print("grade", data.digest(target), doc["prices"], doc["retention"], doc["process"], doc["scope"])


if __name__ == "__main__":
    main()
