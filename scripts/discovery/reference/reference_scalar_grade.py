"""Open exposed labels only after verifying the calibrated reader and measured offers."""

import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_transfer_grade as metric
from scripts.discovery import reference_odds_grade as prior
from scripts.discovery import reference_scalar_issue as issue
from scripts.discovery import regate_innovation_grade as anchor
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "a1822d4c0307a2ffc2a4172ee5f9cea9ee07e804d1ebf28f731a4b79ee752dd0"
REFERENCE = dict(
    history="4aa81ec8f1b7548a85b3e9386474ce832c04a271a436c545d0b73030b84f1876",
    prospective="57cdf9aac0b535fb7f45335d35797ca870535a026c086848c7143892b3222d19",
)
PAIRS = tuple((k, "base") for k in issue.ARMS[1:]) + (
    ("direct", "late"),
    ("half", "direct"),
    ("half", "guarded"),
)


def restore(role, view, reports):
    key = role + "_" + view
    path = issue.ROOT / (key + ".npz")
    meta = reports[key]
    require(digest(path) == meta["sha"], "different score table")
    with np.load(path, allow_pickle=False) as f:
        x = SimpleNamespace(**dict(f))
    orders = issue.orders(x, x.raw, x.safe)
    require(
        tuple(orders) == issue.ARMS
        and meta["scores"] == {k: sha(v) for k, v in orders.items()}
        and sha(x.sid[:, : x.width]) == meta["sid"],
        "different product order",
    )
    return x, orders


def grade(role, views, doc):
    restored = {v: restore(role, v, doc["reports"]) for v in views}
    bank, layout, _, menus = issue.first.rank.open_all(role, *issue.first.census.PINS[role])
    path = anchor.ROOT / role / "report.json"
    require(digest(path) == REFERENCE[role], "unrecognized parent grade")
    reference = json.loads(path.read_bytes())
    require(
        reference["issue"] == issue.SCALAR
        and reference["scope_owners"] == sha(bank.ids)
        and all(doc["reports"][role + "_" + v]["owners"] == sha(bank.ids) for v in views),
        "wrong owners",
    )
    labels = prior.judge.labels(bank, layout, menus)
    require(
        sha(labels.truth_key) == reference["truth"] and sha(labels.family) == reference["family"],
        "changed grade",
    )
    rr, details, contrasts = {}, {}, []
    for view, (m, orders) in restored.items():
        if view == "strict":
            require(not (labels.truth_key[m.owner] == m.identity).any(), "forbidden contact")
            available = np.zeros(len(bank.ids), bool)
        else:
            available, _ = prior.support(view, labels, bank.ids)
        rows = {}
        for arm, z in orders.items():
            n = m.width if arm in ("base", "late") else z.shape[1]
            menu = SimpleNamespace(**{k: getattr(m, k)[:, :n] for k in ("positions", "groups", "sid")})
            require(np.array_equal(np.isfinite(z[:, :n]), menu.sid >= 0), "invalid support")
            rows[arm] = metric.outcome(
                menu, metric.target_slots(menu, labels), np.where(menu.sid >= 0, z[:, :n], 0.0)
            )
            key = view + "." + arm
            rr[key] = rows[arm]["rr"]
        require(np.array_equal(rr[view + ".base"], rr[role + ".base"]), "changed control")
        masks = {
            k: x
            for k, x in labels.cells.items()
            if k
            in (
                "all",
                "tims",
                "np250",
                "enveda-180",
                "enveda-np-examples",
                "gnps",
                "massbank",
                "train_and_v13_clear",
                "v13_C1",
                "c3",
            )
        }
        masks.update(available=available, absent=~available, below=available & ~rows["base"]["match"])
        details[view] = {k: prior.summary(rows, x) for k, x in masks.items() if x.any()}
        contrasts.extend((view + "." + a, view + "." + b) for a, b in PAIRS)
    points, ci = common.intervals(role, labels.family, labels.cells, rr, contrasts)
    require(
        abs(points[role + ".base"] - reference["prices"]["balanced.D.scalar"]) < 1.0e-12, "wrong baseline"
    )
    print(role, points, flush=True)
    return dict(
        points=points,
        intervals=ci,
        details=details,
        family=sha(labels.family),
        draws=8192,
        families=len(np.unique(labels.family)),
        owners=sha(bank.ids),
    )


def run():
    path = issue.ROOT / "receipt.json"
    require(digest(path) == PIN, "different release")
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == issue.binding(), "issuer mismatch")
    reports = {r: grade(r, v, doc) for r, v in issue.VIEWS.items()}
    return dict(issuer=PIN, grader=digest(__file__), reports=reports, allow_promotion=False)


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    path = issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(digest(path), result["scope"], result["process"])
