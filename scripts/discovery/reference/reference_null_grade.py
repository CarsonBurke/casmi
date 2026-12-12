"""Paired family reader of the pre-signed physical expansion."""

import json
from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import reference_null_issue as issue
from scripts.discovery import reference_odds_grade as prior
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "56b6c918869d4cff727895dc5a53145e5cac1382c476d779e48563c2d1681d5d"
CONTROL = {
    "history": (0.46283601475949404, 0.2671607265561457),
    "prospective": (0.6964448516304594, 0.5230698018107748),
}
PAIRS = (
    *((k, "base") for k in ("all", "union", "cross", "old", "low", "high", "conditional", "late")),
    *(("all", k) for k in ("late", "union", "old", "cross", "conditional")),
    ("transfer_ref", "transfer"),
)
OUTPUT = issue.fit.ROOT / "comparison.json"


def calibration(x, y, mask):
    p = expit(x[mask] + issue.model.logit(0.04))
    exact = y[mask]
    return dict(
        n=len(p),
        positive=int(exact.sum()),
        expected=float(p.sum()),
        accepted_correct=int(((p >= 0.5) & exact).sum()),
        accepted_wrong=int(((p >= 0.5) & ~exact).sum()),
        brier=float(np.mean((p - exact) ** 2)),
    )


def grade(view, y, labels, ids):
    available, admitted = prior.support(view, labels, ids)
    rows = {}
    for j, name in enumerate(issue.ARMS):
        menu = SimpleNamespace(**{k: y[k][j] for k in issue.FIELDS})
        slot = prior.metric.target_slots(menu, labels)
        rows[name] = prior.metric.outcome(menu, slot, menu.scores)
    required = (
        "all",
        "v13_C1",
        "v13_C2",
        "c3",
        "np250",
        "outside",
        "tims",
        "train_and_v13_clear",
        "gnps",
        "massbank",
        "enveda-np-examples",
        "enveda-180",
    )
    cells = {k: labels.cells[k] for k in required if k in labels.cells}
    accepted = expit(y["access"][:, 0] + issue.model.logit(0.04)) >= 0.5
    cells.update(
        supported=available,
        admitted=admitted,
        unsupported=~available,
        accepted=accepted,
        false_access=accepted & ~available,
        recoverable=admitted & ~rows["base"]["match"],
        already=admitted & rows["base"]["match"],
    )
    report = {}
    for k, mask in cells.items():
        if mask.any():
            report[k] = prior.summary(rows, mask)
            report[k]["availability"] = {
                name: calibration(y["access"][:, i], available, mask) for i, name in enumerate(issue.MODELS)
            }
    return {k: v["rr"] for k, v in rows.items()}, report


def run():
    require(not OUTPUT.exists(), "read already exists")
    releases, doc = issue.load(PIN)
    require(set(releases) == set(issue.VIEWS), "incomplete arms")
    for k in ("base", "transfer"):
        i = issue.ARMS.index(k)
        require(
            all(
                np.array_equal(releases["prospective"][col][i], releases["alternate"][col][i])
                for col in issue.FIELDS
            ),
            "changed physical controls",
        )
    print("decision closure", PIN, flush=True)
    reports = {}
    for role in issue.geometry.ROLES:
        bank, layout, _, menus = issue.first.rank.open_all(role, *issue.first.census.PINS[role])
        require(
            all(doc["reports"][v]["owners"] == sha(bank.ids) for v in issue.first.VIEWS[role]),
            "unbound owners",
        )
        labels = prior.judge.labels(bank, layout, menus)
        rr, table, pairs = {}, {}, []
        for view in issue.first.VIEWS[role]:
            scores, table[view] = grade(view, releases[view], labels, bank.ids)
            rr.update({f"{view}.{k}": v for k, v in scores.items()})
            pairs.extend((f"{view}.{a}", f"{view}.{b}") for a, b in PAIRS)
        if role == "prospective":
            pairs.append(("alternate.all", "prospective.all"))
        points, ci = common.intervals(role, labels.family, labels.cells, rr, pairs)
        require(
            all(
                abs(points[f"{role}.{k}"] - score) < 1e-12
                for k, score in zip(("base", "transfer"), CONTROL[role], strict=True)
            ),
            "deployed control replay drift",
        )
        reports[role] = dict(
            points=points,
            intervals=ci,
            draws=8192,
            families=len(np.unique(labels.family)),
            details=table,
            axis=sha(labels.family),
        )
        print(role, points, flush=True)
        for v in issue.first.VIEWS[role]:
            print(
                v,
                ci[f"{v}.all - {v}.base"],
                ci[f"{v}.all - {v}.late"],
                table[v]["all"]["availability"],
                flush=True,
            )
    result = dict(pin=PIN, reader=digest(__file__), reports=reports, allow_promotion=False)
    OUTPUT.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    print("signed", digest(OUTPUT), usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(scope.report())
