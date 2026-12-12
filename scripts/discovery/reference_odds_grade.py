"""Exposed diagnostic only. Grade after authenticating all physical decisions."""

import argparse
import json
from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from casmi import usage
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_transfer_grade as metric
from scripts.discovery import raw_references, raw_references_alternate, round_grade, system_grade
from scripts.discovery import reference_odds_issue as issue
from scripts.discovery.refit_model_data import digest, require, sha

PAIRS = (("p04", "base"), ("p01", "base"), ("p15", "base"), ("late04", "base"), ("p04", "late04"))
OUTPUT = issue.fit.ROOT / "comparison.json"
REFERENCE = {"history": 0.34799030344760745, "prospective": 0.5486792117786303}


def bootstrap(role, labels, outcomes):
    scores = {k: a["rr"] for k, a in outcomes.items()}
    if role == "history":
        cells = {k: labels.cells[k] for k in ("all", "v13_C1C2", "c3")}
        return system_grade.intervals(labels.family, cells, scores, PAIRS, draws=8192)
    require(role == "prospective", "no unknown outcomes")
    effects = np.column_stack([scores[a] - scores[b] for a, b in PAIRS])
    point, joint = round_grade.intervals(labels.family, effects[:, :, None], draws=8192)
    return dict(
        scores=dict(exact={k: float(v.mean()) for k, v in scores.items()}),
        contrasts={
            f"{a} - {b}": dict(
                exact=dict(
                    delta=float(effects[:, j].mean()),
                    ci95=point[j, 0].tolist(),
                    simultaneous95=joint[j, 0].tolist(),
                )
            )
            for j, (a, b) in enumerate(PAIRS)
        },
        draws=8192,
        n_families=len(np.unique(labels.family)),
    )


def support(view, labels, ids):
    x = (
        raw_references_alternate.load(issue.ALTERNATE)
        if view == "alternate"
        else raw_references.load(view, issue.BASE)
    )
    require(np.array_equal(x["ids"], ids), "reference axis mismatch")
    exact = x["key"] == labels.truth_key[x["owner"]]
    have = np.zeros(len(ids), bool)
    have[x["owner"][exact]] = True
    at = np.zeros(len(ids), bool)
    at[x["owner"][exact & (np.diff(x["off"])[x["link"]] > 0)]] = True
    require((~at | labels.cells["offered"]).all(), "unapproved exact access")
    if view == "history":
        require(not have[~labels.cells["v13_C1"]].any(), "masked held key")
    if view == "prospective":
        require(not have.any(), "FIT control contamination")
    return have, at


def summary(rows, mask):
    base = rows["base"]
    out = {}
    for name, r in rows.items():
        added = mask & r["match"] & ~base["match"]
        delta = r["rr"] - base["rr"]
        out[name] = dict(
            rr=float(r["rr"][mask].mean()),
            first=float(r["first"][mask].sum()),
            paid=float(r["paid"][mask].sum()),
            retained=int(r["match"][mask].sum()),
            gained=int(added.sum()),
            gained_first=float(r["first"][added].sum()),
            lost=int((mask & ~r["match"] & base["match"]).sum()),
            improved=int((mask & (delta > 0)).sum()),
            harmed=int((mask & (delta < 0)).sum()),
            upside=float(np.maximum(delta[mask], 0).sum()),
            downside=float(np.minimum(delta[mask], 0).sum()),
        )
    return {"n": int(mask.sum()), "arms": out}


def grade_view(view, role, ids, old, y, labels):
    available, admitted = support(view, labels, ids)
    accepted = expit(y["total"] + issue.model.logit(0.04)) >= 0.5
    menus = {"base": old}
    for j, arm in enumerate(issue.PROB):
        menus[arm] = SimpleNamespace(**{k: y[k][j] for k in ("sid", "scores", "positions", "groups")})
    rows = {k: metric.outcome(m, metric.target_slots(m, labels), m.scores) for k, m in menus.items()}
    intervals = bootstrap(role, labels, rows)
    require(abs(intervals["scores"]["exact"]["base"] - REFERENCE[role]) < 1.0e-12, "expected signed baseline")
    if role == "history":
        groups = ("all", "v13_C1", "v13_C2", "c3", "np250", "outside")
    else:
        groups = (
            "all",
            "train_and_v13_clear",
            "tims",
            "gnps",
            "massbank",
            "enveda-180",
            "enveda-np-examples",
        )
    cells = {k: labels.cells[k] for k in groups if k in labels.cells}
    cells.update(
        supported=available,
        admitted=admitted,
        unsupported=~available,
        accepted=accepted,
        false_access=accepted & ~available,
        recoverable=admitted & ~rows["base"]["match"],
        post_cut=admitted & rows["base"]["match"],
    )
    table = {k: summary(rows, m) for k, m in cells.items() if m.any()}
    opportunity = {
        k: dict(
            n=int(m.sum()),
            with_key=int((m & available).sum()),
            with_slot=int((m & admitted).sum()),
            accepted_true=int((m & accepted & available).sum()),
            accepted_false=int((m & accepted & ~available).sum()),
            expected=float(expit(y["total"][m] + issue.model.logit(0.04)).sum()),
            represented=float(expit(y["represented"][m] + issue.model.logit(0.04)).sum()),
        )
        for k, m in cells.items()
        if m.any()
    }
    print(
        view,
        intervals["scores"]["exact"],
        intervals["contrasts"]["p04 - base"]["exact"],
        opportunity["all"],
        table["all"]["arms"]["p04"],
        flush=True,
    )
    return dict(families=sha(labels.family), intervals=intervals, table=table, opportunity=opportunity)


def grade(pin):
    require(not OUTPUT.exists(), "already graded")
    releases, closure = issue.load(pin)
    controls, doc = issue.orders.load(issue.CONTROL)
    for proof in closure["views"].values():
        require(proof["owners"] == doc["reports"][proof["role"]]["owners"], "incomplete decision closure")
    print("fully signed", pin, flush=True)
    outcomes = {}
    for role in ("history", "prospective"):
        bank, layout, _, menus = issue.rank.open_all(role, *issue.census.PINS[role])
        require(sha(bank.ids) == doc["reports"][role]["owners"], "different owner axes")
        labels = judge.labels(bank, layout, menus)
        for view in issue.VIEWS[role]:
            outcomes[view] = grade_view(view, role, bank.ids, controls[role]["full"], releases[view], labels)
    result = dict(pin=pin, reader=digest(__file__), exposures=outcomes, allow_promotion=False)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    print("report", digest(OUTPUT), usage.process(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        grade(parser.parse_args().pin)
    print(scope.report())
