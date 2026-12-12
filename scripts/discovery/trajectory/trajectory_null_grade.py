"""Exposed role-only comparison against signed K2 conditional and marginal decisions."""

from __future__ import annotations

import argparse
import json

from casmi import usage
from scripts.discovery import (
    path_contamination_grade as baseline,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    trajectory_null_prices as issue,
)
from scripts.discovery.refit_model_data import require

PIN = "dcf8634ca4048f0566fcd34f7ffe6d015414c94e9394c05f2fd9bcfa5fd6a001"
REF = {
    "history": "abf87713ddbd928caae020d67969caffed7ce3f2fd91f573a615bacd1ccba503",
    "prospective": "d3a8ad67b24433cc897592c44de5a626b3fe57ebf0b648e0e8eb100769baeb5e",
}
EARLY = {
    "history": "9df1fe49a7ef2b309216f99e6327702b026bf08b2f84979eb91664ebdf24e91d",
    "prospective": "0809caa1e46cace1b48ef5829b3457146abf4cf57a1ffe1f10972f112b7b14a0",
}


def comparisons():
    pairs = []
    for policy in issue.sample.POLICIES:
        x = policy + "."
        for alt in issue.ALTERNATIVES:
            pairs.append((x + alt, x + "independent"))
        for control in ("selected", "arithmetic", "four", "half", "fixed"):
            pairs.append((x + "center", x + control))
    pairs.extend(
        [
            ("products.center", "products.marginal"),
            ("ladder.center", "products.center"),
            ("ladder.center", "products.marginal"),
        ]
    )
    return pairs


def run(role, scope):
    require(role in REF and data.digest(issue.ROOT / "receipt.json") == PIN, "wrong raw release")
    issued = json.loads((issue.ROOT / "receipt.json").read_bytes())
    proof, policies, all_menus = issue.release()
    require(issued["binding"] == proof, "different registered response")
    source = issue.prior.ROOT / role / "report.json"
    early = issue.sample.path.ROOT / (role + "_grade.json")
    require(
        data.digest(source) == REF[role] and data.digest(early) == EARLY[role], "different baseline grade"
    )
    anchor = json.loads(source.read_bytes())
    alternate = json.loads(early.read_bytes())
    owner = proof["roles"][role]["owners"]
    judge = baseline.judge
    bank, layout, z, old = judge.rank.open_all(role, *judge.judge.closure()[role])
    require(owner == anchor["owners"] == alternate["owner"] == data.sha(bank.ids), "other roster")
    del z
    labels = judge.judge.labels(bank, layout, old)
    del bank, layout, old
    require(
        anchor["family"] == alternate["family"] == data.sha(labels.family)
        and anchor["truth"] == alternate["truth"] == data.sha(labels.truth_key),
        "changed answer system",
    )
    credits = {}
    summaries = {}
    for name, offer in policies[role].items():
        m = all_menus[role][name]
        target = judge.grade.target_slots(m, labels)
        rows = judge.common.outcomes(offer, m, target)
        g = baseline.pg.geometry(m.groups)
        answer = baseline.pg.answers(g, target)
        costs = baseline.losses(g, offer, answer, rows)
        nll = baseline.shifts(labels.family[answer.rows], costs)
        cells = {k: baseline.compare(c, rows, answer, costs) for k, c in labels.cells.items() if c.any()}
        summaries[name] = dict(formula_deltas=nll, cells=cells)
        for k, row in rows.items():
            credits[name + "." + k] = row["rr"]
    points, contrasts = judge.common.intervals(role, labels.family, labels.cells, credits, comparisons())
    for k in issue.CONTROLS:
        s = "products." + k
        require(abs(points[s] - anchor["prices"][s]) < 1e-12, "failed signed contamination reproduction")
    for name in issue.sample.POLICIES:
        require(
            abs(points[name + ".independent"] - alternate["prices"][name + "_independent"]) < 1e-12,
            "failed gate reproduction",
        )
    report = dict(
        role=role,
        owners=owner,
        truth=anchor["truth"],
        family=anchor["family"],
        issue=PIN,
        previous=[REF[role], EARLY[role]],
        graders=[data.digest(baseline.__file__), data.digest(__file__)],
        draws=8192,
        prices=points,
        contrasts=contrasts,
        summary=summaries,
        allow_promotion=False,
        process=usage.process(),
        scope=scope.report(),
    )
    path = issue.sample.ROOT / (role + "_grade.json")
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(role, data.digest(path), points, report["process"], report["scope"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=REF)
    a = parser.parse_args()
    with usage.Scope() as scope:
        run(a.role, scope)
