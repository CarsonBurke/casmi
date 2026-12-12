"""Grade preregistered chemistry decompositions on exposed production competitions only."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import regate_mechanism as issue
from scripts.discovery import regate_mechanism_terms as terms
from scripts.discovery import regate_supplement_grade as baseline
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_data import digest, require, sha

PRICES = "32c26c1b215128b0569963da81633fa80e995afd6e5fab36d55953bd6f40a45f"
REPORTS = {
    "history": "8c1675e525bc4a20b117ff70be859a607248ce1ff9d81d3238dae5a146d32970",
    "prospective": "d127213aec6ad2ff8e8f81433845f1d2f677f8064650b6b7ff35f076d9b1c6d6",
}
CONTROL = dict(old="scalar", fixed="supplement_fit", actual="supplement")
prior = baseline.control
judge = prior.judge
report = prior.report


def attach(role, owner):
    require(role in issue.ROLES, "unsupported roster")
    record = json.loads(rel_issue._read(baseline.ROOT / role / "report.json", REPORTS[role], 2 << 20))
    require(
        record["issue"] == baseline.PIN == issue.PIN
        and record["grader"] == digest(baseline.__file__)
        and record["scope_owners"] == owner
        and all(record[k] is v for k, v in issue.trial.prior.reference.BOUNDS.items()),
        "wrong previous release",
    )
    labels, _ = baseline.attach(role, owner)
    require(
        record["family"] == sha(labels.family) and record["truth"] == sha(labels.truth_key),
        "different roster or answers",
    )
    return labels, record


def paired(values):
    """Return the two-order attribution for each factor using the frozen price substitutions."""
    output = dict(values)
    for a, b in issue.FACTORS:
        check = np.zeros_like(values["old"])
        for k, l in ((a, b), (b, a)):
            before = 0.5 * (values["old"] + values[l])
            after = 0.5 * (values["fixed"] + values[k])
            output["after_" + k], output["before_" + k] = after, before
            check += after - before
        require(
            np.allclose(check, values["fixed"] - values["old"], atol=1e-10, rtol=0), "inexact paired sums"
        )
    return output


def subset(fields, hit):
    return {k: float(x[hit].mean()) for k, x in fields.items()}


def rivalry(available, values, mask):
    valid = mask[available]
    if not valid.any():
        return dict(n=0)
    old = values["old_response"][valid]
    new = values["fixed_response"][valid]
    start = values["old"][valid]
    end = values["fixed"][valid]
    return dict(
        n=int(valid.sum()),
        gap=subset(values, valid),
        prior_opposed=int((values["prior"][valid] < 0).sum()),
        gate_opposed=int((values["gate"][valid] < 0).sum()),
        old_response_opposed=int((old < 0).sum()),
        fixed_response_opposed=int((new < 0).sum()),
        positive=int(((old < 0) & (new > 0)).sum()),
        negative=int(((old > 0) & (new < 0)).sum()),
        surpassed=int(((start < 0) & (end > 0)).sum()),
        behind=int(((start > 0) & (end < 0)).sum()),
    )


def explain(mask, data):
    if not mask.any():
        return {}
    rows = {}
    for level, block in data.items():
        stages = {k: subset(v, mask) for k, v in block["stages"].items()}
        rival = {k: rivalry(*pair, mask) for k, pair in block["rivals"].items()}
        extra = {k: subset(v, mask) for k, v in block["attribution"].items()}
        losses = block["stages"]["fixed"]["nll"] - block["stages"]["old"]["nll"]
        selected = losses[mask]
        rows[level] = dict(
            setup=subset(block["setup"], mask),
            stages=stages,
            rivals=rival,
            attribution=extra,
            improved=int((selected < -1e-9).sum()),
            worsened=int((selected > 1e-9).sum()),
            negative=float(np.minimum(selected, 0).sum()),
            positive=float(np.maximum(selected, 0).sum()),
            peak_loss=float(np.max(selected)),
            peak_gain=float(np.min(selected)),
        )
    return rows


def summarize(mask, owner, rr, losses, rows, data):
    selected = mask[owner]
    movement = {}
    for a, b in issue.PAIRS:
        entry = dict(rr=float((rr[a] - rr[b])[mask].mean()))
        if selected.any():
            for j, k in enumerate(("structure", "formula")):
                entry[k] = float((losses[a][j] - losses[b][j])[owner][selected].mean())
        movement[a + " - " + b] = entry
    reference = rows["old"]
    points = {}
    for k, row in rows.items():
        gain = mask & (row["rank"] == 1) & (reference["rank"] != 1)
        cost = mask & (row["rank"] != 1) & (reference["rank"] == 1)
        points[k] = dict(
            rr=float(row["rr"][mask].mean()),
            first=float(row["first"][mask].mean()),
            gained=int(gain.sum()),
            lost=int(cost.sum()),
            gained_other=int((gain & ~reference["correct_group"]).sum()),
            lost_other=int((cost & ~row["correct_group"]).sum()),
        )
    return dict(
        n=int(mask.sum()),
        retained=int(selected.sum()),
        points=points,
        effects=movement,
        levels=explain(selected, data),
    )


def run(role, scope):
    views, proof = issue.load(PRICES)
    m, g, axes, scores = views[role]
    del views
    source = proof["reports"][role]
    labels, anchor = attach(role, source["owner"])
    target = judge.grade.target_slots(m, labels)
    rows = judge.common.outcomes(scores, m, target)
    raw = report.costs.costs(m, scores, target, rows)
    owner, data, method = terms.measure(g, axes, target)
    for j, level in enumerate(("structure", "formula")):
        for k, stats in data[level]["stages"].items():
            if k in raw:
                require(
                    np.allclose(stats["nll"], raw[k][j][owner], rtol=0, atol=1e-9),
                    "partition disagrees with owner scores",
                )
    rr = paired({k: x["rr"] for k, x in rows.items()})
    ll = [paired({k: v[j] for k, v in raw.items()}) for j in (0, 1)]
    losses = {k: tuple(part[k] for part in ll) for k in rr}
    intervals = prior.conditional.intervals(labels.family, rows["old"]["match"], losses, issue.PAIRS)
    prices, comparisons = judge.common.intervals(role, labels.family, labels.cells, rr, issue.PAIRS)
    masks = report.previous.baseline.strata(labels)
    details = {k: summarize(mask, owner, rr, losses, rows, data) for k, mask in masks.items()}
    for k, code in CONTROL.items():
        require(abs(prices[k] - anchor["prices"][f"balanced.D.{code}"]) < 1e-12, "changed score")
        for tag, s in details.items():
            check = anchor["strata"]["balanced"]["D." + code][tag]
            require(
                s["retained"] == check["matched"] and s["points"][k]["rr"] == check["rr"], "different stratum"
            )
    changed = rr["fixed"] != rr["anchor"]
    result = dict(
        prices=prices,
        contrasts=comparisons,
        conditional=intervals,
        strata=details,
        method=method,
        geometry=source["geometry"],
        anchor_changes=int(changed.sum()),
        anchor_peak=float(np.max(abs(rr["fixed"] - rr["anchor"]))),
        issue=PRICES,
        baseline=REPORTS[role],
        owners=source["owner"],
        grader=digest(__file__),
        terms=digest(terms.__file__),
        family=sha(labels.family),
        truth=sha(labels.truth_key),
        draws=8192,
        caution="Post-admission support only. Production diagnostics, possible additional training contact.",
        **issue.trial.prior.reference.BOUNDS,
    )
    report.publication.publish(issue.ROOT / role, role, scope, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=issue.ROLES)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(parser.parse_args().role, scope)
