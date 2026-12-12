"""Exposed diagnostic after both physical and calibrated transfer decisions are signed."""

from __future__ import annotations

import argparse
import json

from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import deployment_regate_reader_grade as report
from scripts.discovery import observed_objective_grade as conditional
from scripts.discovery import prospective_regate_grade as comparison
from scripts.discovery import regate_innovation_prices as trial
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "83ab54096a3b0cf9ee0e703b08e9097496d91fd17f62986dc1db0147e5dd5fca"
PRIOR = dict(
    history="069c35102800a3dc763c7dea2b0d28c1b6ad6fb8cb0dc5533e9c7c1428610072",
    prospective="b4843614b785deb978b21f099c2bb7d87c4ce1b95da7a368a84c4e06f648ca09",
)
ORIGINAL = dict(
    history="c49aee7184b4815d8867f06c87d3e609ed6135ed437e3ca3d72500608e245363",
    prospective="042b3df856c79a0840557faa31a223a2ac46cb1f6da7bd4393d8b772a647d64d",
)
judge = report.judge
ROOT = trial.source.ROOT


def attach(role, owner):
    """Open only the exposed roles and previously certified answer mapping."""
    require(role in trial.source.ROLES, "unsupported population")
    prior = json.loads(rel_issue._read(trial.reference.ROOT / (role + "_grade.json"), PRIOR[role], 8 << 20))
    old = json.loads(rel_issue._read(trial.legacy.ROOT / (role + "_grade.json"), ORIGINAL[role], 16 << 20))
    anchor = json.loads(
        rel_issue._read(
            trial.source.reader.context.ROOT / role / "report.json", comparison.CONTROL[role], 4 << 20
        )
    )
    require(
        prior["pin"] == trial.REFERENCE
        and prior["control"] == comparison.CONTROL[role]
        and old["grade_pin"] == trial.ORIGINAL
        and old["fit"] == trial.source.FIT
        and old["raw"] == trial.source.RAW
        and anchor["owners"] == owner == old["owner"]
        and anchor["issuer"] == trial.reference.READER
        and anchor["density"] == trial.reference.SHIFT
        and anchor["allow_evaluation"] is False
        and all(prior[k] is v for k, v in trial.reference.BOUNDS.items()),
        "inconsistent exposed comparison",
    )
    bank, layout, z, original = judge.rank.open_all(role, *judge.judge.closure()[role])
    del z
    require(sha(bank.ids) == owner, "wrong raw owners")
    labels = judge.judge.labels(bank, layout, original)
    require(
        sha(labels.truth_key) == anchor["truth"] and sha(labels.family) == anchor["family"],
        "different historical or prospective assignments",
    )
    return labels, prior, old


def evidence(labels, view, concentrate):
    m, scenarios = view
    slot = judge.grade.target_slots(m, labels)
    masks = report.previous.baseline.strata(labels)
    out, details, mode = {}, {}, {}
    retained = {}
    lls = {}
    for offset, z in scenarios.items():
        rows = judge.common.outcomes(z, m, slot)
        loss = report.costs.costs(m, z, slot, rows)
        if concentrate:
            mode[offset] = report.concentration(m, slot, rows, loss)
        for key, row in rows.items():
            name = offset + "." + key
            out[name] = row["rr"]
            details[name] = {k: report.profile(row, loss[key], mask) for k, mask in masks.items()}
            retained[name] = row["match"]
            lls[name] = loss[key]
    return out, details, mode, retained, lls


def verify(points, prior, old):
    for arm in trial.ARMS:
        for shift in trial.OFFSETS:
            for key, mode in trial.CONTROLS.items():
                expected = prior["rr"][f"{arm}.like.{shift}.{mode}"]
                require(abs(points[f"{arm}.{shift}.{key}"] - expected) < 1e-12, "different 40503/04 anchor")
    for key in {name for pair in trial.PAIRS for name in pair}:
        require(
            abs(points["structure.none." + key] - old["prices"]["products." + key]) < 1e-12,
            "different original products",
        )


def run(role, scope):
    views, doc = trial.load(PIN)
    labels, prior, old = attach(role, doc["owners"][role])
    rr, stats, concentration = {}, {}, {}
    for arm, view in views[role].items():
        points, details, groups, selected, loss = evidence(labels, view, True)
        rr.update({arm + "." + k: z for k, z in points.items()})
        stats[arm] = details
        concentration[arm] = groups
        if arm == "balanced":
            pairs = [(f"{d}.{a}", f"{d}.{b}") for d in trial.OFFSETS for a, b in trial.PAIRS]
            conditional_nll = conditional.intervals(labels.family, selected["D.scalar"], loss, pairs)
    prices, intervals = judge.common.intervals(role, labels.family, labels.cells, rr, trial.families())
    verify(prices, prior, old)
    result = dict(
        prices=prices,
        contrasts=intervals,
        primary=intervals[trial.PRIMARY],
        conditional=conditional_nll,
        strata=stats,
        concentration=concentration,
        grader=digest(__file__),
        issue=PIN,
        projection=doc["binding"]["projection"],
        prior=PRIOR[role],
        original=ORIGINAL[role],
        scope_owners=doc["owners"][role],
        family=sha(labels.family),
        truth=sha(labels.truth_key),
        draws=8192,
        coefficients=doc["coefficients"],
        caution="Exposed only, extra training contact may affect both roles.",
        **trial.reference.BOUNDS,
    )
    print("primary", result["primary"], flush=True)
    report.publication.publish(ROOT / role, role, scope, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=trial.source.ROLES)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(parser.parse_args().role, scope)
