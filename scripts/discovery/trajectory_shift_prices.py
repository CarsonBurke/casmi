"""Seal all directed shift prices and replay the scalar control before any labels."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import event_fit
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_innovation_prices as prior
from scripts.discovery import trajectory_shift_issue as issue
from scripts.discovery.refit_model_data import digest, require, sha

TRIAL = "trajectory_shift_issue"
ROOT = event.ROOT / TRIAL
CONTROL = "b6498e097c97ec8e5d0f8ccd0c5668ba9144fa805841d4d74c1a048fa9087df3"
ANCHOR = "77d3531cc7a1d6cbdaecb7842d09243997ea63e0d42c8e7deaaed1fe09eb8296"
PAIRS = (
    issue.PRIMARY,
    ("twelve", "six"),
    ("six", "scalar"),
    ("six", "six_erase"),
    ("twelve", "twelve_erase"),
    ("twelve", "twelve_near"),
    ("twelve", "twelve_reverse"),
)
COMPARISONS = tuple((f"{p}.{a}", f"{p}.{b}") for p in direct.POLICIES for a, b in PAIRS) + tuple(
    (f"products.{a}", f"full.{a}") for a in issue.PRIMARY
)


def calibration(reports, scalar):
    require(tuple(reports) == issue.TRAIN.ARMS, "missing trained horizon")
    values = {k: tuple(map(float, r["calibration"])) for k, r in reports.items()}
    values["scalar"] = scalar
    require(
        all(len(v) == 3 and 0 < v[0] < 1 and 0 < v[1] < 1 and v[2] == 0 for v in values.values()),
        "invalid scalar",
    )
    return {k: values[k.partition("_")[0]] for k in issue.ARMS}


def decide(m, effects, coeff):
    require(
        tuple(coeff) == issue.ARMS
        and effects.shape == (len(issue.ARMS), *m.scores.shape)
        and effects.dtype == np.float32
        and np.isfinite(effects).all()
        and not effects[:, ~m.valid].any(),
        "mixed physical responses",
    )
    values = {}
    checks = {}
    for (arm, fit), x in zip(coeff.items(), effects, strict=True):
        physical = x.astype(np.float64)
        output = prior.correction.price(m.groups, m.weighted, m.scores, physical, fit)
        checks[arm] = prior.audit(m, physical, output, fit)
        values[arm] = output
    return values, checks


def release(fit, pin):
    trial, previous = event.trial(TRIAL), event.trial(prior.TRIAL)
    require(
        event.arms(trial) == issue.ARMS
        and tuple(trial.PRIMARY) == issue.PRIMARY
        and tuple(prior.ORDER) == event.ROLES
        and {x for p in PAIRS for x in p} == set(issue.ARMS),
        "different conditional support",
    )
    tape, doc = direct.load(trial, fit, pin)
    old, control = direct.load(previous, issue.PARENT, CONTROL)
    prior.align.references(
        tape,
        issue.ARMS.index("scalar"),
        old,
        event.arms(previous).index("scalar"),
        control["reports"],
        doc["reports"],
    )
    del old
    path = prior.ROOT / "prices.json"
    require(path.absolute() == path.resolve() and digest(path) == ANCHOR, "changed reference prices")
    ancestor = json.loads(path.read_bytes())["proof"]
    scalar = prior.constants(event_fit.verify(previous.TRAIN, issue.PARENT))["scalar"]
    require(
        ancestor["fit"] == issue.PARENT
        and ancestor["raw"] == CONTROL
        and ancestor["coefficients"]["scalar"] == list(scalar),
        "different control",
    )
    coeff = calibration(event_fit.verify(trial.TRAIN, fit)["reports"], scalar)
    reports, result = {}, {}
    for role in event.ROLES:
        detail = doc["reports"][role]
        menus, beta = prior.menus(role, detail)
        policies, prices = {}, {}
        for policy, m in menus.items():
            prices[policy], checks = decide(m, tape[role][policy], coeff)
            scores = {k: sha(v) for k, v in prices[policy].items()}
            expected = ancestor["reports"][role]["policies"][policy]
            require(
                scores["scalar"] == expected["scores"]["scalar"]
                and sha(m.weighted) == expected["native"]
                and sha(m.sid) == expected["rows"]
                and sha(m.groups) == expected["groups"],
                "changed scalar",
            )
            policies[policy] = dict(scores=scores, checks=checks)
        result[role] = (menus, prices, detail["owners"])
        reports[role] = dict(owners=detail["owners"], beta=beta, policies=policies)
    proof = dict(
        schema="casmi.observed.shift1",
        issuer=digest(__file__),
        fit=fit,
        raw=pin,
        previous=CONTROL,
        anchor=ANCHOR,
        coefficients={k: list(v) for k, v in coeff.items()},
        pairs=[list(p) for p in COMPARISONS],
        reports=reports,
        allow_promotion=False,
        helpers={
            m.__name__: digest(m.__file__)
            for m in (
                issue,
                prior,
                prior.align,
                prior.correction,
                prior.native,
                prior.order,
                direct,
                event,
                event_fit,
            )
        },
    )
    return result, proof


def load(pin):
    path = ROOT / "prices.json"
    require(path.absolute() == path.resolve() and digest(path) == pin, "changed shift receipts")
    expected = json.loads(path.read_bytes())["proof"]
    result, proof = release(expected["fit"], expected["raw"])
    require(proof == expected, "changed post-issue decisions")
    return result, proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("raw")
    args = parser.parse_args()
    with usage.Scope() as scope:
        _, proof = release(args.fit, args.raw)
    path = ROOT / "prices.json"
    doc = dict(proof=proof, scope=scope.report(), usage=usage.process())
    with path.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print(digest(path), proof["coefficients"], doc["usage"], doc["scope"])
