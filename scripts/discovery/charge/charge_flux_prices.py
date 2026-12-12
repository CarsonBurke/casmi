"""Seal interventional charge prices and require exact replay of 40469."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import charge_flux_issue as issue
from scripts.discovery import trajectory_shift_prices as anchor
from scripts.discovery.refit_model_data import digest, require, sha

TRIAL = "charge_flux_issue"
ROOT = anchor.event.ROOT / TRIAL
PAIRS = (
    issue.PRIMARY,
    ("endpoint", "scalar"),
    ("flux", "endpoint"),
    *(("flux", "flux_" + mode) for mode in issue.TRAIN.charge_reader.CONTROLS),
    ("endpoint", "flux_unbound"),
)
COMPARISONS = tuple((f"{p}.{a}", f"{p}.{b}") for p in anchor.direct.POLICIES for a, b in PAIRS) + tuple(
    (f"products.{a}", f"full.{a}") for a in (*issue.TRAIN.ARMS, "scalar")
)


def calibration(fit, scalar):
    require(tuple(fit) == issue.TRAIN.ARMS, "unknown charge calibration")
    params = {name: tuple(row["calibration"]) for name, row in fit.items()}
    params["scalar"] = tuple(scalar)
    require(all(0 < a < 1 and 0 < b < 1 and w == 0 for a, b, w in params.values()), "bad overlap")
    return {k: params[k.partition("_")[0]] for k in issue.ARMS}


def release(fit, pin):
    event = anchor.event
    trial = event.trial(TRIAL)
    require(
        event.arms(trial) == issue.ARMS and {k for pair in PAIRS for k in pair} == set(issue.ARMS),
        "missing flux comparison",
    )
    raw, doc = anchor.direct.load(trial, fit, pin)
    previous = event.trial(anchor.prior.TRIAL)
    values, ref = anchor.direct.load(previous, issue.PARENT, anchor.CONTROL)
    tape = anchor.prior.ROOT / "prices.json"
    require(tape.absolute() == tape.resolve() and digest(tape) == anchor.ANCHOR, "changed scalar prices")
    old = json.loads(tape.read_bytes())["proof"]
    require(old["fit"] == issue.PARENT and old["raw"] == anchor.CONTROL, "incorrect scalar control")
    weights = calibration(anchor.event_fit.verify(trial.TRAIN, fit)["reports"], old["coefficients"]["scalar"])
    result, reports = {}, {}
    for role in event.ROLES:
        meta = doc["reports"][role]
        menus, beta = anchor.prior.menus(role, meta)
        frozen = old["reports"][role]
        require(meta["owners"] == frozen["owners"] == ref["reports"][role]["owners"], "different queries")
        scores, checks = {}, {}
        for p, m in menus.items():
            inc = raw[role][p]
            require(
                np.array_equal(
                    inc[issue.ARMS.index("scalar")], values[role][p][event.arms(previous).index("scalar")]
                ),
                "scalar response changed",
            )
            arms, audit = {}, {}
            for name, x in zip(issue.ARMS, inc, strict=True):
                physical = x.astype(np.float64)
                args = m.groups, m.weighted, m.scores, physical, weights[name]
                arms[name] = anchor.prior.correction.price(*args)
                audit[name] = anchor.prior.audit(m, physical, arms[name], weights[name])
            refrow = frozen["policies"][p]
            hashes = {k: sha(v) for k, v in arms.items()}
            require(
                sha(m.sid) == refrow["rows"]
                and sha(m.groups) == refrow["groups"]
                and sha(m.weighted) == refrow["native"]
                and hashes["scalar"] == refrow["scores"]["scalar"],
                "changed menu or restored decision",
            )
            scores[p] = arms
            checks[p] = dict(scores=hashes, checks=audit, rows=sha(m.sid), groups=sha(m.groups))
        result[role] = menus, scores, meta["owners"]
        reports[role] = dict(policies=checks, owners=meta["owners"], beta=beta)
    proof = dict(
        schema="casmi.observed.charge_flux.v1",
        issuer=digest(__file__),
        anchor=anchor.ANCHOR,
        fit=fit,
        raw=pin,
        reports=reports,
        pairs=[list(k) for k in COMPARISONS],
        coefficients={k: list(v) for k, v in weights.items()},
        allow_promotion=False,
        sources={
            x.__name__: digest(x.__file__)
            for x in (
                anchor,
                anchor.prior,
                anchor.prior.correction,
                anchor.prior.native,
                anchor.prior.order,
                issue,
                event,
                anchor.event_fit,
                anchor.direct,
            )
        },
    )
    return result, proof


def load(pin):
    tape = ROOT / "prices.json"
    require(tape.absolute() == tape.resolve() and digest(tape) == pin, "changed decision")
    expected = json.loads(tape.read_bytes())["proof"]
    values, proof = release(expected["fit"], expected["raw"])
    require(proof == expected, "post-issue drift")
    return values, proof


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
    print(digest(path), proof["coefficients"], doc["scope"], doc["usage"])
