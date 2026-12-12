"""Reuse both signed 40832 controls and authenticate every new decision."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import charge_flux_prices as prior
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import product_site_issue as issue
from scripts.discovery.refit_model_data import digest, require, sha

TRIAL = "product_site_issue"
ROOT = event.ROOT / TRIAL
REFERENCE = "e28f10d34cf3b7dcd2a2812b483f4aa37db26d39a580b07d2de28ebe625abe66"
PAIRS = (
    ("routed", "flux"),
    issue.PRIMARY,
    *(("routed", "routed_" + mode) for mode in issue.TRAIN.model.CONTROLS),
    ("routed", "scalar"),
    ("marginal", "flux"),
)
COMPARISONS = tuple((f"{p}.{a}", f"{p}.{b}") for p in direct.POLICIES for a, b in PAIRS) + tuple(
    (f"products.{a}", f"full.{a}") for a in (*issue.TRAIN.ARMS, "flux")
)


def calibrated(reports):
    require(tuple(reports) == issue.TRAIN.ARMS, "mixed site models")
    values = {k: tuple(v["calibration"]) for k, v in reports.items()}
    require(all(0 < a < 1 and 0 < b < 1 and w == 0 for a, b, w in values.values()), "unexpected overlap")
    return {k: values[k.partition("_")[0]] for k in issue.ARMS}


def release(fit, raw):
    trial = event.trial(TRIAL)
    require(event.arms(trial) == issue.ARMS and trial.PRIMARY == issue.PRIMARY, "different arms")
    effects, certificate = direct.load(trial, fit, raw)
    coeff = calibrated(event.event_fit.verify(trial.TRAIN, fit)["reports"])
    old, witness = prior.load(REFERENCE)
    outputs, reports = {}, {}
    for role in event.ROLES:
        menus, controls, owners = old.pop(role)
        current = certificate["reports"][role]
        require(current["owners"] == owners, "changed measurements")
        scores, report = {}, {}
        for policy, m in menus.items():
            require(current["rows"][policy] == sha(m.sid), "changed candidate axis")
            base = witness["reports"][role]["policies"][policy]
            value = {k: controls[policy][k] for k in ("flux", "scalar")}
            require(all(sha(v) == base["scores"][k] for k, v in value.items()), "reference drift")
            checks = {}
            for k, field in zip(issue.ARMS, effects[role][policy], strict=True):
                x = field.astype(np.float64)
                z = prior.anchor.prior.correction.price(m.groups, m.weighted, m.scores, x, coeff[k])
                checks[k] = prior.anchor.prior.audit(m, x, z, coeff[k])
                value[k] = z
            require(set(value) == {k for pair in PAIRS for k in pair}, "incomplete decision set")
            scores[policy] = value
            report[policy] = dict(
                sid=sha(m.sid),
                groups=sha(m.groups),
                scores={k: sha(v) for k, v in value.items()},
                checks=checks,
            )
        reports[role] = dict(owners=owners, policies=report)
        outputs[role] = menus, scores, owners
    return outputs, dict(
        schema="casmi.discovery.product_site.v1",
        issuer=digest(__file__),
        fit=fit,
        raw=raw,
        reference=REFERENCE,
        reports=reports,
        coefficients={k: list(v) for k, v in coeff.items()},
        pairs=[list(k) for k in COMPARISONS],
        sources={
            m.__name__: digest(m.__file__)
            for m in (prior, event, direct, issue, event.event_fit, prior.anchor.prior)
        },
        allow_promotion=False,
    )


def load(pin):
    path = ROOT / "prices.json"
    require(path.absolute() == path.resolve() and digest(path) == pin, "unsigned prices")
    expected = json.loads(path.read_bytes())["proof"]
    outputs, proof = release(expected["fit"], expected["raw"])
    require(proof == expected, "changed site scores")
    return outputs, proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("raw")
    args = parser.parse_args()
    with usage.Scope() as scope:
        _, proof = release(args.fit, args.raw)
    path = ROOT / "prices.json"
    summary = dict(proof=proof, scope=scope.report(), usage=usage.process())
    with path.open("x") as f:
        json.dump(summary, f, allow_nan=False, indent=2)
    print(digest(path), summary["scope"], summary["usage"])
