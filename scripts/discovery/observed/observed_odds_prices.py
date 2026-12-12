"""Seal raw-reader and calibration transplants before the odds-allocation grade."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_innovation_prices as base
from scripts.discovery import observed_support_innovation as support
from scripts.discovery.refit_model_data import digest, require, sha

TRIAL = "odds_allocation_issue"
ROOT = base.event.ROOT / TRIAL
TRAINED = ("rank", "sharp", "winner")
ANCHORS = ("scalar", "angular")
ARMS = TRAINED + ANCHORS
PRIMARY = ("rank", "scalar")
PAIRS = (
    *((a, b) for b in ANCHORS for a in TRAINED),
    ("rank", "sharp"),
    ("rank", "winner"),
    ("scalar", "angular"),
    *((name, b) for a in TRAINED for name in (a + "_scalar", "scalar_" + a) for b in ("scalar", a)),
)
COMPARISONS = tuple((p + "." + a, p + "." + b) for p in base.direct.POLICIES for a, b in PAIRS) + tuple(
    ("products." + a, "full." + a) for a in PRIMARY
)


def calibration(current, previous):
    require(tuple(current["reports"]) == TRAINED, "different trained decisions")
    coeff = {k: tuple(map(float, r["calibration"])) for k, r in current["reports"].items()}
    coeff.update({k: tuple(previous["coefficients"][k]) for k in ANCHORS})
    require(
        coeff["angular"] == base.ZERO
        and all(len(v) == 3 and 0 <= v[0] <= 1 and 0 <= v[1] <= 1 and v[2] == 0 for v in coeff.values()),
        "invalid scalar corrections",
    )
    return coeff


def decisions(menu, physical, coeff):
    require(
        tuple(physical) == tuple(coeff) == ARMS
        and all(
            x.shape == menu.scores.shape
            and x.dtype == np.float32
            and np.isfinite(x).all()
            and not x[~menu.valid].any()
            for x in physical.values()
        ),
        "invalid physical corrections",
    )
    choices = {k: (k, k) for k in ARMS}
    for k in TRAINED:
        choices[k + "_scalar"] = (k, "scalar")
        choices["scalar_" + k] = ("scalar", k)
    require(set(choices) == {k for pair in PAIRS for k in pair}, "incomplete contrasts")
    values = {}
    audits = {}
    for name, (reader, source) in choices.items():
        effect = physical[reader].astype(np.float64)
        params = coeff[source]
        score = base.correction.price(menu.groups, menu.weighted, menu.scores, effect, params)
        audits[name] = dict(
            reader=reader,
            coefficients=source,
            **base.audit(menu, effect, score, params),
        )
        values[name] = score
    return values, audits


def raw_controls(fit, pin):
    path = base.ROOT / "prices.json"
    require(path.absolute() == path.resolve() and digest(path) == support.PIN, "changed canonical decision")
    old = json.loads(path.read_bytes())["proof"]
    trial = base.event.trial(TRIAL)
    require(
        base.event.arms(trial) == ARMS
        and tuple(trial.PRIMARY) == PRIMARY == PAIRS[0]
        and tuple(base.ORDER) == base.event.ROLES,
        "wrong allocation arms",
    )
    raw, doc = base.direct.load(trial, fit, pin)
    ancestor = base.event.trial(base.TRIAL)
    controls, ref = base.direct.load(ancestor, old["fit"], old["raw"])
    for k in ANCHORS:
        base.align.references(
            raw, ARMS.index(k), controls, base.event.arms(ancestor).index(k), ref["reports"], doc["reports"]
        )
    params = calibration(base.event_fit.verify(trial.TRAIN, fit), old)
    return raw, doc, old, params


def prepare(fit, pin):
    raw, doc, old, params = raw_controls(fit, pin)
    issued = {}
    reports = {}
    for role, detail in doc["reports"].items():
        menus, beta = base.menus(role, detail)
        reference = old["reports"][role]
        owner = detail["owners"]
        require(owner == reference["owners"] and beta == reference["beta"], "changed prior")
        signature = support.support(role, menus["products"], owner)
        values = {}
        policy = {}
        for name, m in menus.items():
            physical = dict(zip(ARMS, raw[role][name], strict=True))
            values[name], audits = decisions(m, physical, params)
            controls = reference["policies"][name]
            columns = dict(native=sha(m.weighted), rows=sha(m.sid), groups=sha(m.groups))
            hashes = {k: sha(v) for k, v in values[name].items()}
            require(
                all(v == controls[k] for k, v in columns.items())
                and all(hashes[k] == controls["scores"][k] for k in ANCHORS),
                "restored control price drift",
            )
            policy[name] = dict(
                **columns,
                scores=hashes,
                diagnostics=audits,
                physical={k: sha(v) for k, v in physical.items()},
            )
        scalar = raw[role]["products"][ARMS.index("scalar")]
        issued[role] = (menus, values, owner, signature, scalar)
        reports[role] = dict(owners=owner, beta=beta, signature=sha(signature), policies=policy)
    proof = dict(
        schema="casmi.observed.odds.v1",
        issuer=digest(__file__),
        raw=pin,
        fit=fit,
        control=support.PIN,
        coefficients={k: list(v) for k, v in params.items()},
        arms=list(ARMS),
        prior=base.ORDER,
        anchor=list(PRIMARY),
        pairs=[list(p) for p in COMPARISONS],
        reports=reports,
        helpers={
            m.__name__: digest(m.__file__)
            for m in (
                base,
                support,
                support.occupancy,
                base.correction,
                base.direct,
                base.event,
                base.event_fit,
                base.native,
                base.align,
                base.order,
            )
        },
        allow_promotion=False,
    )
    return issued, proof


def load(pin):
    path = ROOT / "prices.json"
    require(path.absolute() == path.resolve() and digest(path) == pin, "changed price release")
    frozen = json.loads(path.read_bytes())["proof"]
    issued, proof = prepare(frozen["fit"], frozen["raw"])
    require(frozen == proof, "post-issue drift")
    return issued, proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("raw")
    args = parser.parse_args()
    with usage.Scope() as scope:
        _, proof = prepare(args.fit, args.raw)
    report = dict(proof=proof, usage=usage.process(), scope=scope.report())
    path = ROOT / "prices.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), proof["coefficients"], report["scope"], report["usage"])
