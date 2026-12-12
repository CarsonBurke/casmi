"""Seal conditional prices on complete raw menus before opening any reference labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import event_fit
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_innovation_prices as scalar
from scripts.discovery import trajectory_contrast_exposure as exposure
from scripts.discovery import trajectory_contrast_issue as issue
from scripts.discovery import trajectory_contrast_stability as stability
from scripts.discovery import trajectory_shift_prices as previous
from scripts.discovery.refit_model_data import digest, require, sha

TRIAL = "trajectory_contrast_issue"
ROOT = event.ROOT / TRIAL
OUTPUT = ROOT / "prices"
PREVIOUS = "b8e7af39193485becee76909a46dc224cca7e187744f8a15a76012592dc6302d"
ANCHOR = "146c5849504b717f3006979a20ca714e697dde6e2af815868213517bcfff70a4"
ARMS = issue.TRAIN.ARMS
PRIMARY = ("direct", "six")
PAIRS = (
    PRIMARY,
    ("exact", "six"),
    ("direct", "exact"),
    ("direct", "scalar"),
    ("exact", "scalar"),
    *((x, x + "_" + test) for x in ARMS for test in ("base", "reverse", "negative")),
    *((x + "_base", "six") for x in ARMS),
)
COMPARISONS = tuple((f"{p}.{a}", f"{p}.{b}") for p in direct.POLICIES for a, b in PAIRS) + tuple(
    (f"products.{a}", f"full.{a}") for a in (*ARMS, "six")
)


def coefficients(doc, reference):
    reports = doc["reports"]
    require(tuple(reports) == ARMS, "changed posterior arms")
    params = {k: tuple(map(float, reports[k]["calibration"])) for k in ARMS}
    for name in ("six", "scalar"):
        params[name] = tuple(reference["coefficients"][name])
    require(
        all(len(v) == 3 and 0 < v[0] < 1 and 0 < v[1] < 1 and v[2] == 0 for v in params.values()),
        "invalid scalar calibration",
    )
    return params


def decide(m, effects, labels, calibration, *, diagnose=False):
    exposure.verify(m, labels)
    require(
        effects.shape == (len(issue.ARMS), *m.scores.shape)
        and effects.dtype == np.float32
        and np.isfinite(effects).all()
        and not effects[:, ~m.valid].any(),
        "crossed physical support",
    )
    terms = dict(zip(issue.ARMS, effects, strict=True))
    scores, checks, drift = {}, {}, {}
    for name, params in calibration.items():
        key = name + "_base" if name in ARMS else name
        increment = terms[key].astype(np.float64)
        base = scalar.correction.price(m.groups, m.weighted, m.scores, increment, params)
        scores[key] = base
        checks[key] = scalar.audit(m, increment, base, params)
        if name in ARMS:
            delta = terms[name + "_ratio"]
            reverse = terms[name + "_reverse"]
            axis = labels[name]
            for suffix, signal in (("", delta), ("_reverse", reverse), ("_negative", -delta)):
                value = issue.TRAIN.classes.restore(base, signal, axis)
                scores[name + suffix] = value
                checks[name + suffix] = stability.verify(m.groups, base, signal, axis, value)
            if diagnose:
                drift[name] = stability.evaluate(m, increment, params, base, delta, axis, scores[name])
    require(set(scores) == {a for pair in PAIRS for a in pair}, "missing registered response")
    return scores, checks, drift


def axes(role, menus, owners, root, entry):
    path = root / (role + ".npz")
    if entry is None:
        bank = exposure.build(role, menus, owners)
        raw = {p + "_" + a: v for p, q in bank.items() for a, v in q.items()}
        with path.open("xb") as f:
            np.savez(f, **raw)
        entry = digest(path)
    else:
        require(path.absolute() == path.resolve() and entry == digest(path), "changed support partition")
        with np.load(path, allow_pickle=False) as f:
            require(
                tuple(f.files) == tuple(p + "_" + a for p in direct.POLICIES for a in ARMS),
                "different classes",
            )
            bank = {p: {a: f[p + "_" + a] for a in ARMS} for p in direct.POLICIES}
    return bank, entry


def release(fit, pin, root, *, audit=None):
    trial = event.trial(TRIAL)
    ancestor = event.trial(previous.TRIAL)
    require(
        event.arms(trial) == issue.ARMS and (PRIMARY[0] + "_ratio", PRIMARY[1]) == issue.PRIMARY,
        "unexpected conditional treatment",
    )
    path = previous.ROOT / "prices.json"
    require(path.absolute() == path.resolve() and digest(path) == ANCHOR, "changed six reference")
    ref = json.loads(path.read_bytes())["proof"]
    require(ref["fit"] == issue.PARENT and ref["raw"] == PREVIOUS, "different previous exposure")
    values, current = direct.load(trial, fit, pin)
    old, prior = direct.load(ancestor, issue.PARENT, PREVIOUS)
    for name in ("six", "scalar"):
        scalar.align.references(
            values,
            issue.ARMS.index(name),
            old,
            event.arms(ancestor).index(name),
            prior["reports"],
            current["reports"],
        )
    del old
    coeff = coefficients(event_fit.verify(trial.TRAIN, fit), ref)
    result, report, perturbations = {}, {}, {}
    for role in event.ROLES:
        detail = current["reports"][role]
        menus, beta = scalar.menus(role, detail)
        owners = detail["owners"]
        old_axis = None if audit is None else audit["reports"][role]["partition"]
        signatures, checksum = axes(role, menus, owners, root, old_axis)
        scores, policies, perturbations[role] = {}, {}, {}
        for p, m in menus.items():
            z, checks, changes = decide(m, values[role][p], signatures[p], coeff, diagnose=audit is None)
            scores[p] = z
            hashes = {k: sha(v) for k, v in z.items()}
            old_policy = ref["reports"][role]["policies"][p]["scores"]
            require(all(hashes[k] == old_policy[k] for k in ("six", "scalar")), "changed reference scores")
            policies[p] = dict(scores=hashes, rows=sha(m.sid), groups=sha(m.groups), checks=checks)
            perturbations[role][p] = changes
        result[role] = (menus, scores, owners)
        report[role] = dict(owners=owners, beta=beta, policies=policies, partition=checksum)
    proof = dict(
        schema="casmi.observed.conditional_chemistry.v1",
        issuer=digest(__file__),
        fit=fit,
        raw=pin,
        anchor=ANCHOR,
        previous=PREVIOUS,
        coefficients={k: list(v) for k, v in coeff.items()},
        reports=report,
        pairs=[list(t) for t in COMPARISONS],
        allow_promotion=False,
        sources={
            m.__name__: digest(m.__file__)
            for m in (
                event_fit,
                event,
                direct,
                issue,
                issue.TRAIN.classes,
                scalar,
                scalar.correction,
                scalar.align,
                scalar.order,
                scalar.native,
                previous,
                exposure,
                exposure.support,
                exposure.original,
                exposure.support.resolve,
                exposure.support.second,
                stability,
                stability.support_innovation,
            )
        },
    )
    return result, proof, perturbations


def load(pin):
    path = OUTPUT / "receipt.json"
    require(path.absolute() == path.resolve() and digest(path) == pin, "changed conditional decision")
    expected = json.loads(path.read_bytes())["proof"]
    values, proof, _ = release(expected["fit"], expected["raw"], OUTPUT, audit=expected)
    require(proof == expected, "post-issue score drift")
    return values, proof


def publish(fit, pin):
    require(not OUTPUT.exists() and not OUTPUT.is_symlink(), "existing price issue")
    with TemporaryDirectory(dir=ROOT) as work, usage.Scope() as scope:
        path = Path(work) / "prices"
        path.mkdir()
        _, proof, drift = release(fit, pin, path)
        doc = dict(proof=proof, deletion=drift, scope=scope.report(), usage=usage.process())
        with (path / "receipt.json").open("x") as f:
            json.dump(doc, f, allow_nan=False, indent=2)
        path.rename(OUTPUT)
    print(digest(OUTPUT / "receipt.json"), proof["coefficients"], doc["usage"], doc["scope"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("raw")
    args = parser.parse_args()
    publish(args.fit, args.raw)
