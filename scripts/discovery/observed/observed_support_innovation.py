"""Seal monotone exact-support controls on fixed 40512 products."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.inverse import support_innovation as kernel
from scripts.discovery import observed_innovation_prices as issued
from scripts.discovery import prospective_probes_grade as occupancy
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_observed_support_innovation_20261212")
PIN = "77d3531cc7a1d6cbdaecb7842d09243997ea63e0d42c8e7deaaed1fe09eb8296"
# Baseline, uncorrected score (original prior + physical response), coefficient family.
FAMILIES = (
    ("scalar", "scalar_off", "scalar"),
    ("half", "half_off", "half"),
    ("conditional_scalar", "conditional_off", "conditional"),
)
PAIRS = tuple(
    pair
    for base, _, _ in FAMILIES
    for pair in ((base + "_class", base), (base + "_matched", base), (base + "_class", base + "_matched"))
) + (("conditional_scalar_class", "conditional"), ("conditional_scalar_matched", "conditional"))


def support(role, m, owner):
    _, _, signature, doc = occupancy.issue.read(occupancy.PINS, role)
    require(
        doc["owners"] == owner
        and doc["sid"] == sha(m.sid)
        and doc["groups"] == sha(m.groups)
        and np.array_equal(signature >= 0, m.valid),
        "changed coverage labels",
    )
    return signature


def audit(axis, m, raw, baseline, coarse, matched, a, b):
    """Verify marginals, shape and monotone response at every tested address."""
    cells = axis.cells
    within = axis.support.normalizer
    across = axis.formula.normalizer
    x = raw[cells]
    u = m.weighted[cells]
    desired = x - b * u
    scalar = baseline[cells]
    by_class = coarse[cells]
    locked = matched[cells]
    require(
        all(
            z.dtype == np.float64 and np.isfinite(z).all() and not z[~m.valid].any()
            for z in (raw, baseline, coarse, matched)
        ),
        "invalid decisions",
    )

    def same(t, s):
        return np.allclose(t, s, rtol=0, atol=1.0e-10)

    target = across(desired)
    require(
        all(same(across(z), target) for z in (scalar, by_class, locked))
        and same(within(locked), within(scalar))
        and same(scalar - across(scalar), (x - a * u) - across(x - a * u)),
        "incorrect group mass or scalar control",
    )
    for v in (by_class, locked):
        require(same(v - within(v), x - within(x)), "incorrect native odds inside a class")
    slope = 1 - np.exp(by_class - target) + np.exp(desired - target)
    others = 1 - np.exp(x - within(x)) + np.exp(scalar - within(scalar))
    absolute = others + np.exp(desired - target) - np.exp(scalar - target)
    require(min(slope.min(), others.min(), absolute.min()) >= -1.0e-12, "local monotonicity")
    return dict(
        min_class=float(slope.min()),
        minimum_matched=float(absolute.min()),
        min_other_class=float(others.min()),
        class_mass_error=float(np.max(abs(within(locked) - within(scalar)))),
    )


def prices(m, values, classes, calibration):
    axis = kernel.Support(m.groups, classes)
    out = {"conditional": values["conditional"]}
    diagnostics = {}
    for base, raw, arm in FAMILIES:
        a, b, _ = calibration[arm]
        args = (m.scores, m.weighted, values[raw], a, b)
        coarse = axis.price(*args)
        matched = axis.price(*args, matched=True)
        out[base] = values[base]
        out[base + "_class"] = coarse
        out[base + "_matched"] = matched
        diagnostics[base] = audit(axis, m, values[raw], out[base], coarse, matched, a, b)
    return out, dict(
        control=diagnostics,
        groups=len(axis.formula.start),
        classes=len(axis.support.start),
        shared=int(axis.support.length[axis.support.length > 1].sum()),
    )


def prepare():
    earlier, doc = issued.load(PIN)
    result = {}
    reports = {}
    for role in issued.ORDER:
        menu, offers, owner = earlier.pop(role)
        m, z = menu["products"], offers["products"]
        signature = support(role, m, owner)
        responses, tests = prices(m, z, signature, doc["coefficients"])
        reports[role] = dict(
            owner=owner,
            exposure=sha(signature),
            scores={k: sha(v) for k, v in responses.items()},
            audit=tests,
        )
        result[role] = (m, signature, responses)
    proof = dict(
        schema="casmi.support.innovation.v1",
        issuer=digest(__file__),
        projection=digest(kernel.__file__),
        prior=PIN,
        helper=digest(issued.__file__),
        support=occupancy.PINS,
        reports=reports,
        pairs=[list(p) for p in PAIRS],
        allow_promotion=False,
    )
    return result, proof


def load(pin):
    receipt = ROOT / "prices.json"
    require(receipt.resolve() == receipt.absolute() and digest(receipt) == pin, "changed decisions")
    earlier = json.loads(receipt.read_bytes())["proof"]
    rows, proof = prepare()
    require(earlier == proof, "changed price or axes")
    return rows


if __name__ == "__main__":
    with usage.Scope() as scope:
        _, proof = prepare()
    ROOT.mkdir(parents=True, exist_ok=True)
    doc = dict(proof=proof, usage=usage.process(), scope=scope.report())
    path = ROOT / "prices.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), doc["usage"], doc["scope"])
