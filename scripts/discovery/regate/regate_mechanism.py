"""Identify admission, chemical displacement and activity on fixed production menus.

The composition axis contains one row for every offered (acquisition, formula).
The conditional axis contains that formula's offered structures. Each dictionary
adds to all logits on its axis, up to a constant per conditional contest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import observed_cross_scale as geometry
from scripts.discovery import regate_supplement_prices as trial
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "7d42764e94bfd4c03f647c6f20df32f1ac8efdd438c5edff1712bdb091de9fab"
ROOT = Path("data/tmp/discovery_regate_mechanism_20261212")
PATH = ROOT / "prices.json"
CONFIGS = ("old", "fixed", "actual")
ROLES = trial.source.ROLES
POLICY = "balanced"
FACTORS = (("scale", "direction"), ("formula", "within"), ("absolute", "centered"))
PAIRS = (
    ("fixed", "old"),
    ("actual", "old"),
    ("actual", "fixed"),
    ("old", "prior"),
    ("fixed", "prior"),
    ("prior", "gate"),
    *((f"after_{k}", f"before_{k}") for pair in FACTORS for k in pair),
)
ATOL = 1e-10


@dataclass(frozen=True)
class Axes:
    formula: dict[str, np.ndarray]
    structure: dict[str, np.ndarray]
    slope: np.ndarray

    def scores(self, g):
        f, s = sum(self.formula.values()), sum(self.structure.values())
        return g.recover(s + (f - g.structure.total(s))[g.structure.index])


def basis(g, gate, m, physical, calibration):
    """Exact factorization on the retained support. Prior includes the native channel."""
    a, b, sigma = calibration
    require(sigma == 0, "not a global scalar")
    slots = g.cells
    q = g.structure
    p = m.scores[slots]
    admission = gate[slots]
    u = m.weighted[slots]
    inc = physical[slots].astype(np.float64, copy=False)
    before = p - b * u
    count = np.log(q.length)
    price = q.total(admission)
    density = q.total(p)
    native = q.total(before)
    expected = q.mean(inc)
    difference = inc - expected[q.index]
    dispersion = q.total(difference) - count
    alignment = q.total(before + difference) - native - dispersion
    require((dispersion >= -ATOL).all(), "invalid log mean exp")
    probability = np.exp(before + inc - q.total(before + inc)[q.index])
    slope = np.add.reduceat(probability * inc, q.starts)
    return Axes(
        slope=slope,
        formula=dict(
            count=count,
            gate=price - count,
            density=density - price,
            discount=native - density,
            absolute=expected,
            dispersion=dispersion,
            alignment=alignment,
        ),
        structure=dict(gate=admission, density=p - admission, discount=-a * u, physical=difference),
    )


def describe(gate, m, old, new, original, revised, comparisons):
    zero = np.zeros_like(old)
    prior, _ = trial.prior.corrected(m, zero, original)
    g = geometry.Geometry(m.groups, prior)
    ingredients = {"old": (old, original), "fixed": (new, original), "actual": (new, revised)}
    axes = {k: basis(g, gate, m, z, coeff) for k, (z, coeff) in ingredients.items()}
    scores = dict(gate=gate, prior=prior, **comparisons)
    for k, factors in axes.items():
        require(
            np.allclose(factors.scores(g), scores[k], atol=ATOL, rtol=0), f"inexact component logits in {k}"
        )
    interventions, report = geometry.scale(g, scores["old"], scores["fixed"])
    scores.update(
        scale=interventions["local"],
        direction=interventions["direction"],
        formula=interventions["formula"],
        within=interventions["within"],
        anchor=interventions["anchor"],
    )
    delta = axes["fixed"].formula["absolute"] - axes["old"].formula["absolute"]
    total = g.owner.total(scores["old"][g.cells])
    for k, raw, sign in (("absolute", "old", 1), ("centered", "fixed", -1)):
        x = scores[raw][g.cells] + sign * delta[g.structure.index]
        scores[k] = g.recover(x + (total - g.owner.total(x))[g.owner.index])
    require(
        all(np.isfinite(x).all() and not x[~m.valid].any() for x in scores.values()),
        "nonfinite or padded projection",
    )
    return g, axes, scores, report


def binding():
    return dict(
        **trial.prior.reference.BOUNDS,
        schema="casmi.discovery.regate-mechanism.v1",
        production=PIN,
        prices=trial.binding(),
        policy=POLICY,
        roles=list(ROLES),
        hypotheses=[list(p) for p in PAIRS],
        issuer=digest(__file__),
        code={m.__name__: digest(m.__file__) for m in (geometry, trial, trial.prior)},
    )


def project():
    stamp = binding()
    require(trial.PATH.absolute() == trial.PATH.resolve(), "aliased price lock")
    proof = json.loads(rel_issue._read(trial.PATH, PIN, 2 << 20))["proof"]
    require(proof["binding"] == trial.binding(), "changed production provenance")
    orders, _, shifts = trial.prior.reference.inputs()
    previous, old = trial.controls(orders)
    values, metadata = trial.source.load(trial.PROJECTION, orders)
    require(
        previous["owners"] == proof["owners"]
        and metadata["calibration"] == proof["coefficients"]
        and previous["coefficients"] == proof["previous"],
        "changed raw controls",
    )
    results, audit = {}, {}
    original = previous["coefficients"]["scalar"]
    revised = proof["coefficients"]["scalar"]
    for role in ROLES:
        order = orders[role][POLICY][0]["products"]
        menu = trial.prior.menu(order, shifts[role][POLICY]["D"])
        prior = previous["reports"][role][POLICY]
        current = proof["reports"][role][POLICY]
        a = old[role][POLICY]["scalar"]
        b = values[role][POLICY]["scalar"]
        require(
            menu.groups.shape[1] == 128
            and prior["axes"] == current["axes"] == trial.prior.reference.support(order)
            and sha(a) == prior["evidence"]["scalar"]
            and sha(b) == current["evidence"]["scalar"]
            and proof["owners"][role] == metadata["old"][role]["owners"],
            "wrong admitted competitors",
        )
        prices = {}
        for k, field, response, coeff, record in (
            ("old", "scalar", a, original, prior),
            ("fixed", "supplement_fit", b, original, current),
            ("actual", "supplement", b, revised, current),
        ):
            prices[k], _ = trial.prior.corrected(menu, response, coeff)
            require(sha(prices[k]) == record["scenarios"]["D"]["prices"][field], f"changed {k} reference")
        g, axes, scores, report = describe(order.scores, menu, a, b, original, revised, prices)
        results[role] = menu, g, axes, scores
        audit[role] = dict(
            owner=proof["owners"][role],
            slots=current["axes"],
            geometry=report,
            scores={k: sha(v) for k, v in scores.items()},
            terms={
                k: {
                    level: {name: sha(x) for name, x in fields.items()}
                    for level, fields in {
                        "formula": v.formula,
                        "structure": v.structure,
                        "slope": {"value": v.slope},
                    }.items()
                }
                for k, v in axes.items()
            },
        )
    require(stamp == binding(), "changed hypothesis")
    return results, dict(binding=stamp, reports=audit)


def load(pin):
    require(ROOT.absolute() == ROOT.resolve(), "aliased diagnostic")
    locked = json.loads(rel_issue._read(PATH, pin, 2 << 20))
    views, proof = project()
    require(proof == locked["proof"], "different mechanism")
    return views, proof


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    require(ROOT.absolute() == ROOT.resolve() and not PATH.exists(), "occupied or indirect lock")
    with usage.Scope() as scope:
        _, proof = project()
    receipt = dict(proof=proof, usage=usage.process(), scope=scope.report())
    with PATH.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    PATH.chmod(0o444)
    print(digest(PATH), receipt["usage"], receipt["scope"])
