"""Lock exposure-only deployment prices on the original 40232 orders before labels."""

from __future__ import annotations

import json

from casmi import usage
from scripts.discovery import regate_innovation_prices as prior
from scripts.discovery import regate_supplement as source
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_data import digest, require, sha

PROJECTION = "cfbd36e10710746e40e8e0ffd262cc7709b617d1cc04ff49616e88eac76ffcea"
PREVIOUS = "83ab54096a3b0cf9ee0e703b08e9097496d91fd17f62986dc1db0147e5dd5fca"
ARMS = prior.ARMS
OFFSETS = prior.OFFSETS
CONTROLS = ("scalar", "half")
NEW = ("supplement", "dual")
PAIRS = (
    ("supplement", "scalar"),
    ("dual", "scalar"),
    ("dual", "supplement"),
    ("supplement", "half"),
    ("dual", "half"),
    ("supplement", "supplement_fit"),
    ("dual", "dual_fit"),
    ("supplement_fit", "scalar"),
    ("dual_fit", "scalar"),
    ("supplement", "supplement_off"),
    ("dual", "dual_off"),
)
PRIMARY = "balanced.D.supplement - balanced.D.scalar"
PATH = source.ROOT / "prices.json"


def families():
    comparisons = [
        (f"{arm}.{offset}.{a}", f"{arm}.{offset}.{b}") for arm in ARMS for offset in OFFSETS for a, b in PAIRS
    ]
    comparisons.extend(
        (f"{a}.{offset}.{model}", f"{b}.{offset}.{model}")
        for offset in OFFSETS
        for model in NEW
        for a, b in (("balanced", "structure"), ("mixed", "structure"), ("balanced", "mixed"))
    )
    comparisons.extend((f"{arm}.D.{k}", f"{arm}.none.{k}") for arm in ARMS for k in NEW)
    return comparisons


def binding():
    return dict(
        **prior.reference.BOUNDS,
        schema="casmi.discovery.regate-supplement.prices.v1",
        projection=PROJECTION,
        production=source.binding(),
        previous=PREVIOUS,
        primary=PRIMARY,
        pairs=[list(p) for p in families()],
        issuer=digest(__file__),
        code={
            m.__name__: digest(m.__file__)
            for m in (source, prior, prior.source, prior.reference, prior.legacy.correction)
        },
    )


def controls(orders):
    """Reproduce the signed 40469 arm prices using the same authenticated input read."""
    require(prior.PATH.absolute() == prior.PATH.resolve(), "aliased control")
    record = json.loads(rel_issue._read(prior.PATH, PREVIOUS, 2 << 20))["proof"]
    pin = record["binding"]["projection"]
    require(record["binding"] == prior.binding(pin), "changed prior binding")
    values, audit = prior.source.load(pin, orders)
    require(
        audit["calibration"] == record["coefficients"] and audit["owners"] == record["owners"],
        "changed control parameters or owner axis",
    )
    return record, values


def compare(menu, values, deployment, original):
    """Cross the original scalar coefficients with both new trained responses."""
    scores, checks = {}, {}
    for name, model in zip(NEW, source.MODELS, strict=True):
        for suffix, calibration in (("", deployment[model]), ("_fit", original), ("_off", prior.legacy.ZERO)):
            key = name + suffix
            scores[key], checks[key] = prior.corrected(menu, values[model], calibration)
    require(set(scores).union(CONTROLS) == {k for p in PAIRS for k in p}, "missing intervention")
    return scores, dict(
        checks=checks, weighted=sha(menu.weighted), prices={k: sha(z) for k, z in scores.items()}
    )


def project():
    cfg = binding()
    orders, old, shifts = prior.reference.inputs()
    original, fit = controls(orders)
    values, receipt = source.load(PROJECTION, orders)
    coefficients = receipt["calibration"]
    reference = original["coefficients"]
    owners = {r: receipt["old"][r]["owners"] for r in source.ROLES}
    require(owners == original["owners"], "different physical roster")
    views, proofs = {}, {}
    for role in source.ROLES:
        views[role], proofs[role] = {}, {}
        for arm in ARMS:
            order = orders[role][arm][0]["products"]
            baseline = original["reports"][role][arm]
            fields = {**fit[role][arm], "like": old[role][arm]["products"]["like"]}
            require(
                baseline["axes"] == prior.reference.support(order)
                and baseline["evidence"] == {k: sha(z) for k, z in fields.items()},
                "different control inputs",
            )
            entries, scenarios = {}, {}
            for offset in OFFSETS:
                m = prior.menu(order, shifts[role][arm]["D"] if offset == "D" else None)
                previous, checks = prior.compare(m, fields, reference)
                require(checks == baseline["scenarios"][offset], "different 40469 control scores")
                new, scenarios[offset] = compare(m, values[role][arm], coefficients, reference["scalar"])
                entries[offset] = {**new, **{k: previous[k] for k in CONTROLS}}
            views[role][arm] = (order, entries)
            proofs[role][arm] = dict(
                axes=baseline["axes"],
                evidence={k: sha(z) for k, z in values[role][arm].items()},
                scenarios=scenarios,
            )
    require(cfg == binding(), "changed price rules")
    return views, dict(
        binding=cfg, owners=owners, coefficients=coefficients, previous=reference, reports=proofs
    )


def issue(scope):
    require(not PATH.exists() and PATH.absolute() == PATH.resolve(), "existing or aliased prices")
    _, proof = project()
    record = dict(proof=proof, scope=scope.report(), usage=usage.process())
    with PATH.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    PATH.chmod(0o444)
    print(digest(PATH), record["scope"], record["usage"], flush=True)


def load(pin):
    require(PATH.resolve() == PATH.absolute(), "aliased prices")
    expected = json.loads(rel_issue._read(PATH, pin, 2 << 20))
    views, proof = project()
    require(proof == expected["proof"], "production decision changed")
    return views, proof


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
