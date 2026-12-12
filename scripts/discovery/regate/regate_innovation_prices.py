"""Sign restored calibrated and control prices on exposure-only product orders."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import regate_innovation as source
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_data import digest, require, sha

REFERENCE = "8378c12466740a5e84a10d6f59429505fd57aaeadff28d5ab259a62efae9ee1f"
ORIGINAL = "77d3531cc7a1d6cbdaecb7842d09243997ea63e0d42c8e7deaaed1fe09eb8296"
PATH = source.ROOT / "prices.json"
ARMS = source.reader.ARMS
OFFSETS = ("none", "D")
BETA = 0.9092803001403809
legacy = source.legacy
reference = source.reference
CONTROLS = dict(like="unchanged", like_half="cross", like_within="half")
PAIRS = (
    ("scalar", "like_within"),
    ("scalar", "like_half"),
    ("half", "like_within"),
    ("half", "like_half"),
    ("angular", "like"),
    ("angular_within", "like_within"),
    ("scalar", "angular"),
    ("half", "angular"),
    ("scalar", "angular_half"),
    ("half", "angular_half"),
    ("scalar", "half"),
    ("scalar", "scalar_off"),
    ("half", "half_off"),
    ("angular_half", "angular"),
    ("angular_within", "angular"),
)
MAIN = ("angular", "scalar", "half")
PRIMARY = "balanced.D.scalar - balanced.D.like_within"


def families():
    terms = [
        (f"{arm}.{shift}.{a}", f"{arm}.{shift}.{b}") for arm in ARMS for shift in OFFSETS for a, b in PAIRS
    ]
    terms.extend(
        (f"{a}.{shift}.{k}", f"{b}.{shift}.{k}")
        for k in MAIN
        for shift in OFFSETS
        for a, b in (("balanced", "structure"), ("mixed", "structure"), ("balanced", "mixed"))
    )
    terms.extend((f"{arm}.D.{k}", f"{arm}.none.{k}") for arm in ARMS for k in MAIN)
    return terms


def binding(pin):
    require(
        source.reader.gate.coefficients()["joint"] == BETA == reference.portable.NATIVE, "wrong native scale"
    )
    return dict(
        **reference.BOUNDS,
        schema="casmi.discovery.regate-innovation.price.v1",
        projection=pin,
        source=source.binding(),
        reference=REFERENCE,
        original=ORIGINAL,
        production=reference.binding(),
        coefficient=BETA,
        primary=PRIMARY,
        pairs=[list(p) for p in families()],
        issuer=digest(__file__),
        code={
            m.__name__: digest(m.__file__)
            for m in (source, reference, legacy, legacy.native, legacy.correction)
        },
    )


def anchors():
    doc = json.loads(rel_issue._read(reference.ROOT / "issue.json", REFERENCE, 2 << 20))
    prior = json.loads(rel_issue._read(legacy.ROOT / "prices.json", ORIGINAL, 2 << 20))["proof"]
    require(
        doc["binding"] == reference.binding()
        and prior["issuer"] == digest(legacy.__file__)
        and prior["fit"] == source.FIT
        and prior["raw"] == source.RAW,
        "different original controls",
    )
    return doc["reports"], prior


def menu(m, shift=None):
    x = m.scores if shift is None else m.scores + shift
    require(
        x.dtype == np.float64
        and x.shape == m.valid.shape
        and not x[~m.valid].any()
        and np.isfinite(x).all()
        and m.native.dtype == np.float32
        and not m.native[~m.valid].any()
        and np.array_equal(m.groups >= 0, m.valid),
        "incorrect price support",
    )
    return SimpleNamespace(**{**vars(m), "scores": x, "weighted": BETA * m.native.astype(np.float64)})


def corrected(m, physical, calibration):
    """Use signed fit constants verbatim. Preserve formula mass after the declared subtraction."""
    require(
        physical.dtype == np.float32
        and physical.shape == m.groups.shape
        and not physical[~m.valid].any()
        and np.isfinite(physical).all()
        and len(calibration) == 3
        and calibration[2] == 0,
        "wrong physical adjustment",
    )
    d = physical.astype(np.float64)
    value = legacy.correction.price(m.groups, m.weighted, m.scores, d, calibration)
    audit = legacy.audit(m, d, value, calibration)
    return value, audit


def compare(m, inc, coeff):
    plans = {k: (k, c) for k, c in coeff.items()}
    plans.update(
        like=("like", legacy.ZERO),
        like_half=("like", legacy.HALF),
        like_within=("like", legacy.WITHIN),
        angular_half=("angular", legacy.HALF),
        angular_within=("angular", legacy.WITHIN),
        half_off=("half", legacy.ZERO),
        scalar_off=("scalar", legacy.ZERO),
    )
    values, checks = {}, {}
    require({k for pair in PAIRS for k in pair} == set(plans), "missing competitor")
    for k, (model, calibration) in plans.items():
        values[k], checks[k] = corrected(m, inc[model], calibration)
    return values, dict(
        checks=checks, weighted=sha(m.weighted), prices={k: sha(z) for k, z in values.items()}
    )


def project(pin):
    cfg = binding(pin)
    base, original = anchors()
    orders, old, shifts = reference.inputs()
    added, doc = source.load(pin, orders)
    coefficients = doc["calibration"]
    require(
        all(coefficients[k] == original["coefficients"][k] for k in source.MODELS), "fitted scalar changed"
    )
    final, proof = {}, {}
    for role in source.ROLES:
        target = original["reports"][role]
        require(target["owners"] == doc["owners"][role] and target["beta"] == BETA, "changed original prior")
        final[role] = {}
        proof[role] = {}
        for arm in ARMS:
            orig = orders[role][arm][0]["products"]
            fields = {**added[role][arm], "like": old[role][arm]["products"]["like"]}
            entries, check = {}, {}
            for offset in OFFSETS:
                m = menu(orig, shifts[role][arm][offset] if offset == "D" else None)
                prices, confirm = compare(m, fields, coefficients)
                for k, mode in CONTROLS.items():
                    ref = base[role][f"{arm}.like.{offset}.{mode}"]
                    require(
                        confirm["prices"][k] == ref["prices"] and reference.support(orig) == ref["slots"],
                        "earlier attenuation or support changed",
                    )
                if arm == "structure" and offset == "none":
                    expected = target["policies"]["products"]
                    require(
                        sha(m.sid) == expected["rows"]
                        and sha(m.groups) == expected["groups"]
                        and expected["native"] == sha(m.weighted)
                        and all(z == expected["scores"][k] for k, z in confirm["prices"].items()),
                        "earlier 40469 price changed",
                    )
                entries[offset] = prices
                check[offset] = confirm
            final[role][arm] = (orig, entries)
            proof[role][arm] = dict(
                axes=reference.support(orig), evidence={k: sha(z) for k, z in fields.items()}, scenarios=check
            )
    require(cfg == binding(pin), "changed restore rules")
    return final, dict(binding=cfg, owners=doc["owners"], coefficients=coefficients, reports=proof)


def issue(pin, scope):
    require(not PATH.exists() and PATH.absolute() == PATH.resolve(), "occupied or aliased prices")
    _, proof = project(pin)
    record = dict(proof=proof, scope=scope.report(), usage=usage.process())
    with PATH.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    PATH.chmod(0o444)
    print(digest(PATH), record["scope"], record["usage"], flush=True)


def load(pin):
    require(PATH.resolve() == PATH.absolute(), "aliased prices")
    doc = json.loads(rel_issue._read(PATH, pin, 2 << 20))
    final, proof = project(doc["proof"]["binding"]["projection"])
    require(doc["proof"] == proof, "different restored decisions")
    return final, proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        issue(parser.parse_args().pin, scope)
