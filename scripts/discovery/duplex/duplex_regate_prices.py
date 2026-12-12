"""Lock unchanged operating point, fixed-menu intervention and diagnostics."""

import argparse
import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse.conditional_innovation_price import price
from scripts.discovery import duplex_regate as gate
from scripts.discovery import duplex_regate_physics as physics
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = gate.ROOT
BETA = gate.BETA
OLD = ("db", "old_products", "fixed")
FRESH = ("fresh", "products", "no_d", "cached", "low", "high")
PAIRS = (
    ("fresh", "db"),
    ("fixed", "db"),
    ("fresh", "fixed"),
    ("products", "old_products"),
    ("fresh", "no_d"),
    ("fresh", "cached"),
    ("low", "fresh"),
    ("high", "fresh"),
)


def controls(db, m, x, absolute, settings):
    valid = x.overlap >= 0
    row = np.nonzero(valid)[0]
    source = x.overlap[valid]
    cached = absolute.copy()
    cached[valid] = db.absolute[row, source]
    diff = np.abs(cached - absolute)[valid]
    require(
        absolute.shape == m.sid.shape and not absolute[~m.valid].any() and np.isfinite(absolute).all(),
        "wrong physical support",
    )
    base = m.scores + x.density
    weighted = m.native.astype(float) * BETA
    fixed = x.fixed.astype(float) * BETA
    before = db.native.astype(float) * BETA
    require(
        np.array_equal(price(db.groups, before, db.base, db.absolute, settings), db.prices),
        "different scalar",
    )

    def scaled(factor):
        return price(m.groups, factor * weighted, base + (factor - 1) * weighted, absolute, settings)

    result = dict(
        fixed=price(db.groups, fixed, db.base + (fixed - before), db.absolute, settings),
        prices=scaled(1),
        no_d=price(m.groups, weighted, m.scores, absolute, settings),
        cached=price(m.groups, weighted, base, cached, settings),
        low=scaled(0.75),
        high=scaled(1.25),
    )
    return result, dict(
        common=len(row),
        changed=int(np.count_nonzero(diff)),
        max=float(diff.max(initial=0)),
        mean=float(diff.mean()),
        outside_sentinel_tolerance=int((diff > 3.1e-5 + 1e-6 * np.abs(cached[valid])).sum()),
        over1e3=int((diff > 0.001).sum()),
    )


def run(pin):
    doc = json.loads(checked(ROOT / "effects.json", pin).read_bytes())
    require(
        doc["fit"] == physics.reader.FIT and doc["program"] == digest(physics.__file__), "different reader"
    )
    geometry = json.loads(checked(ROOT / "geometry.json", doc["geometry"]).read_bytes())
    effects = io.load(ROOT / "effects.npz", doc["payload"])
    reports = {}
    shared = inputs.rank.catalogue._read("skel")
    for role in io.ROLES:
        orders, x = gate.full(role, doc["gate"])
        m = orders["products"]
        db, settings = inputs.catalogue(role)
        require(geometry["tiles"][role]["sid"] == sha(m.sid) and settings == doc["settings"], "wrong menu")
        absolute = getattr(effects, role + "_db")
        result, check = controls(db, m, x, absolute, settings)
        payload = io.save(
            ROOT / role / "catalogue.npz",
            sid=m.sid,
            groups=m.groups,
            native=m.native,
            shared=np.where(m.valid, shared[m.sid], np.uint64(0)),
            base=m.scores + x.density,
            absolute=absolute,
            owners=db.owners,
            values=db.values,
            products=m.scores,
            old_products=gate.balanced(role, db).scores,
            **result,
        )
        reports[role] = dict(payload=payload, owners=sha(db.owners), physical=check)
        print(role, reports[role], flush=True)
    return dict(
        reports=reports,
        beta=BETA,
        gate=doc["gate"],
        effects=pin,
        program=digest(__file__),
        settings=doc["settings"],
        control=inputs.CATALOGUE,
        pairs=PAIRS,
    )


def catalogue(role, pin):
    doc = json.loads(checked(ROOT / "catalogue.json", pin).read_bytes())
    require(
        role in io.ROLES
        and set(doc["reports"]) == set(io.ROLES)
        and doc["control"] == inputs.CATALOGUE
        and doc["program"] == digest(__file__)
        and doc["pairs"] == [list(pair) for pair in PAIRS]
        and not doc["promotion"],
        "wrong lock",
    )
    for name in io.ROLES:
        if name != role:
            checked(ROOT / name / "catalogue.npz", doc["reports"][name]["payload"])
    db = io.load(ROOT / role / "catalogue.npz", doc["reports"][role]["payload"])
    require(sha(db.owners) == doc["reports"][role]["owners"], "wrong owners")
    return db, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        io.publish(ROOT / "catalogue.json", scope, **run(parser.parse_args().pin))
