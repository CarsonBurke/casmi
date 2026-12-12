"""Lock fresh joint scores and exact proposal addresses before opening either benchmark."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import observed_search
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

ARMS = ("db", "c", "paths", "missing", "early", "external")
PAIRS = tuple(("external", k) for k in ARMS[:-1]) + (("c", "db"),)


def branch(x, tag):
    return SimpleNamespace(
        index=x.index[:, :128] if tag == "c" else x.index[:, 128:],
        **{k: getattr(x, tag + "_" + k) for k in ("formula", "before", "native", "gain")},
    )


def price(db, x, effects, grid, settings):
    require(
        effects.shape == x.index.shape == (len(db.owners), 256) and not effects[x.index == 0].any(),
        "incomplete generated coverage",
    )
    c, w = (branch(x, k) for k in inputs.STAGES)
    p = inputs.joint.posterior(grid, db, db.base, db.absolute, c, w, x, x.alias, effects, settings)
    prices = {k: p.price(k) for k in ARMS}
    require(
        np.array_equal(prices["db"][:, :128], np.where(db.sid >= 0, db.prices, -np.inf))
        and not np.isfinite(prices["db"][:, 128:]).any(),
        "different 40569/70 control",
    )
    # Retain the inverse map back to the actual 16-element compositions.
    formulas = np.concatenate((grid.formula[db.groups], c.formula, w.formula), axis=1).astype(np.int32)
    good = p.groups >= 0
    table = np.zeros((p.groups.max() + 1, 16), np.int32)
    table[p.groups[good]] = formulas[good]
    require(np.array_equal(table[p.groups[good]], formulas[good]), "mixed formula")
    return dict(group=p.groups, formula=table, **prices)


def run(pin):
    record = json.loads(checked(io.ROOT / "effects.json", pin).read_bytes())
    require(set(record["pins"]) == set(io.ROLES) and not record["promotion"], "unsupported assignment")
    effects = io.load(io.ROOT / "effects.npz", record["payload"])
    grid = observed_search.catalogue()
    reports = {}
    for role in io.ROLES:
        root = io.ROOT / role
        geometry = inputs.read(role, "geometry", record["pins"][role])
        render = inputs.read(role, "render", geometry["render"])
        x = io.load(root / "support.npz", render["support"])
        db, settings = inputs.catalogue(role)
        require(settings == record["settings"], "wrong fitted parameters")
        values = np.column_stack([getattr(effects, role + "_" + k) for k in inputs.STAGES])
        issued = price(db, x, values, grid, settings)
        reports[role] = dict(
            payload=io.save(root / "prices.npz", **issued),
            owners=sha(db.owners),
            render=geometry["render"],
            offers={
                k: np.isfinite(issued[k]).reshape(len(db.sid), 3, 128).sum((0, 2)).tolist() for k in ARMS
            },
        )
        print(role, reports[role], flush=True)
    return dict(
        reports=reports,
        effects=pin,
        catalogue=inputs.CATALOGUE,
        program=digest(__file__),
        arms=ARMS,
        pairs=PAIRS,
        joint=digest(inputs.joint.__file__),
        posterior=digest(inputs.joint.analog_memory_scalar.__file__),
    )


def sealed(role, pin):
    doc = json.loads(checked(io.ROOT / "prices.json", pin).read_bytes())
    require(
        doc["pairs"] == [list(pair) for pair in PAIRS]
        and tuple(doc["arms"]) == ARMS
        and set(doc["reports"]) == set(io.ROLES)
        and doc["catalogue"] == inputs.CATALOGUE
        and doc["program"] == digest(__file__)
        and not doc["promotion"],
        "wrong issuance",
    )
    for name in io.ROLES:
        checked(io.ROOT / name / "prices.npz", doc["reports"][name]["payload"])
    ref = doc["reports"][role]
    render = inputs.read(role, "render", ref["render"])
    db, _ = inputs.catalogue(role)
    require(sha(db.owners) == ref["owners"], "wrong control owners")
    root = io.ROOT / role
    return db, io.load(root / "support.npz", render["support"]), io.load(root / "prices.npz", ref["payload"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        io.publish(io.ROOT / "prices.json", scope, **run(parser.parse_args().pin))
