"""Release regenerated physical prefixes plus the same signed writers, with collisions recomputed."""

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse.conditional_innovation_price import price
from scripts.discovery import duplex_regate_writer as old
from scripts.discovery import retrieval_race_physical as physical
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = physical.ROOT
BASE = "d3586493c634aeb355bce8d1952b4f9c923190527d13e5ec7ccfb9c3ed31219e"
BETA = physical.sweep.previous.BETA
MODELS = physical.ARMS


def support(role):
    d = json.loads(checked(old.ROOT / "prices.json", BASE).read_bytes())
    fx = json.loads(checked(old.ROOT / "writer_effects.json", d["issue"]).read_bytes())
    effects = io.load(old.ROOT / "writer_effects.npz", fx["payload"])
    db, x, prices = old.sealed(role, BASE)
    require(fx["fit"] == physical.reader.FIT, "changed physical weights")
    e = np.column_stack([getattr(effects, role + "_" + tag) for tag in inputs.STAGES])
    return db, x, prices, e, fx["settings"]


def aliases(x, dbs):
    # Reuse the literal dictionary and all previously computed skeletons.
    text = x.raw.tobytes()
    names = np.asarray(
        [text[i:j].decode("ascii") for i, j in zip(x.off[:-1], x.off[1:], strict=True)], object
    )
    index = np.tile(x.index, (len(dbs), 1))
    drawn = SimpleNamespace(index=index, names=names[index])
    aliases, check = inputs.joint.aliases(
        np.vstack([m.sid for m in dbs]),
        np.vstack([m.shared for m in dbs]),
        drawn,
        inputs.rank.witnesses,
        grant(),
        novel=x.sk,
    )
    pieces = np.split(aliases, len(dbs))
    require(np.array_equal(pieces[0], x.alias), "changed original alias projection")
    return pieces, check


def reprice(role, arm, m, absolute, db, settings, dense, skel):
    old_menu = physical.sweep.previous.load(role, physical.sweep.DUPLEX)["products"]
    valid = m.valid
    shared = physical.sweep.gate.overlap(old_menu, m)
    i, j = np.nonzero(shared >= 0)
    diff = np.abs(absolute[i, j] - db.absolute[i, shared[i, j]])
    require(
        np.array_equal(db.sid, old_menu.sid)
        and len(diff) > 0
        and not absolute[~valid].any()
        and np.isfinite(absolute).all(),
        "different physical layout",
    )
    base = m.scores + physical.sweep.previous.selection.schema.density.project(dense, m.groups)
    native = m.native.astype(float) * BETA

    def tariff(k):
        return price(m.groups, k * native, base + (k - 1) * native, absolute, settings)

    treatment = SimpleNamespace(
        sid=m.sid,
        groups=m.groups,
        shared=np.where(valid, skel[m.sid], np.uint64(0)),
        native=m.native,
        base=base,
        absolute=absolute,
        prices=tariff(1),
        low=tariff(0.75),
        high=tariff(1.25),
        owners=db.owners,
    )
    checks = dict(
        shared=len(i),
        max=float(diff.max()),
        moved=int((diff > 0).sum()),
        violating=int((diff > 3.1e-5 + 1.0e-6 * np.abs(db.absolute[i, shared[i, j]])).sum()),
    )
    return treatment, checks


def run(pin):
    fx = json.loads(checked(ROOT / "effects.json", pin).read_bytes())
    geo = json.loads(checked(ROOT / "geometry.json", fx["geometry"]).read_bytes())
    require(
        fx["program"] == geo["program"] == digest(physical.__file__)
        and fx["fit"] == physical.reader.FIT
        and fx["gate"] == physical.GATES,
        "different treatments",
    )
    response = io.load(ROOT / "effects.npz", fx["payload"])
    selection = physical.sweep.previous.selection
    dense = selection.schema.load(selection.TABLE).dense()
    grid = old.observed_search.catalogue()
    skel = inputs.rank.catalogue._read("skel")
    reports = {}
    for role in io.ROLES:
        orders, proof = physical.sweep.load(role, physical.GATES[role])
        original, x, control, e, settings = support(role)
        require(settings == fx["settings"] and sha(original.owners) == proof["owners"], "changed control")
        dbs = [original]
        reports[role] = {}
        for arm in MODELS:
            m = orders[arm]["products"]
            require(sha(m.sid) == geo["tiles"][role][arm]["sid"], "different sequence")
            new, audit = reprice(
                role, arm, m, getattr(response, role + "_" + arm), original, settings, dense, skel
            )
            reports[role][arm] = dict(physical=audit)
            dbs.append(new)
        maps, audit = aliases(x, dbs)
        reports[role]["aliases"] = audit
        for arm, db, alias in zip(("duplex", *MODELS), dbs, maps, strict=True):
            inputs_x = SimpleNamespace(**(vars(x) | dict(alias=alias)))
            p = old.prior.price(db, inputs_x, e, grid, settings)
            if arm == "duplex":
                require(
                    all(np.array_equal(getattr(control, k), v) for k, v in p.items()),
                    "old competition mismatch",
                )
                continue
            root = ROOT / role
            reports[role][arm].update(
                db=io.save(root / f"{arm}_db.npz", **vars(db)),
                prices=io.save(root / f"{arm}_prices.npz", alias=alias, **p),
                changed_alias=int((alias != x.alias).sum()),
            )
        print(role, reports[role], flush=True)
    return dict(
        reports=reports,
        effects=pin,
        settings=fx["settings"],
        base=BASE,
        models=list(MODELS),
        scalar=digest(old.prior.__file__),
        joint=digest(inputs.joint.__file__),
        program=digest(__file__),
    )


def release(pin):
    doc = json.loads(checked(ROOT / "prices.json", pin).read_bytes())
    require(
        doc["program"] == digest(__file__)
        and doc["base"] == BASE
        and doc["models"] == list(MODELS)
        and not doc["promotion"],
        "changed prices",
    )
    return doc


def load(role, arm, pin):
    doc = release(pin)
    ref = doc["reports"][role][arm]
    return io.load(ROOT / role / f"{arm}_db.npz", ref["db"]), io.load(
        ROOT / role / f"{arm}_prices.npz", ref["prices"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pin")
    with usage.Scope() as scope:
        io.publish(ROOT / "prices.json", scope, **run(p.parse_args().pin))
