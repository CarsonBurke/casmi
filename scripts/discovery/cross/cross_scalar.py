"""Exactly recover signed 40569/70 priors on eligible literal member positions."""

import argparse
import json
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import conditional_innovation_price as correction
from scripts.discovery import duplex_regate as control
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_cross_scalar_20261212")
ROLES = {"w1": "history", "prospective": "prospective"}
BETA = control.BETA


def read(role, item, pin):
    require(role in ROLES, "unauthorized role")
    root = ROOT / role
    d = json.loads(checked(root / (item + ".json"), pin).read_bytes())
    require(d["role"] == role and d["catalogue"] == inputs.CATALOGUE and not d["promotion"], "wrong issue")
    return d, io.load(root / (item + ".npz"), d["payload"])


def price(groups, native, base, absolute, settings):
    return correction.price(groups, BETA * native.astype(np.float64), base, absolute, settings)


def code(owner, x):
    require(x.max(initial=0) < 2**31 and owner.min(initial=0) >= 0, "address overflow")
    return owner.astype(np.int64) * 2**32 + x


def lookup(keys, request):
    require(len(keys) and (keys[1:] > keys[:-1]).all(), "unexpected search order")
    j = np.searchsorted(keys, request).clip(max=len(keys) - 1)
    return j, keys[j] == request


class Prices:
    def __init__(self, role, db):
        gate = control.gate
        release = control.release
        doc = json.loads(checked(release.ROOT / "receipt.json", control.old.GATE).read_bytes())["binding"]
        self.bank, self.layout, z, _ = release.upstream().load(role, doc["inverse"], doc["upstream"])
        require(np.array_equal(self.bank.ids, db.owners), "owner mismatch")
        self.raw = z["balanced"][0]
        self.routes = self.bank.search.routes
        self.terms = gate.search.adjustments(role, self.routes)["products"]
        sweep = release.IssuingSweep()
        require(sweep.coeffs["joint"] == BETA, "different native slope")
        self.graph = sweep.read(role)
        self.public = sweep.public
        self.dense = control.selection.schema.load(control.selection.TABLE).dense()
        self.keys = code(self.layout.owner, self.routes.group[self.layout.routes])

    def get(self, owner, sid, group):
        where, found = lookup(self.keys, code(owner, group))
        compact, present = lookup(self.bank.sid, sid)
        live = present & found & (compact >= self.layout.starts[where]) & (compact < self.layout.ends[where])
        route = self.layout.routes[where[live]]
        pos = self.layout.slot[where[live]] + compact[live] - self.layout.starts[where[live]]
        raw = np.zeros(sid.shape, np.float32)
        base = np.zeros(sid.shape, np.float64)
        raw[live] = self.raw[pos]
        r = self.routes
        off = np.log(r.probability[route]) - np.log(r.visible[route])
        base[live] = (
            BETA * raw[live].astype(float)
            + off
            + self.public[sid[live]]
            + self.graph[pos]
            + self.terms[route]
            + self.dense[group[live]]
        )
        require(np.isfinite(base).all(), "invalid log price")
        return live, raw, base

    def verify(self, db, settings):
        i, j = np.nonzero(db.sid >= 0)
        live, native, base = self.get(i, db.sid[i, j], db.groups[i, j])
        require(
            live.all() and np.array_equal(native, db.native[i, j]) and np.array_equal(base, db.base[i, j]),
            "40569/70 prior drift",
        )
        result = price(db.groups, db.native, db.base, db.absolute, settings)
        require(np.array_equal(result, db.prices), "40569/70 scalar drift")
        return dict(
            positions=len(i), owners=sha(db.owners), scalar=sha(result), base=sha(base), native=sha(native)
        )


def common(owner, sid, db):
    i, j = np.nonzero(db.sid >= 0)
    keys = code(i, db.sid[i, j])
    order = keys.argsort()
    at, hit = lookup(keys[order], code(owner, sid))
    return hit, j[order[at]]


def axis(role, db):
    from scripts.discovery import cross_sid as source

    x = source.load(role)
    require(np.array_equal(x.owners, db.owners), "wrong release")
    shape = (len(db.owners), int(x.slot.max() + 1))
    loc = (x.owner, x.slot)
    require(len(np.unique(np.ravel_multi_index(loc, shape))) == len(x.owner), "aliased W1 addresses")
    if role == "w1":
        from scripts.discovery import atom_menu_inputs

        owners, rows, _, (i, j), expect = atom_menu_inputs.literal(("member", "written"))
        require(
            np.array_equal(owners, db.owners)
            and shape == expect
            and np.array_equal(i, x.owner)
            and np.array_equal(j, x.slot)
            and np.array_equal(x.member, (rows["member"] & ~rows["written"]).to_numpy()),
            "different member axis",
        )
    return x, shape, source.PINS[role]


def issue(role):
    root = ROOT / role
    root.mkdir(exist_ok=True, parents=True)
    db, params = inputs.catalogue(ROLES[role])
    x, shape, pin = axis(role, db)
    p = Prices(ROLES[role], db)
    witness = p.verify(db, params)
    print("restored frozen products", witness, flush=True)
    literal = x.allowed & x.member
    alias = (~literal) & x.member & (x.alias_sid >= 0) & ~(x.representative & ~x.allowed)
    sid = np.where(literal, x.sid, np.where(alias, x.alias_sid, -1)).astype(np.int32)
    group = np.where(literal, x.group, np.where(alias, x.alias_group, -1)).astype(np.int32)
    live, native, base = p.get(x.owner, sid, group)
    require((~live | (literal | alias)).all(), "non-member scored")
    sid[~live] = group[~live] = -1
    overlap, cols = common(x.owner, sid, db)
    require((~overlap | live).all(), "missing original offer")
    absolute = np.zeros_like(native)
    absolute[overlap] = db.absolute[x.owner[overlap], cols[overlap]]
    require(np.array_equal(base[overlap], db.base[x.owner[overlap], cols[overlap]]), "changed shared prior")
    # Distinct metric identities cannot share the same physical row within one owner.
    require(len(np.unique(code(x.owner[live], sid[live]))) == live.sum(), "duplicate representative")
    fields = dict(
        sid=sid,
        groups=group,
        native=native,
        base=base,
        absolute=absolute,
        member=x.member,
        eligible=live,
        literal=literal,
        alias=alias,
        shared=overlap,
    )
    arrays = dict(owners=db.owners)
    for name, values in fields.items():
        out = np.full(shape, -1 if name in ("sid", "groups") else 0, values.dtype)
        out[x.owner, x.slot] = values
        arrays[name] = out
    counts = {k: int(v.sum()) for k, v in fields.items() if v.dtype == bool}
    counts.update(
        exact=int((live & literal).sum()),
        other=int((live & alias).sum()),
        unrouted=int(((literal | alias) & ~live).sum()),
        masked=int((x.member & x.representative & ~x.allowed).sum()),
        owners=int(arrays["eligible"].any(1).sum()),
    )
    print("support", counts, flush=True)
    return dict(
        role=role,
        catalogue=inputs.CATALOGUE,
        gate=control.old.GATE,
        pin=pin,
        control=witness,
        settings=params,
        producer=digest(__file__),
        correction=digest(correction.__file__),
        counts=counts,
        payload=io.save(root / "prior.npz", **arrays),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=ROLES)
    role = parser.parse_args().role
    with usage.Scope() as scope:
        io.publish(ROOT / role / "prior.json", scope, **issue(role))
