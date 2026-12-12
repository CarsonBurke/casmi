"""Unpack frozen 40469 menus to public, graph, route, native and chemical terms."""

import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import cross_prior_attribution_native as archive
from scripts.discovery import cross_scalar as prior
from scripts.discovery import cross_scalar_physical as physical
from scripts.discovery.cross_prior_attribution_native import ROOT, io, tail
from scripts.discovery.refit_model_data import digest, require, sha

NATIVE = "ef6229f64720ae55e8891da1ba7d725b53c6df9e4cf594ecf52887a9e04e9c84"
NAMES = ("native", "public", "graph", "route", "chemistry", "context")
ALTERNATE = ("native", "public", "graph", "chemistry")
PARAMS = physical.reader.PARAMETERS


def restore(groups, native, base, corrected):
    """Reconstruct the unweighted FP32 response of an overlap-corrected formula group."""
    a, b, sigma = PARAMS
    require(sigma == 0, "conditional kernel is not invertible this way")
    i, j = np.nonzero(groups >= 0)
    order = np.lexsort((groups[i, j], i))
    i, j = i[order], j[order]
    g = groups[i, j]
    starts = np.r_[0, 1 + np.flatnonzero((i[1:] != i[:-1]) | (g[1:] != g[:-1]))]
    w = prior.BETA * native[i, j].astype(float)
    z = corrected[i, j]
    delta = np.logaddexp.reduceat(z + (a - b) * w, starts) - np.logaddexp.reduceat(z, starts)
    absolute = np.zeros_like(native)
    absolute[i, j] = z - base[i, j] + a * w - np.repeat(delta, np.diff(np.r_[starts, len(z)]))
    return absolute


def unpack(p, i, sid, group):
    where, ok = prior.lookup(p.keys, prior.code(i, group))
    compact, match = prior.lookup(p.bank.sid, sid)
    require(
        ok.all()
        and match.all()
        and (compact >= p.layout.starts[where]).all()
        and (compact < p.layout.ends[where]).all(),
        "unreachable issued slot",
    )
    pos = p.layout.slot[where] + compact - p.layout.starts[where]
    route = p.layout.routes[where]
    r = p.routes
    return dict(
        native=p.raw[pos],
        public=p.public[sid],
        graph=p.graph[pos],
        off=np.log(r.probability[route]) - np.log(r.visible[route]),
        products=p.terms[route],
        density=p.dense[group],
    )


def component(x, mask, k, alt):
    return getattr(alt if alt is not None and k in mask else x, NAMES[k])


def score(x, mask=63, alt=None):
    """Intervene before applying both scalar normalizers."""
    if alt is not None:
        keys = {NAMES.index(name) for i, name in enumerate(ALTERNATE) if mask & (1 << i)}
        mask = 63
    else:
        keys = set()

    def pick(k):
        return component(x, keys, k, alt) if mask & (1 << k) else 0.0

    native = pick(0)
    weighted = prior.BETA * native.astype(float) if mask & 1 else 0.0
    val = weighted + (x.off if mask & 8 else 0.0) + pick(1) + pick(2)
    if mask & 8:
        val = val + x.products + x.density
    val = np.broadcast_to(val, x.groups.shape)
    if not mask & 32 or not mask & 1:
        return val + pick(4)
    return prior.correction.price(x.groups, weighted, val, np.broadcast_to(pick(4), x.groups.shape), PARAMS)


def write(key, groups, ok, parts, scalar, expected):
    arrays = {"groups": np.where(ok, groups, -1)}
    for name, x in parts.items():
        out = np.zeros(groups.shape, x.dtype)
        out[ok] = x
        arrays[name] = out
    m = SimpleNamespace(**arrays)
    base = score(m, 15)
    require(np.array_equal(base, expected), "different base")
    diff = float(np.max(np.abs(score(m) - scalar)))
    print(key, "max abs price error", diff, flush=True)
    require(diff <= 1e-11 and (key not in ("history", "w1") or diff == 0), "failed contextual reconstruction")
    return dict(
        positions=int(ok.sum()),
        scalar=sha(scalar),
        error=diff,
        payload=io.save(ROOT / (key + ".npz"), **arrays),
    )


def produce():
    db, _ = prior.inputs.catalogue("history")
    s = physical.load("w1", tail.PRIMARY)
    t = tail.load(archive.ALT)
    x, d = archive.source()
    meta = json.loads(checked(ROOT / "native.json", NATIVE).read_bytes())
    require(
        meta["source"] == archive.PIN
        and meta["input"] == digest(archive.__file__)
        and meta["error"] == d["controls"]["native"],
        "different contraction",
    )
    direct = io.load(ROOT / "native.npz", meta["payload"]).native
    require(np.array_equal(s.owners, db.owners) and np.array_equal(t.owners, s.owners), "owner drift")
    p = prior.Prices("history", db)
    reports = {}
    for key, z, valid, scalar in (("history", db, db.sid >= 0, db.prices), ("w1", s, s.eligible, s.scalar)):
        rows = unpack(p, np.nonzero(valid)[0], z.sid[valid], z.groups[valid])
        rows["chemistry"] = z.absolute[valid]
        require(np.array_equal(rows["native"], z.native[valid]), "changed native")
        reports[key] = write(key, z.groups, valid, rows, scalar, z.base)
    n = len(x.rep)
    loc = x.owner[:n], x.slot[:n]
    added = t.eligible & ~s.eligible
    require(
        added.sum() == n and added[loc].all() and np.array_equal(t.groups[loc], x.group[:n]), "wrong tail"
    )
    canonical = unpack(p, loc[0], x.rep, x.group[:n])
    require(np.array_equal(canonical["native"], x.raw), "different representative")
    literal = dict(
        native=direct,
        public=x.pub[:n],
        graph=x.graphprice[:n],
        off=x.off[:n],
        products=x.inc[:n],
        density=x.density[:n],
    )
    del p
    main = io.load(ROOT / "w1.npz", reports["w1"]["payload"])
    for name, tailparts, price in (("canonical", canonical, t.canonical), ("literal", literal, t.literal)):
        values = {}
        for field, v in tailparts.items():
            full = getattr(main, field).copy()
            full[loc] = v
            values[field] = full
        values["groups"] = t.groups
        m = SimpleNamespace(**values)
        base = score(m, 15)
        require(
            np.array_equal(base[s.eligible], s.base[s.eligible])
            and (name != "canonical" or np.array_equal(base[loc], x.base)),
            "different common prior",
        )
        absolute = restore(t.groups, m.native, base, price)
        require(
            np.allclose(absolute[s.eligible], s.absolute[s.eligible], rtol=0, atol=1e-11), "incorrect inverse"
        )
        absolute[s.eligible] = s.absolute[s.eligible]
        values.pop("groups")
        values["chemistry"] = absolute
        reports[name] = write(
            name, t.groups, t.eligible, {k: v[t.eligible] for k, v in values.items()}, price, base
        )
    return dict(
        program=digest(__file__),
        roster=sha(s.owners),
        catalogue=prior.inputs.CATALOGUE,
        scalar=tail.PRIMARY,
        alternate=archive.ALT,
        native=NATIVE,
        settings=PARAMS,
        reports=reports,
    )


def load(pin):
    d = json.loads(checked(ROOT / "issue.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__) and d["settings"] == PARAMS and not d["promotion"], "changed game"
    )
    return {k: io.load(ROOT / (k + ".npz"), v["payload"]) for k, v in d["reports"].items()}


if __name__ == "__main__":
    with usage.Scope() as scope:
        io.publish(ROOT / "issue.json", scope, **produce())
