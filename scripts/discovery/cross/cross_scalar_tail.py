"""Direct literal and canonical representative sensitivity for alternative W1 tautomers."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_menu_inputs as menu
from scripts.discovery import cross_scalar as prior
from scripts.discovery import cross_scalar_physical as physical
from scripts.discovery import (
    cross_sid,
    observed_bundle,
    observed_search,
    retrieval_v13,
    transfer_prior_history,
)
from scripts.discovery import observed_early as early
from scripts.discovery import observed_early_issue as basis
from scripts.discovery import observed_writer_query as query
from scripts.discovery.cross_scalar import inputs, io
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = prior.ROOT / "tail"
PRIMARY = "3e28aafdab71933b0667a8159a42a3760af532ca38d25c363200a8fc15a91500"


def candidates(x, s):
    nonrep = x.member & (x.sid >= 0) & ~x.representative
    require(nonrep.sum() == 1590, "unexpected W1 tail")
    sid = x.sid[nonrep]
    keyrows, key, ident = transfer_prior_history.mapping()
    rep = ident[sid].astype(np.int32)
    a, b = np.searchsorted(keyrows, sid), np.searchsorted(keyrows, rep)
    require(
        np.array_equal(keyrows[a], sid)
        and np.array_equal(keyrows[b], rep)
        and np.array_equal(key[a], key[b])
        and (key[a] != b"").all()
        and (sid != rep).all()
        and np.array_equal(ident[rep], rep),
        "uncertified equivalent",
    )
    grid = observed_search.catalogue()
    g = x.group[nonrep]
    require(((rep >= grid.off[g]) & (rep < grid.off[g] + grid.reps[g])).all(), "different formula")
    banned = observed_search.exclusions("history")
    denied = np.isin(rep, banned) | np.isin(sid, banned)
    address = np.flatnonzero(nonrep)
    owner = x.owner[address]
    i, j = np.nonzero(s.eligible)
    hit = np.isin(prior.code(owner, rep), prior.code(i, s.sid[i, j]))
    first = np.unique(prior.code(owner, rep), return_index=True)[1]
    keep = np.zeros(len(sid), bool)
    keep[first] = True
    ok = ~(denied | hit) & keep
    return (
        address[ok],
        rep[ok],
        dict(
            tail=len(sid),
            denied=int(denied.sum()),
            duplicate=int(hit.sum()),
            repeated=int((~keep).sum()),
            usable=int(ok.sum()),
        ),
    )


def prepare():
    ROOT.mkdir(exist_ok=True)
    s = physical.load("w1", PRIMARY)
    x = cross_sid.load("w1")
    db, _ = inputs.catalogue("history")
    selected, rep, audit = candidates(x, s)
    print(audit, flush=True)
    p = prior.Prices("history", db)
    at = x.owner[selected]
    live, raw, base = p.get(at, rep, x.group[selected])
    require(live.all(), "unserved equivalent")
    shared, col = prior.common(at, rep, db)
    prev = np.where(shared, db.absolute[at, col], 0)
    audit.update(shared=int(shared.sum()))
    # One independent direct parity witness per owner with previously priced positions.
    known = s.eligible[x.owner, x.slot]
    witness = np.flatnonzero(known)
    witness = witness[np.unique(x.owner[witness], return_index=True)[1]]
    n = len(selected)
    rows = np.r_[selected, witness]
    q = x.owner[rows]
    group = x.group[rows]
    literal = x.sid[rows]
    required = np.r_[literal, rep[~shared]]
    unique, back = np.unique(required, return_inverse=True)
    back = back.ravel()
    basis.assert_history(unique)
    lookup, valid = prior.lookup(p.keys, prior.code(q, group))
    require(valid.all(), "unsupported route")
    route = p.layout.routes[lookup]
    off = np.log(p.routes.probability[route]) - np.log(p.routes.visible[route])
    inc = p.terms[route]
    density = p.dense[group]
    del p
    graph = physical.graph
    columns = graph.reader.join(
        inputs.novel.physical.native.ordered(graph.mount.CATALOGUE / "graph", unique, graph.GRAPH)
    )
    public = observed_bundle.read_public(basis.ASSETS / "identity", unique, basis.PINS["identity"])
    pub = early.public_prices(public, early.public_table(basis.basis.load_weights()[-12:]))[back[: len(rows)]]
    owner = np.r_[q, at[~shared]]
    people, inverse, count = np.unique(owner, return_inverse=True, return_counts=True)
    require(count.max() <= 128, "owner exceeds one tile")
    inv = inverse.ravel()
    column = np.empty(len(inv), np.int32)
    column[np.argsort(inv, kind="stable")] = np.arange(len(inv)) - np.repeat(count.cumsum() - count, count)
    index = np.zeros((len(people), 128), np.int32)
    index[inv, column] = back + 1
    geom = inputs.novel.prepare(columns, index, db.values[people])
    sites = geom[0].source.sites[1:]
    codes, width = early.codes(sites)
    graphprice = np.empty(len(rows), np.float32)
    job = np.arange(len(rows), dtype=np.int64)
    early.accumulate(
        graphprice,
        codes,
        width,
        basis.basis.load("history", basis.TABLE, s.owners),
        back,
        job,
        job + 1,
        job,
        q,
    )
    ref = prior.BETA * s.native[x.owner[witness], x.slot[witness]].astype(float)
    replay = ref + off[n:] + pub[n:] + graphprice[n:] + inc[n:] + density[n:]
    require(np.array_equal(replay, s.base[x.owner[witness], x.slot[witness]]), "direct prior mismatch")
    with ThreadPoolExecutor(2) as pool:
        tile = inputs.pack(ROOT, "tail", geom, pool)
    owners, slots, _, drawing, bits = retrieval_v13.load(menu.PACK)
    require(
        np.array_equal(owners, s.owners) and np.array_equal(slots["owner"].to_numpy(), x.owner),
        "different literal order",
    )
    unique_bits, mapping = np.unique(drawing[rows], return_inverse=True)
    print(audit, tile, flush=True)
    payload = io.save(
        ROOT / "input.npz",
        owner=q,
        slot=x.slot[rows],
        group=group,
        rep=rep,
        raw=raw,
        base=base,
        shared=shared,
        prev=prev,
        people=people,
        inv=inv,
        column=column,
        off=off,
        pub=pub,
        graphprice=graphprice,
        inc=inc,
        density=density,
        bits=bits[unique_bits],
        mapping=mapping.ravel(),
    )
    return dict(
        program=digest(__file__),
        primary=PRIMARY,
        ident=transfer_prior_history.IDENT,
        source=cross_sid.PINS["w1"],
        audit=audit,
        tile=tile,
        payload=payload,
        table=basis.TABLE,
        public=basis.PINS["identity"],
    )


@torch.inference_mode()
def infer(pin):
    d = json.loads(checked(ROOT / "input.json", pin).read_bytes())
    require(d["program"] == digest(__file__) and d["primary"] == PRIMARY, "wrong source")
    x = io.load(ROOT / "input.npz", d["payload"])
    db, settings = inputs.catalogue("history")
    s = physical.load("w1", PRIMARY)
    physical.reader.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    with query.reader() as engine:
        require(engine.proof["reports"]["history"]["owners"] == sha(s.owners), "incorrect query order")
        native = engine(x.bits, x.owner, x.mapping)
    del engine
    net, params = physical.reader.state()
    require(params == settings, "different calibration")
    net.cuda()
    v, pair, marks, g = inputs.unpack(ROOT, "tail", d["tile"])
    require(np.array_equal(v.source.values, db.values[x.people]), "different measured ions")
    record, fields = physical.scans.columns("history")
    require(record["roster"] == sha(s.owners), "different scan order")
    pack = physical.device.Pack(v, pair, fields["features"].read()[0][x.people], marks, g)
    effects = pack.read(net, "combined", native_bf16=True)[x.inv, x.column]
    n = len(x.rep)
    common = (x.owner[n:], x.slot[n:])
    a = np.abs(native[n:] - s.native[common])
    b = np.abs(effects[n : len(native)] - s.absolute[common])
    checks = dict(n=len(a), native=float(a.max()), physical=float(b.max()), rms=float(np.sqrt(np.mean(b**2))))
    print("controls", checks, flush=True)
    require(a.max() < 2e-5 and b.max() < 0.1 and checks["rms"] < 0.01, "control drift")
    base = prior.BETA * native.astype(float) + x.off + x.pub + x.graphprice + x.inc + x.density
    loc = (x.owner[:n], x.slot[:n])
    require(s.member[loc].all() and not s.eligible[loc].any(), "different support")
    mask = s.eligible.copy()
    mask[loc] = True
    groups = s.groups.copy()
    groups[loc] = x.group[:n]
    raw, total, absolute = s.native.copy(), s.base.copy(), s.absolute.copy()
    raw[loc], total[loc], absolute[loc] = native[:n], base[:n], effects[:n]
    literal = prior.price(groups, raw, total, absolute, settings)
    x.prev[~x.shared] = effects[len(native) :]
    raw[loc], total[loc], absolute[loc] = x.raw, x.base, x.prev
    canonical = prior.price(groups, raw, total, absolute, settings)
    require(np.isfinite(canonical).all() and np.isfinite(literal).all(), "nonfinite alternate")
    payload = io.save(
        ROOT / "prices.npz",
        owners=s.owners,
        eligible=mask,
        groups=groups,
        literal=literal,
        canonical=canonical,
    )
    return dict(
        program=digest(__file__),
        primary=PRIMARY,
        source=pin,
        audit=d["audit"],
        controls=checks,
        payload=payload,
        fit=physical.reader.FIT,
        native=query.WEIGHTS,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def load(pin):
    d = json.loads(checked(ROOT / "prices.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__) and d["primary"] == PRIMARY and not d["promotion"], "bad sensitivity"
    )
    return io.load(ROOT / "prices.npz", d["payload"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin", nargs="?")
    args = parser.parse_args()
    with usage.Scope() as scope:
        info = infer(args.pin) if args.pin else prepare()
        io.publish(ROOT / ("prices.json" if args.pin else "input.json"), scope, **info)
