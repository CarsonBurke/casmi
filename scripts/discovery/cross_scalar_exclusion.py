"""Reprice only changed exact slots after the alternate candidate search removed direct references."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import cross_scalar as prior
from scripts.discovery import cross_scalar_physical as run
from scripts.discovery import cross_sid
from scripts.discovery.cross_scalar import inputs, io
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = prior.ROOT / "exclusion"
ROLE = "prospective"


def recover(x, s, db, p):
    live, raw, base = p.get(x.owner, x.sid, x.group)
    live &= x.member & x.allowed
    sid = np.where(live, x.sid, -1)
    group = np.where(live, x.group, -1)
    raw[~live] = base[~live] = 0
    require(len(np.unique(prior.code(x.owner[live], sid[live]))) == live.sum(), "repeated SID")
    absolute = np.zeros_like(raw)
    shared = np.zeros_like(live)
    counts = {}
    for label, source in (("40570", db), ("primary", s)):
        overlap, index = prior.common(x.owner, sid, source)
        i = x.owner[overlap]
        loc = i, index[overlap]
        require(
            (~overlap | live).all()
            and np.array_equal(raw[overlap], source.native[loc])
            and np.array_equal(base[overlap], source.base[loc])
            and np.array_equal(group[overlap], source.groups[loc]),
            "inconsistent pricing",
        )
        values = source.absolute[loc]
        both = shared[overlap]
        require(np.array_equal(absolute[overlap][both], values[both]), "changed reused effect")
        counts[label] = int(overlap.sum())
        absolute[overlap] = values
        shared |= overlap
    counts.update(
        member=int(x.member.sum()),
        eligible=int(live.sum()),
        shared=int(shared.sum()),
        added=int((live & ~shared).sum()),
        owners=int(np.unique(x.owner[live]).size),
    )
    shape = (len(x.owners), int(x.slot.max()) + 1)
    fields = dict(
        sid=sid,
        groups=group,
        native=raw,
        base=base,
        absolute=absolute,
        eligible=live,
        shared=shared,
        member=x.member,
    )
    out = dict(owners=x.owners)
    for key, values in fields.items():
        target = np.full(shape, -1 if key in ("sid", "groups") else 0, values.dtype)
        target[x.owner, x.slot] = values
        out[key] = target
    return SimpleNamespace(**out), counts


def prepare(pin):
    ROOT.mkdir(exist_ok=True)
    s = run.load(ROLE, pin)
    x = cross_sid.load("exclusion")
    db, settings = inputs.catalogue(ROLE)
    require(
        np.array_equal(x.owners, s.owners)
        and np.array_equal(x.owners, db.owners)
        and np.unique(x.owner).size == 730,
        "wrong roster",
    )
    p = prior.Prices(ROLE, db)
    control = p.verify(db, settings)
    z, counts = recover(x, s, db, p)
    del p
    print(counts, flush=True)
    blocks = list(run.addresses(z))
    union = np.unique(
        np.concatenate([z.sid[o[i], slot[i, j]] for _, o, slot in blocks for i, j in [np.nonzero(slot >= 0)]])
    )
    graph = run.graph
    cols = graph.reader.join(
        inputs.novel.physical.native.ordered(graph.mount.CATALOGUE / "graph", union, graph.GRAPH)
    )
    tiles = {}
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for key, o, slot in blocks:
            i, j = np.nonzero(slot >= 0)
            sid = z.sid[o[i], slot[i, j]]
            rows, back = np.unique(sid, return_inverse=True)
            index = np.zeros_like(slot)
            index[i, j] = back.ravel() + 1
            local = inputs.joint.drawings.gather(cols, np.searchsorted(union, rows))
            geometry = inputs.novel.prepare(local, index, db.values[o])
            ref = inputs.pack(ROOT, "g" + key, geometry, pool)
            ref.update(sid=sha(sid), owner=sha(o), slot=sha(slot))
            tiles[key] = ref
            print(key, ref, flush=True)
            del geometry, local
    return dict(
        source=pin,
        catalogue=inputs.CATALOGUE,
        program=digest(__file__),
        control=control,
        graph=graph.GRAPH,
        proof=cross_sid.PINS["exclusion"],
        tiles=tiles,
        counts=counts,
        payload=io.save(ROOT / "prior.npz", **vars(z)),
    )


def read(pin):
    d = json.loads(checked(ROOT / "prior.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__)
        and d["graph"] == run.graph.GRAPH
        and d["catalogue"] == inputs.CATALOGUE
        and not d["promotion"],
        "wrong assignment",
    )
    return d, io.load(ROOT / "prior.npz", d["payload"])


def infer(pin):
    import torch

    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "nonstandard CUBLAS")
    d, x = read(pin)
    db, settings = inputs.catalogue(ROLE)
    record, fields = run.scans.columns(ROLE)
    require(
        sha(x.owners) == record["roster"] == sha(db.owners) and sha(db.values) == record["values"],
        "different measured axis",
    )
    scan = fields["features"].read()[0]
    run.reader.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    net, params = run.reader.state()
    net.cuda()
    require(net.calibration() == settings == params, "changed calibration")
    errors = []
    seen = x.shared.copy()
    for key, o, slot in run.addresses(x):
        ref = d["tiles"][key]
        v, pair, marks, g = inputs.unpack(ROOT, "g" + key, ref)
        i, j = np.nonzero(slot >= 0)
        loc = o[i], slot[i, j]
        require(
            ref["slot"] == sha(slot)
            and ref["sid"] == sha(x.sid[loc])
            and ref["owner"] == sha(o)
            and np.array_equal(v.source.values, db.values[o])
            and np.array_equal(v.source.index > 0, slot >= 0),
            "crossed positions",
        )
        pack = run.device.Pack(v, pair, scan[o], marks, g)
        values = pack.read(net, "combined", native_bf16=True)[i, j]
        keep = x.shared[loc]
        errors.append((x.absolute[loc] - values)[keep])
        x.absolute[loc] = np.where(keep, x.absolute[loc], values)
        seen[loc] = True
        del pack, v, pair, marks, g
    delta = np.abs(np.concatenate(errors))
    require(
        np.array_equal(x.eligible, seen)
        and len(delta) == x.shared.any(1).sum()
        and np.sqrt(np.mean(delta**2)) < 0.02,
        "support or numerical drift",
    )
    scores = run.contextual(x, x.absolute, settings, x.eligible)
    return dict(
        program=digest(__file__),
        prior=pin,
        fit=run.reader.FIT,
        settings=settings,
        counts=d["counts"],
        witnesses=len(delta),
        maximum=float(delta.max()),
        rms=float(np.sqrt(np.mean(delta**2))),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        payload=io.save(ROOT / "scalar.npz", absolute=x.absolute, scalar=scores),
    )


def load(pin):
    d = json.loads(checked(ROOT / "scalar.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__)
        and d["fit"] == run.reader.FIT
        and not d["promotion"]
        and d["settings"] == run.reader.PARAMETERS,
        "changed scalar",
    )
    _, x = read(d["prior"])
    y = io.load(ROOT / "scalar.npz", d["payload"])
    require(
        np.array_equal(run.contextual(x, y.absolute, d["settings"], x.eligible), y.scalar),
        "changed correction",
    )
    x.absolute, x.scalar = y.absolute, y.scalar
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prior", "scalar"))
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        issue = prepare if args.stage == "prior" else infer
        io.publish(ROOT / (args.stage + ".json"), scope, **issue(args.pin))
