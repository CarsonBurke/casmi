"""Issue native graphs, physical coordinates and alias tokens without answer access."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi import chem
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import guided_fit_draw as draw
from scripts.discovery import rival_mask_alias as alias
from scripts.discovery import rival_mask_collision as collision
from scripts.discovery import rival_mask_physical as physical
from scripts.discovery import rival_mask_render as render
from scripts.discovery.refit_model_data import digest, require

ROOT = draw.ROOT
io = draw.io


def read(name, pin):
    d = json.loads(checked(ROOT / (name + ".json"), pin).read_bytes())
    require(
        not d["promotion"] and d["program"] == digest(__file__) and d["stage"] == name,
        "foreign materialization",
    )
    return d


def publish(name, scope, **kw):
    io.publish(ROOT / (name + ".json"), scope, stage=name, program=digest(__file__), **kw)


def spell(scope, pin):
    d, _ = draw.load(pin)
    chunks = []
    for i in range(0, len(d.keys), render.CHUNK):
        chunks.append(render.encode(d, i, min(i + render.CHUNK, len(d.keys))))
    data = render.concatenate(chunks)
    del chunks
    payload = io.save(ROOT / "render.npz", **data)
    publish(
        "render",
        scope,
        draw=pin,
        producer=digest(render.__file__),
        payload=payload,
        valid=len(data["atom_off"]) - 1,
        total=len(d.keys),
    )


def public(scope, pin):
    d, _ = draw.load(pin)
    known = collision.public(d.db)
    take = known == b""
    table = collision.tables
    counts = {}
    if take.any():
        names = collision.observed_bundle.read_smiles(
            table.ASSETS / "identity", d.db[take], table.PINS["identity"]
        )
        known[take] = chem.MetricKeys().keys(names.tolist(), workers=grant(), chunk=16, counts=counts)
    require((known != b"").all(), "missing public key")
    print(counts, flush=True)
    payload = io.save(ROOT / "public.npz", db=d.db, keys=known)
    publish("public", scope, draw=pin, payload=payload, counts=counts)


def inputs(pin):
    doc = read("render", pin)
    d, _ = draw.load(doc["draw"])
    g = io.load(ROOT / "render.npz", doc["payload"])
    valid = np.r_[False, np.diff(g.off) > 0]
    require(len(g.off) == len(d.keys) + 1 and valid.sum() == len(g.atom_off) - 1, "wrong materialization")
    return doc, d, g, valid


def aliases(scope, pin, public_pin):
    doc, d, g, valid = inputs(pin)
    ref = read("public", public_pin)
    db = io.load(ROOT / "public.npz", ref["payload"])
    require(ref["draw"] == doc["draw"] and np.array_equal(db.db, d.db), "public key mismatch")
    ids = d.ids[valid[d.ids]]
    words = np.zeros(len(valid), "S14")
    counts = {}
    words[ids] = chem.MetricKeys().keys(alias.names(g, ids), workers=grant(), chunk=16, counts=counts)
    require((words[ids] != b"").all(), "unresolved key")
    at = np.minimum(np.searchsorted(db.db, d.sid), len(db.db) - 1)
    original = np.where(db.db[at] == d.sid, db.keys[at], b"")
    index = np.where(valid[d.index], d.index, 0)
    tokens = alias.classes(index, original, words[index])
    shared = int(((tokens[:, 16:] > 0) & (tokens[:, 16:] <= 16)).sum())
    print(len(ids), shared, counts, flush=True)
    payload = io.save(ROOT / "alias.npz", tokens=tokens, words=words)
    publish(
        "alias",
        scope,
        render=pin,
        public=public_pin,
        payload=payload,
        resolved=len(ids),
        shared=shared,
        counts=counts,
    )


def topology(scope, pin):
    _, d, g, valid = inputs(pin)
    index = np.where(valid[d.index], valid.cumsum()[d.index], 0).astype(np.int32)
    graph = physical.table(g, index)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        first, second, stats = physical.build.coordinates(pool, graph)
    print(stats, flush=True)
    files = {
        name: io.save(ROOT / (name + ".npz"), **data)
        for name, data in (("graphs", dict(index=index)), ("bridges", first), ("pairs", second))
    }
    publish("physical", scope, render=pin, drawings=int(valid.sum()), stats=stats, **files)
