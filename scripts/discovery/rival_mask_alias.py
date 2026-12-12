"""Exact public-key and generated-key alias classes, before any answer access."""

import argparse
import json

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import rival_mask_public as public
from scripts.discovery.refit_model_data import digest, require

render = public.collision.render
draw = render.draw
ROOT = render.ROOT
blind = render.blind
PUBLIC = "f7d4459a0dde3ea508bdfa3d3edea09d187cbe615b72e490c1e7244d40bfa6aa"


def read_public():
    rec = json.loads(checked(ROOT / "public.json", PUBLIC).read_bytes())
    require(
        rec["program"] == digest(public.__file__) and rec["collision"] == public.PIN and not rec["promotion"],
        "changed public keys",
    )
    return blind.io.load(ROOT / "public.npz", rec["payload"])


def names(graph, ids):
    require((ids > 0).all() and (ids < len(graph.off)).all(), "invalid drawing")
    return [graph.heap[graph.off[j - 1] : graph.off[j]].tobytes().decode("ascii") for j in ids]


def classes(index, db, h):
    """Reserve all public classes first. Classes are internal equality tokens only."""
    n, width = index.shape
    out = np.tile(np.arange(1, 17 + width, dtype=np.uint8), (n, 1))
    for j in range(width):
        active = index[:, j] > 0
        keyed = active & (h[:, j] != b"")
        prior = np.zeros(n, np.uint8)
        for k in range(j):
            same = (index[:, k] == index[:, j]) | (keyed & (h[:, k] == h[:, j]))
            prior[same] = out[same, 16 + k]
        for k in range(16):
            same = keyed & (db[:, k] == h[:, j])
            require(not (same & (prior > 0) & (prior != k + 1)).any(), "conflicting metric keys")
            prior[same] = k + 1
        out[:, 16 + j] = np.where(active, np.where(prior > 0, prior, 17 + j), 0)
    return out


def read(pin):
    doc = json.loads(checked(ROOT / "alias.json", pin).read_bytes())
    require(
        doc["public"] == PUBLIC and doc["program"] == digest(__file__) and not doc["promotion"],
        "changed alias proof",
    )
    return blind.io.load(ROOT / "alias.npz", doc["payload"]), doc["render"]


def issue(scope, pin):
    d = draw.load(render.PIN)
    g = render.read(pin, "render")
    db = read_public()
    source = public.load()
    require(np.array_equal(db.db, source.db) and len(g.off) == len(d.keys) + 1, "wrong axis")
    valid = np.r_[False, np.diff(g.off) > 0]
    ids = source.ids[valid[source.ids]]
    words = np.zeros(len(valid), "S14")
    counts = {}
    words[ids] = chem.MetricKeys().keys(names(g, ids), workers=grant(), chunk=16, counts=counts)
    require((words[ids] != b"").all(), "unresolved generated ambiguity")
    loc = np.minimum(np.searchsorted(db.db, d.sid), len(db.db) - 1)
    original = np.where(db.db[loc] == d.sid, db.keys[loc], b"")
    index = np.where(valid[d.index], d.index, 0)
    fresh = words[index]
    tokens = classes(index, original, fresh)
    old = (tokens[:, 16:] <= 16) & (tokens[:, 16:] > 0)
    stats = dict(
        generated=len(ids),
        public=len(db.db),
        counts=counts,
        failed=int((~valid[1:]).sum()),
        shared=int(old.sum()),
    )
    print(stats, flush=True)
    payload = blind.io.save(ROOT / "alias.npz", tokens=tokens, words=words)
    blind.io.publish(
        ROOT / "alias.json",
        scope,
        program=digest(__file__),
        render=pin,
        public=PUBLIC,
        payload=payload,
        stats=stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        issue(scope, parser.parse_args().pin)
