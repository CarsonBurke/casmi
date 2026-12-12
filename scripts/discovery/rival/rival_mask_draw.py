"""Canonical H dictionary and skeleton ambiguities for every potential winner."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as export
from casmi.structure.digests import DigestStore
from scripts.discovery import rival_mask_rank as rank
from scripts.discovery.refit_model_data import digest, require

p = rank.p
blind = p.blind
ROOT = p.ROOT
PIN = "b15f864a30f348d05d4041b6e8e4093ae245f8b1f1f06168892e5f250bc44a8d"
K = 4


@njit(cache=True, nogil=True)
def encode(graph, source, ops, keys, off, raw):
    for j, row in enumerate(source):
        a, b, c = p.draw(row, ops[j], graph)
        x = p.law.local.code(a, b, c)
        if not len(x) or p.law.certify.digest(x) != keys[j] or len(x) != off[j + 1] - off[j]:
            raise ValueError("foreign certificate")
        raw[off[j] : off[j + 1]] = x


def dictionary(x, r, graph):
    keep = r.index[:, :, :K].reshape(len(r.index), -1)
    live = keep >= 0
    keys, first, inverse = np.unique(x.keys[keep[live]], return_index=True, return_inverse=True)
    index = np.zeros(keep.shape, np.int32)
    index[live] = inverse + 1
    selected = keep[live][first]
    parent = np.searchsorted(x.ptr, selected, side="right") - 1
    source = x.row[parent]
    ao, bo = graph[:2]
    sizes = 1 + ao[source + 1] - ao[source] + bo[source + 1] - bo[source]
    off = np.r_[0, sizes.cumsum()]
    raw = np.empty(off[-1], np.int32)

    def block(i):
        sl = slice(i, i + 8192)
        encode(graph, source[sl], x.op[selected[sl]], keys[sl], off[i : i + 8193], raw)

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        list(pool.map(block, range(0, len(keys), 8192)))
    sk = export.skeletons(raw, off)
    require(sk.all(), "unknown generated skeleton")
    return dict(index=index, keys=keys, off=off, raw=raw, sk=sk)


def ambiguities(index, keys, sk, old_id, old_sk):
    """One union for resolution work. Actual alias removal uses visible slots only."""
    new = np.r_[np.uint64(0), keys][index]
    skeleton = np.r_[np.uint64(0), sk][index]
    require(old_sk.all() and old_id.all(), "unresolved public chemistry")
    between = (skeleton[:, :, None] == old_sk[:, None, :]) & (new[:, :, None] != old_id[:, None, :])
    within = (skeleton[:, :, None] == skeleton[:, None, :]) & (new[:, :, None] != new[:, None, :])
    return between.any(1), between.any(2) | within.any(2)


def load(pin):
    d = json.loads(checked(ROOT / "draw.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__) and d["ranks"] == PIN and not d["promotion"],
        "wrong released H dictionary",
    )
    return blind.io.load(ROOT / "draw.npz", d["payload"])


def run(scope):
    r, _ = rank.load(PIN)
    x = p.load(rank.producer.bits.PRODUCTS)
    _, graph = p.read_geometry()
    t = perf_counter()
    output = dictionary(x, r, graph)
    print("dictionary", len(output["keys"]), len(output["raw"]), perf_counter() - t, flush=True)
    sid = blind.load(p.geometry.PIN).sid
    ds = DigestStore()
    ds.check()
    old_id, old_sk = ds.identity[sid], ds.skeleton[sid]
    old, new = ambiguities(output["index"], output["keys"], output["sk"], old_id, old_sk)
    db_keys = np.unique(sid[old])
    h_keys = np.unique(output["index"][new])
    require((h_keys > 0).all(), "padded comparison")
    print("ambiguous", len(db_keys), len(h_keys), flush=True)
    payload = blind.io.save(
        ROOT / "draw.npz", **output, sid=sid, old_id=old_id, old_sk=old_sk, db_keys=db_keys, h_keys=h_keys
    )
    blind.io.publish(
        ROOT / "draw.json",
        scope,
        program=digest(__file__),
        ranks=PIN,
        payload=payload,
        db=len(db_keys),
        generated=len(h_keys),
        k=K,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
