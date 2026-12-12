"""Issue canonical drawings for precommitted top slots, preserving exact eligibility."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as export
from casmi.structure.digests import DigestStore
from scripts.discovery import guided_fit_rank as rank
from scripts.discovery.refit_model_data import digest, require

ev = rank.ev
p = ev.p
ROOT = rank.ROOT
io = rank.io


@njit(cache=True, nogil=True)
def encode(start, stop, graph, code, site, keys, raw, off):
    for i in range(start, stop):
        c = p.make(code[i], graph, site[i])
        if not len(c) or p.law.digest(c) != keys[i] or len(c) != off[i + 1] - off[i]:
            raise ValueError("wrong certificate")
        raw[off[i] : off[i + 1]] = c


def load(pin):
    d = json.loads(checked(ROOT / "draw.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__) and d["products"] == ev.bits.PIN and not d["promotion"],
        "unbound draw",
    )
    return io.load(ROOT / "draw.npz", d["payload"]), d["rank"]


def issue(scope, pin):
    r = rank.load(pin)
    x = ev.bits.products()
    graph, _, _ = p.source()
    live = r.product >= 0
    use, ix = np.unique(r.product[live], return_inverse=True)
    index = np.zeros(live.shape, np.int32)
    index[live] = ix + 1
    code, site, keys = x.code[use], x.site[use], x.keys[use]
    row = code // 8
    add = np.array([0, 1, 1, 0, 0, 2, 3])[code % 8]
    off = np.r_[0, np.cumsum(1 + np.diff(graph[0])[row] + np.diff(graph[2])[row] + 2 * add)]
    raw = np.empty(off[-1], np.int32)

    def fill(i, graph=graph):
        encode(i, min(i + 4096, len(use)), graph, code, site, keys, raw, off)

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        list(pool.map(fill, range(0, len(use), 4096)))
    del graph
    sk = export.skeletons(raw, off)
    require(sk.all(), "unknown skeleton")
    sid = p.geo.near.plan.blind.load(p.geo.near.plan.PLAN).sid
    ds = DigestStore()
    ds.check()
    old_sk = ds.skeleton[sid]
    require(old_sk.all(), "unknown db skeleton")
    gen = np.r_[np.uint64(0), sk][index]
    same = gen[:, :, None] == old_sk[:, None, :]
    paired = (gen[:, :, None] == gen[:, None, :]) & (index[:, :, None] != index[:, None, :])
    db = np.unique(sid[same.any(1)])
    ids = np.unique(index[same.any(2) | paired.any(2)])
    require((ids > 0).all(), "padded key")
    print("drawings", len(use), "DB ambiguities", len(db), "guided", len(ids), flush=True)
    payload = io.save(
        ROOT / "draw.npz", keys=keys, index=index, raw=raw, off=off, sk=sk, sid=sid, db=db, ids=ids
    )
    io.publish(
        ROOT / "draw.json",
        scope,
        program=digest(__file__),
        rank=pin,
        products=ev.bits.PIN,
        payload=payload,
        n=len(use),
        public=len(db),
        ids=len(ids),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        issue(scope, parser.parse_args().pin)
