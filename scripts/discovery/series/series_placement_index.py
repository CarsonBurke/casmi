"""Conditional substituent rates by bounded rooted neighbourhoods outside a formula fold."""

import json

import numpy as np
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from casmi.structure.certify import _mix, csr_of
from scripts.discovery import series_mobile_pack as pack
from scripts.discovery import series_site as site

io, ROOT, corpus = site.io, site.ROOT, site.corpus
MOBILE = "6fadb08a7f529025ca5204ee04e705a4e9f9a7a1486791b0e8c2463ce714b1b9"
MASK = np.uint64(0xFFFFFFFFFFFFFC00)


@njit(cache=True)
def fold(z):
    # Additive across atoms, independent of how hydrogens are distributed.
    key = np.uint64(0)
    for v in z:
        key += _mix(np.uint64(v & 255)) + np.uint64((v >> 13) & 31) * _mix(np.uint64(1))
    return np.int64(_mix(key) & np.uint64(31))


@njit(cache=True, inline="always")
def atom(z, v):
    return _mix(np.uint64(z[v] & ((1 << 18) - 1)))


@njit(cache=True, inline="always")
def link(b, x):
    return _mix(np.uint64(b) * np.uint64(0x9E3779B97F4A7C15) + x)


@njit(cache=True)
def contexts(z, off, nbr, bond, r, skip):
    c1 = c2 = c3 = atom(z, r)
    for i in range(off[r], off[r + 1]):
        u = nbr[i]
        if u == skip:
            continue
        a = atom(z, u)
        d2 = d3 = a
        for j in range(off[u], off[u + 1]):
            v = nbr[j]
            if v == r:
                continue
            b = atom(z, v)
            d2 += link(bond[j], b)
            for k in range(off[v], off[v + 1]):
                w = nbr[k]
                if w != u:
                    b += link(bond[k], atom(z, w))
            d3 += link(bond[j], _mix(b))
        c1 += link(bond[i], a)
        c2 += link(bond[i], _mix(d2))
        c3 += link(bond[i], _mix(d3))
    return _mix(c1) & MASK, _mix(c2) & MASK, _mix(c3) & MASK


@njit(cache=True, nogil=True)
def events(ids, starts, edge, groups, graph):
    out = np.empty((3, len(edge)), np.uint64)
    size = 0
    for i in range(len(ids)):
        if starts[i] == starts[i + 1]:
            continue
        z, e, b = corpus.graphs._native(ids[i], *graph)
        f = fold(z)
        off, nbr, bond = csr_of(len(z), e, b)
        for k in range(starts[i], starts[i + 1]):
            token = np.searchsorted(groups, edge[k]["f1"])
            if token >= len(groups) or groups[token] != edge[k]["f1"]:
                continue
            cut = edge[k]["f5"]
            if cut < 0:
                r = -1 - cut
                skip = -1
                z[r] -= corpus.H
            else:
                r = e[cut // 2, cut & 1]
                skip = e[cut // 2, 1 - (cut & 1)]
            env = contexts(z, off, nbr, bond, r, skip)
            if cut < 0:
                z[r] += corpus.H
            for radius in range(3):
                out[radius, size] = env[radius] | np.uint64((token << 5) + f)
            size += 1
    return out[:, :size]


def run(scope):
    doc = json.loads(checked(ROOT / "mobile.json", MOBILE).read_bytes())
    # Only graph CSR arrays are reused from the public release. Restrict every id to signed donor rows.
    direct = pack.mobile.restore(ROOT / "mobile", doc["manifest"], "search")
    g = tuple(direct[k] for k in ("ao", "atom", "bo", "bond", "kind"))
    del direct
    with np.load(checked(corpus.SOURCE, corpus.ADMITTED)) as data:
        ids = np.cumsum(data["gaps"], dtype=np.int64) - 1
        full = ids[np.unpackbits(data["natural"], count=len(ids)).astype(bool)].astype(np.int32)
    sid = corpus.roster()
    pos = np.searchsorted(full, sid)
    io.require(io.sha(full) == doc["roster"] and np.array_equal(full[pos], sid), "wrong source population")
    e = pack.links.read()
    ptr = np.r_[np.searchsorted(e["f4"], sid), len(e)]
    groups = np.sort(site.read()[3])
    h = int(np.searchsorted(groups, np.uint64(corpus.digest(np.array([0], np.int64)))))
    io.require(int(groups[h]) == corpus.digest(np.array([0], np.int64)), "missing control")
    x = events(pos, ptr, e, groups, g)
    print("events", x.shape, flush=True)
    out = {"tokens": groups}
    for i, r in enumerate(x):
        v, count = np.unique(r, return_counts=True)
        out[f"k{i}"] = v
        out[f"p{i}"] = np.r_[0, count.cumsum()].astype(np.int32)
        print(i, len(v), flush=True)
    payload = io.save(ROOT / "placement.npz", **out)
    io.publish(
        ROOT / "placement.json",
        scope,
        payload=payload,
        program=io.digest(__file__),
        bank=pack.links.PIN,
        graph=MOBILE,
        control=h,
        events=x.shape[1],
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
