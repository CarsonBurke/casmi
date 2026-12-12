"""Gather unchanged K1/K2/K3, derive cut coordinates on new twins, relabel both identically."""

from types import SimpleNamespace

import numpy as np
from numba import njit

from scripts.discovery import atom_three_build as cubic
from scripts.discovery import atom_three_plan as plan
from scripts.discovery import atom_three_store as three
from scripts.discovery import atom_twins_graph as edits
from scripts.discovery import atom_two_build as make
from scripts.discovery import atom_two_store as two
from scripts.discovery.refit_model_data import require

build = make.build
one = two.k1


def source():
    a, b, c = (s.ROOT / "fit" for s in (one, two, three))
    first = plan.read_receipt(a / "receipt.json", one.PINS["fit"])
    second = plan.read_receipt(b / "receipt.json", two.PINS["fit"])
    third = three._proof("fit", three.PINS["fit"])
    n = first["drawings"]
    p = first["bridges"]
    r = second["rows"]
    m = third["stats"]["total"]
    require(n == second["drawings"] == third["stats"]["drawings"], "mismatched physical extent")

    def load(root, doc, fields):
        return {k: build.read(root, doc, k, dt, shape) for k, (dt, shape) in fields.items()}

    left = load(
        a,
        first,
        dict(
            offsets=("<i4", (n + 1,)),
            u=("u1", (p,)),
            v=("u1", (p,)),
            mass=("<f4", (p, 2)),
            total=("<f4", (n,)),
        ),
    )
    right = load(
        b,
        second,
        dict(
            offsets=("<i4", (n + 1,)),
            u=("u1", (r,)),
            v=("u1", (r,)),
            prefix=("<f4", (r,)),
            span=("<i2", (p,)),
        ),
    )
    upper = load(
        c, third, dict(offsets=("<i4", (n + 1,)), active=("?", (n,)), mass=("<f4", (m,)), path=("<i4", (m,)))
    )
    return left, right, upper


def take(offsets, ids):
    start = offsets[ids]
    length = offsets[ids + 1] - start
    off = np.r_[np.int32(0), np.cumsum(length, dtype=np.int32)]
    index = np.repeat(start - off[:-1], length) + np.arange(off[-1], dtype=np.int32)
    return off, index


def rows(graph, ids):
    ao, bo, a, b = graph
    x, ix = take(ao, ids)
    y, iy = take(bo, ids)
    return x, y, a[ix], b[iy]


def fresh(pool, graph, index):
    g = rows(graph, np.r_[np.int32(0), index])
    lookup = np.full(len(index) + 1, -1, np.int32)
    for x in g:
        x.setflags(write=False)
    left = build.generate(pool, g, build.empty(), lookup)
    bridge = left["offsets"], left["u"], left["v"]
    missing = tuple(
        np.empty(shape, dtype) for shape, dtype in [(0, "i4"), ((0, 24), "u1"), (0, "u1"), ((0, 2), "i4")]
    )
    for x in bridge + missing:
        x.setflags(write=False)
    right, _ = make.generate(pool, g, bridge, missing, lookup)
    return left, right


def merge(old, new, ids, novel, fields):
    oldoff = old["offsets"]
    newoff = new["offsets"]
    count = oldoff[ids + 1] - oldoff[ids]
    count[novel] = np.diff(newoff[1:])
    off = np.r_[np.int32(0), np.cumsum(count, dtype=np.int32)]
    target = np.flatnonzero(ids)
    _, index = take(oldoff, ids[target])
    _, loc = take(off, target)
    _, dest = take(off, novel)
    out = dict(offsets=off)
    for k in fields:
        values = old[k]
        v = np.empty((off[-1], *values.shape[1:]), values.dtype)
        v[loc] = values[index]
        v[dest] = new[k]
        out[k] = v
    return out


def low(pool, graph, ids, novel, sources):
    a, b, _ = sources
    x, y = fresh(pool, graph, novel)
    first = merge(dict(a, span=b["span"]), dict(x, span=y["span"]), ids, novel, ("u", "v", "mass", "span"))
    first["total"] = a["total"][ids]
    first["total"][novel] = x["total"][1:]
    second = merge(b, y, ids, novel, ("u", "v", "prefix"))
    second["span"] = first.pop("span")
    layout, pairs, _, _ = make.intern(
        second["offsets"],
        second["u"],
        second["v"],
        second["prefix"],
        np.diff(second["offsets"]).astype(np.uint16),
    )
    second.update(layout=layout, pairs=pairs)
    return first, second


@njit(cache=True)
def _copy(ids, source, old, oldpath, oldmass, off, path, mass):
    for d in ids:
        r = source[d]
        a, b = old[r], old[r + 1]
        if b - a != off[d + 1] - off[d]:
            raise ValueError("different source components")
        path[off[d] : off[d + 1]] = oldpath[a:b]
        mass[off[d] : off[d + 1]] = oldmass[a:b]


def high(pool, graph, ids, sid, first, second, old):
    n = len(ids)
    parts = np.zeros((n, 4), np.int32)
    seq = np.arange(n, dtype=np.int32)

    def census(i):
        plan.census(
            i,
            min(i + 4096, n),
            seq,
            graph[0],
            graph[1],
            graph[3],
            first["offsets"],
            second["span"],
            second["layout"],
            parts,
        )

    list(pool.map(census, range(1, n, 4096)))
    offsets = np.r_[np.int32(0), np.cumsum(parts[:, 1:].sum(1), dtype=np.int32)]
    mass = np.empty(offsets[-1], np.float32)
    path = np.empty(offsets[-1], np.int32)
    hit = (ids > 0) & old["active"][ids]
    cached = np.flatnonzero(hit)
    cached = cached[np.argsort(ids[cached])]
    _copy(cached, ids, old["offsets"], old["path"], old["mass"], offsets, path, mass)
    cold = np.flatnonzero((ids > 0) & ~hit)
    selected = seq[~hit & (seq != 0)]
    x = SimpleNamespace(parts=parts, row=np.full(n, -1, np.int32), extra=np.full(n, -1, np.int32))
    kind = np.full(n, 2, np.uint8)
    x.row[cold], x.extra[cold], kind[cold], spec = plan.locate(plan.source.catalogue(sid[cold]), parts[cold])
    report = cubic.generate(dict(source=spec), x, graph, kind, None, selected, offsets, path, mass, pool)
    stats = dict(
        targets_from_prefix=int(len(cached)),
        targets_outside=int(len(cold)),
        paths=len(path),
        max_k3=int(np.diff(offsets).max()),
        k3=report,
    )
    return dict(offsets=offsets, path=path, mass=mass, active=np.ones(n, bool)), stats


@njit(cache=True)
def _permutation(size, key):
    seq = np.arange(size, dtype=np.int32)
    for j in range(size - 1, 0, -1):
        key = edits._mix(key + np.uint64(1))
        i = np.int64(key % np.uint64(j + 1))
        seq[j], seq[i] = seq[i], seq[j]
    return seq


@njit(cache=True, nogil=True)
def relabel(start, end, graph, bridge, ring, cuts, keys):
    ao, bo, atom, bond = graph
    off, u, v = bridge
    ro, a, b = ring
    po, path, mass = cuts
    for d in range(start, end):
        z = atom[ao[d] : ao[d + 1]]
        e = bond[bo[d] : bo[d + 1]]
        perm = _permutation(len(z), keys[d, 0])
        ordinal = _permutation(len(e), keys[d, 1])
        rev = np.empty(len(e), np.int32)
        z[perm] = z.copy()
        for t, w in enumerate(e.copy()):
            i, j = perm[w & 255], perm[(w >> 8) & 255]
            rev[t] = int(edits._mix(keys[d, 2] + np.uint64(t)) & np.uint64(1))
            if rev[t]:
                i, j = j, i
            e[ordinal[t]] = (w & ~65535) | i | (j << 8)
        for k in range(off[d], off[d + 1]):
            u[k], v[k] = perm[u[k]], perm[v[k]]
        for k in range(ro[d], ro[d + 1]):
            a[k], b[k] = perm[a[k]], perm[b[k]]
        for k in range(po[d], po[d + 1]):
            w = path[k]
            code = 0
            for t in range(3):
                x = w >> (t * 9)
                m = x & 255
                if m >= len(e):
                    raise ValueError("invalid directed path")
                code |= (ordinal[m] | ((((x >> 8) & 1) ^ rev[m]) << 8)) << (t * 9)
            path[k] = cubic.geometry._path(code & 511, (code >> 9) & 511, (code >> 18) & 511, w >> 27)

        # Deterministic randomized-ordinal tie order removes all trace of the input mask traversal.
        j = po[d]
        while j < po[d + 1]:
            k = j + 1
            while k < po[d + 1] and mass[k] == mass[j]:
                k += 1
            if k > j + 1:
                path[j:k].sort()
            j = k


def shuffle(pool, graph, first, second, third, keys):
    def ir(d):
        return d["offsets"], d["u"], d["v"]

    def task(i):
        relabel(
            i,
            min(i + 1024, len(keys)),
            graph,
            ir(first),
            ir(second),
            (third["offsets"], third["path"], third["mass"]),
            keys,
        )

    list(pool.map(task, range(1, len(keys), 1024)))
