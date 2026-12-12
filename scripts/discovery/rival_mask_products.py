"""Blind H proposals under the top-two parent policy. Preserve paths across deletions."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import convergent_products as original
from scripts.discovery import inverse_writer as native
from scripts.discovery import rival_mask_geometry as geometry
from scripts.discovery.refit_model_data import digest, require

blind = geometry.blind
law = geometry.law
ROOT = geometry.ROOT
GEOMETRY = "e05ea88b21d5f390adce3e6b9909403a1e1784c0fa780acb7058b35b65a845f8"
DEPTH = 2
BLOCK = 256


def read_geometry():
    g = json.loads(checked(ROOT / "geometry.json", GEOMETRY).read_bytes())
    require(
        g["program"] == digest(geometry.__file__) and g["plan"] == geometry.PIN and not g["promotion"],
        "wrong geometry",
    )
    x = blind.io.load(ROOT / "geometry.npz", g["payload"])
    s, r, j, graph = geometry.axes()
    require(all(np.array_equal(u, v) for u, v in ((s, x.sid), (r, x.row), (j, x.index))), "seed drift")
    return x, graph


@njit(cache=True, nogil=True)
def check_pack(sid, row, graph, raw):
    for j, r in enumerate(row):
        a, b, c = geometry.unpack(r, graph)
        u, v, w = original.native(sid[j], *raw)
        if not (np.array_equal(a, u) and np.array_equal(b, v) and np.array_equal(c, w)):
            raise ValueError("compact graph changed")


@njit(cache=True)
def draw(row, op, graph):
    return law.draw(
        *geometry.unpack(row, graph), law.EXCHANGE, (int(op[0]), int(op[1]), int(op[2]), int(op[3]))
    )


@njit(cache=True, nogil=True)
def duplicates(first, later, parent, row, op, graph):
    """Certify every putative alias. Do not share order-sensitive triangle projections."""
    ao, _, atoms, _ = graph
    exceptional = np.zeros(len(first), np.bool_)
    for j in range(len(first)):
        ia, ib = first[j], later[j]
        ra, rb = row[parent[ia]], row[parent[ib]]
        a, b, c = draw(ra, op[ia], graph)
        u, v, w = draw(rb, op[ib], graph)
        x, y = law.local.code(a, b, c), law.local.code(u, v, w)
        if not len(x) or not np.array_equal(x, y):
            raise ValueError("digest conflict")
        for r in (ra, rb):
            for n in range(ao[r], ao[r + 1]):
                if ((atoms[n] >> 19) & 15) == 3:
                    exceptional[j] = True
        lhs = law.certify.certificate(a, *law.certify.csr_of(len(a), b, c))
        rhs = law.certify.certificate(u, *law.certify.csr_of(len(u), v, w))
        if not len(lhs) or not np.array_equal(lhs, rhs):
            exceptional[j] = True
    return exceptional


def assemble(x, graph, ids):
    selected = x.legal[ids]
    offsets = np.r_[0, selected.cumsum()]
    cached = np.searchsorted(x.sample, ids)
    cached = np.where(x.sample[np.minimum(cached, len(x.sample) - 1)] == ids, cached, -1)
    cold = np.flatnonzero(cached < 0)
    hot = np.flatnonzero(cached >= 0)
    columns = native.model.store_columns()
    raw = tuple(columns[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat"))
    check_pack(x.sid[ids[hot]], x.row[ids[hot]], graph, raw)
    keys = np.empty(offsets[-1], np.uint64)
    ops = np.empty((len(keys), 4), np.int16)
    length = np.empty(len(ids), np.int32)

    def fill(i, src, k, o):
        n = np.diff(src)
        length[i] = n
        loc = np.repeat(offsets[i] - src[:-1], n) + np.arange(src[-1])
        keys[loc] = k
        ops[loc] = o

    for i in hot:
        a, b = x.offsets[cached[i] : cached[i] + 2]
        p = offsets[i]
        length[i] = b - a
        keys[p : p + b - a] = x.keys[a:b]
        ops[p : p + b - a] = x.op[a:b]

    def block(start):
        ii = cold[start : start + BLOCK]
        fill(ii, *geometry.products(x.row[ids[ii]], selected[ii], graph))

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        list(pool.map(block, range(0, len(cold), BLOCK)))
    ptr = np.r_[0, length.cumsum()]
    take = np.repeat(offsets[:-1] - ptr[:-1], length) + np.arange(ptr[-1])
    return ptr, keys[take], ops[take]


def compact(row, ptr, keys, op, graph):
    """Use first physical occurrences for locality after checking every equality."""
    first, inverse = np.unique(keys, return_index=True, return_inverse=True)[1:]
    inverse = inverse.reshape(-1)
    published = np.zeros(len(keys), bool)
    published[first] = True
    again = np.flatnonzero(~published)
    original = first[inverse[again]]
    parent = np.repeat(np.arange(len(row), dtype=np.int32), np.diff(ptr))
    exception = np.zeros(len(again), bool)

    def check(start):
        sl = slice(start, start + 4096)
        exception[sl] = duplicates(original[sl], again[sl], parent, row, op, graph)

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        list(pool.map(check, range(0, len(again), 4096)))
    published[again[exception]] = True
    physical = np.flatnonzero(published).astype(np.int32)
    mapping = published.cumsum(dtype=np.int32) - 1
    mapping[again[~exception]] = mapping[original[~exception]]
    require(np.array_equal(keys, keys[physical[mapping]]) and keys.all(), "changed product dictionary")
    return physical, mapping, int(exception.sum())


def load(pin):
    doc = json.loads(checked(ROOT / "products.json", pin).read_bytes())
    require(
        doc["program"] == digest(__file__)
        and doc["geometry"] == GEOMETRY
        and doc["depth"] == DEPTH
        and not doc["promotion"],
        "wrong proposals",
    )
    return blind.io.load(ROOT / "products.npz", doc["payload"])


def issue(scope):
    x, graph = read_geometry()
    ids, index = np.unique(x.index[:, : DEPTH + 1], return_inverse=True)
    index = index.reshape(len(x.index), DEPTH + 1).astype(np.int32)
    start = perf_counter()
    ptr, keys, op = assemble(x, graph, ids)
    print("expanded", len(keys), perf_counter() - start, flush=True)
    middle = perf_counter()
    physical, mapping, exceptions = compact(x.row[ids], ptr, keys, op, graph)
    n = int(np.diff(ptr)[index].sum())
    print("project", len(physical), exceptions, "score", n, "seconds", perf_counter() - middle, flush=True)
    payload = blind.io.save(
        ROOT / "products.npz",
        sid=x.sid[ids],
        row=x.row[ids],
        index=index,
        ptr=ptr,
        keys=keys,
        op=op,
        physical=physical,
        mapping=mapping,
    )
    blind.io.publish(
        ROOT / "products.json",
        scope,
        program=digest(__file__),
        geometry=GEOMETRY,
        depth=DEPTH,
        payload=payload,
        parents=len(ids),
        representatives=len(physical),
        exceptions=exceptions,
        instances=n,
        raw=len(keys),
        expand_s=middle - start,
        compact_s=perf_counter() - middle,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
