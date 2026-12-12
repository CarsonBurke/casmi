"""Deduplicate exact site certificates before either physical teacher sees them."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import local_drawings as drawings
from casmi.inverse import local_transduction as law
from scripts.discovery import guided_fit_geometry as geo
from scripts.discovery import guided_fit_ops as ops
from scripts.discovery.refit_model_data import digest, require

ROOT = geo.ROOT
io = geo.io
PIN = "65781f059b9aa1c0571ba8e6b884099610a3dacf235f810cc9a28cb50a14f39e"
BLOCK = 2048


def source():
    d = json.loads(checked(ROOT / "geometry.json", PIN).read_bytes())
    require(
        d["program"] == digest(geo.__file__) and not d["promotion"] and d["conflicts"] == 0,
        "unsafe precursor",
    )
    x = io.load(ROOT / "geometry.npz", d["payload"])
    require(not x.collisions.any(), "hidden precursor")
    shape = x.index.shape
    ids = np.where(x.index >= 0, x.index * 8 + np.arange(1, 7)[None, None, :, None], -1)
    code, ix = np.unique(ids.ravel(), return_inverse=True)
    require(code[0] == -1, "missing sentinel")
    return (x.ao, x.atom, x.bo, x.bond, x.kind), code.astype(np.int32), ix.reshape(shape).astype(np.int32)


@njit(cache=True, nogil=True)
def counts(codes, graph, qty):
    for j, r in enumerate(codes):
        if r > 0:
            z, e, b = geo.graphs._native(r // 8, *graph)
            qty[j] = len(ops.sites(z, e, b, r % 8))


@njit(cache=True, nogil=True)
def emit(codes, graph, ptr, sites, keys):
    for j, r in enumerate(codes):
        if ptr[j] == ptr[j + 1]:
            continue
        z, e, b = geo.graphs._native(r // 8, *graph)
        for k, site in enumerate(ops.sites(z, e, b, r % 8)):
            i = ptr[j] + k
            sites[i] = site
            c = law.code(*ops.draw(z, e, b, r % 8, site))
            if len(c):
                keys[i] = law.digest(c)


@njit(cache=True)
def make(code, graph, site):
    z, e, b = geo.graphs._native(code // 8, *graph)
    return law.code(*ops.draw(z, e, b, code % 8, site))


@njit(cache=True, nogil=True)
def validate(first, later, codes, graph, sites):
    for j in range(len(first)):
        a, b = first[j], later[j]
        if not np.array_equal(make(codes[a], graph, sites[a]), make(codes[b], graph, sites[b])):
            raise ValueError("digest conflict")


def run(scope):
    graph, codes, ix = source()
    t = perf_counter()
    qty = np.zeros(len(codes), np.int32)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        blocks = [slice(i, i + BLOCK) for i in range(0, len(codes), BLOCK)]
        list(pool.map(lambda s: counts(codes[s], graph, qty[s]), blocks))
        ptr = np.r_[0, qty.cumsum()]
        sites = np.empty(ptr[-1], np.int16)
        keys = np.zeros(ptr[-1], np.uint64)
        print("equations", len(codes), "reactions", len(keys), "instances", qty[ix].sum(), flush=True)

        def project(s):
            emit(codes[s], graph, ptr[s.start : s.stop + 1], sites, keys)

        list(pool.map(project, blocks))
        print("certified", perf_counter() - t, "refused", (keys == 0).sum(), flush=True)
        require(keys.all(), "unknown identity")
        code = np.repeat(codes, qty)
        _, take, inv = np.unique(keys, return_index=True, return_inverse=True)
        representative = take[inv]
        later = np.flatnonzero(representative != np.arange(len(keys)))

        def check(i):
            r = later[i : i + BLOCK]
            validate(representative[r], r, code, graph, sites)

        list(pool.map(check, range(0, len(later), BLOCK)))
    order = np.argsort(take)
    where = np.empty(len(take), np.int32)
    where[order] = np.arange(len(order))
    mapping = where[inv]
    use = take[order]
    print("unique", len(use), perf_counter() - t, usage.process(), flush=True)
    payload = io.save(
        ROOT / "products.npz",
        keys=keys[use],
        site=sites[use],
        code=code[use],
        index=ix,
        ptr=ptr,
        rows=mapping,
    )
    io.publish(
        ROOT / "products.json",
        scope,
        program=digest(__file__),
        ops=digest(ops.__file__),
        geometry=PIN,
        payload=payload,
        instances=int(qty[ix].sum()),
        distinct=len(use),
        reactions=len(keys),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
