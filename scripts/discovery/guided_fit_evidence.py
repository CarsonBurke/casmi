"""Carrier-constrained direct plus neutral-loss support, measured once per owner and physical drawing."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import guided_fit_bits as bits
from scripts.discovery import rel_completion_placement_evidence as ions
from scripts.discovery import rel_ions
from scripts.discovery.refit_model_data import digest, require

ROOT = bits.ROOT
io = bits.io
p = bits.p
BLOCK = 256


def incidence(x):
    ids = x.index.ravel()
    n = np.diff(x.ptr)[ids]
    ptr = np.r_[0, n.cumsum()]
    k = np.repeat((x.ptr[ids] - ptr[:-1]).astype(np.int32), n) + np.arange(ptr[-1], dtype=np.int32)
    return ptr[:: x.index.shape[2] * x.index.shape[3]], x.rows[k]


@njit(cache=True, nogil=True)
def measure(a, b, values, table, ptr, rows, code, site, graph, out):
    for i in range(a, b):
        peaks = values[i]
        ref = ions.index(peaks, table)
        seen = {}
        for j in range(ptr[i * 2], ptr[i * 2 + 2]):
            k = rows[j]
            if k in seen:
                out[j] = out[seen[k]]
                continue
            seen[k] = j
            z, e, o = p.ops.draw(*p.geo.graphs._native(code[k] // 8, *graph), code[k] % 8, site[k])
            adj = ions.certify.csr_of(len(z), e, np.arange(len(e)))
            tree = ions.tree(z, e, o, adj)
            v = np.zeros(ions.WIDTH, np.float32)
            ions.measure(tree, ref, peaks, v)
            out[j, 0] = v[2]
            out[j, 1] = v[8]
            out[j, 2] = v[14]
            out[j, 3] = v[20]
            out[j, 4] = v[-2]


def run(scope):
    t = perf_counter()
    x = bits.products()
    graph, _, ix = p.source()
    obs = rel_ions.load_fit()
    axis = p.geo.near.plan.blind.load(p.geo.near.plan.PLAN)
    require(np.array_equal(ix, x.index) and np.array_equal(obs.owners, axis.owner), "changed owner axis")
    ptr, rows = incidence(x)
    out = np.full((len(rows), 5), np.nan, np.float32)
    table = ions.match.carriers()

    def task(i):
        measure(i, min(i + BLOCK, len(ix)), obs.values, table, ptr, rows, x.code, x.site, graph, out)

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for j, _ in enumerate(pool.map(task, range(0, len(ix), BLOCK))):
            if j % 32 == 0:
                print(j, perf_counter() - t, usage.process(), flush=True)
    require(np.isfinite(out).all() and (out >= 0).all() and (out[:, :4] <= 1.0001).all(), "invalid evidence")
    payload = io.save(ROOT / "evidence.npz", ptr=ptr, rows=rows, evidence=out)
    io.publish(
        ROOT / "evidence.json",
        scope,
        program=digest(__file__),
        products=bits.PIN,
        ions=rel_ions.FIT,
        teacher=digest(ions.__file__),
        payload=payload,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
