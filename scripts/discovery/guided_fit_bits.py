"""Project one packed record per certified drawing after checking every target composition."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_branch_features as features
from casmi.structure import pickled
from scripts.discovery import guided_fit_products as p
from scripts.discovery.refit_model_data import digest, require

ROOT = p.ROOT
io = p.io
PIN = "94bfb377d9f1f24cb36adfeb9059e132cce9cd04c3bd8ad56e91e543f996ea26"
WIDTH = 1152
BLOCK = 2048


def products():
    d = json.loads(checked(ROOT / "products.json", PIN).read_bytes())
    require(
        not d["promotion"]
        and d["program"] == digest(p.__file__)
        and d["ops"] == digest(p.ops.__file__)
        and d["geometry"] == p.PIN,
        "invalid product source",
    )
    return io.load(ROOT / "products.npz", d["payload"])


@njit(cache=True)
def destinations(index, ptr, rows, groups, n):
    out = np.full(n, -1, np.int32)
    for q in range(len(index)):
        for j in index[q]:
            for k in range(ptr[j], ptr[j + 1]):
                r = rows[k]
                if out[r] != -1 and out[r] != groups[q]:
                    raise ValueError("ambiguous formula")
                out[r] = groups[q]
    return out


@njit(cache=True, nogil=True)
def project(graph, code, site, keys, groups, table):
    out = np.zeros((len(code), WIDTH), np.uint8)
    count = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros_like(count)
    vector = np.zeros(table.shape[1], np.int16)
    for j in range(len(code)):
        cert = p.make(code[j], graph, site[j])
        if p.law.digest(cert) != keys[j]:
            raise ValueError("wrong drawing")
        z, e, b = p.drawings.graph(cert)
        vector[:] = 0
        for v in z:
            element = pickled.ELEMENT_OF[v & 255]
            if element < 0 or element >= len(vector):
                raise ValueError("unexpected element")
            vector[element] += 1
            vector[1] += (v >> 13) & 31
        if not np.array_equal(vector, table[groups[j]]):
            raise ValueError("wrong product formula")
        features.encode(z, e, b, out[j], count, touched)
    return out


def issue(scope):
    t = perf_counter()
    x = products()
    graph, _, ix = p.source()
    require(np.array_equal(ix, x.index), "mismatched equations")
    near = p.geo.near
    doc = json.loads(checked(ROOT / "plan.json", near.PIN).read_bytes())
    groups = io.load(ROOT / "plan.npz", doc["payload"]).groups[:, :, 0].ravel()
    table = near.plan.cat._read("group_formula")
    dest = destinations(ix.reshape(len(groups), -1), x.ptr, x.rows, groups, len(x.keys))
    require((dest >= 0).all() and (dest < len(table)).all(), "foreign groups")

    def task(i):
        s = slice(i, i + BLOCK)
        return project(graph, x.code[s], x.site[s], x.keys[s], dest[s], table)

    h = hashlib.sha256()
    n = len(x.keys)
    with ThreadPoolExecutor(max_workers=grant()) as pool, (ROOT / "bits.partial").open("wb") as f:
        for i in range(0, n, 32768):
            for buf in pool.map(task, range(i, min(i + 32768, n), BLOCK)):
                h.update(buf)
                f.write(buf)
            if i % 1048576 == 0:
                print(i, perf_counter() - t, usage.process(), flush=True)
    (ROOT / "bits.partial").rename(ROOT / "bits.u8")
    io.publish(
        ROOT / "bits.json",
        scope,
        program=digest(__file__),
        products=PIN,
        projection=digest(features.__file__),
        fingerprints=h.hexdigest(),
        n=n,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
