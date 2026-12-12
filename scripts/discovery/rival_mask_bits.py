"""Stream exactly ordered H proposals and native controls through Structure projection."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure import pickled
from scripts.discovery import rel_completion_placement_bits as prep
from scripts.discovery import rival_mask_products as p
from scripts.discovery.refit_model_data import digest, require

ROOT = p.ROOT
PRODUCTS = "c46615d1e40629871a26a69b75fa1a977e18fc2856bf29d9903d067f7adf3536"
PINS = dict(
    profile="24dd526eddfb121899213c348c00159192363c516f135dd562ab4d46e357ab77",
    remaining="63483985d41c205f4e120825b2e1be91e6d5540a5150b15b718d3eebd1a3b521",
)


def key(sid, op):
    require((sid >= 0).all() and (op >= 0).all() and (op < [512, 2, 128, 128]).all(), "invalid H move")
    return (sid.astype(np.int64) << 24) | (op.astype(np.int64) @ [32768, 16384, 128, 1])


def cached():
    """Only raw recipes and bytes. The old cache cannot add or remove a proposal."""
    parts = []
    for tag, pin in PINS.items():
        root = prep.ROOT / tag
        d = json.loads(checked(root / "receipt.json", pin).read_bytes())
        if tag == "profile":
            with np.load(checked(root / "plan.npz", d["plan"]), allow_pickle=False) as z:
                r = z["recipe"]
        parts.append(
            np.memmap(
                checked(root / "packed.u8", d["fingerprints"]),
                np.uint8,
                "r",
                shape=(d["high"] - d["low"], prep.WIDTH),
            )
        )
    active = np.flatnonzero(r[:, 1] == p.law.EXCHANGE)
    k = key(r[active, 0], r[active, 2:])
    order = np.argsort(k)
    require(len(r) == sum(map(len, parts)) and (np.diff(k[order]) > 0).all(), "ambiguous recipe")
    return k[order], active[order], parts


@njit(cache=True, nogil=True)
def project(graph, rows, ops, native, skip, bits):
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros_like(counts)
    for i in range(len(rows)):
        if skip[i]:
            continue
        if native:
            a, b, c = p.geometry.unpack(rows[i], graph)
        else:
            a, b, c = p.draw(rows[i], ops[i], graph)
        prep.encode.projection(a, b, c, bits[i], counts, touched)


def issue(scope):
    x = p.load(PRODUCTS)
    _, graph = p.read_geometry()
    source, idx, parts = cached()
    start = perf_counter()
    parent = np.searchsorted(x.ptr, x.physical, side="right") - 1
    lookup = np.full(len(parent), -1, np.int32)
    for i in range(0, len(parent), 131072):
        s = slice(i, i + 131072)
        v = key(x.sid[parent[s]], x.op[x.physical[s]])
        j = np.minimum(np.searchsorted(source, v), len(source) - 1)
        lookup[s] = np.where(source[j] == v, idx[j], -1)
    check = np.zeros(len(parent), bool)
    check[np.flatnonzero(lookup >= 0)[:2048]] = True
    print("reuse", (lookup >= 0).sum(), check.sum(), flush=True)

    def write(name, n, native):
        h = sha256()

        def task(i):
            s = slice(i, min(i + 1024, n))
            a = x.row[s] if native else x.row[parent[s]]
            out = np.zeros((len(a), prep.WIDTH), np.uint8)
            if native:
                project(graph, a, x.op[: len(a)], True, np.zeros(len(a), bool), out)
            else:
                ids = lookup[s]
                project(graph, a, x.op[x.physical[s]], False, (ids >= 0) & ~check[s], out)
                for offset, part in zip((0, len(parts[0])), parts, strict=True):
                    take = (ids >= offset) & (ids < offset + len(part))
                    if take.any():
                        b = part[ids[take] - offset]
                        test = check[s][take]
                        require(np.array_equal(out[take][test], b[test]), "recipe parity failed")
                        out[take] = b
            return out

        dst = ROOT / name
        with dst.with_suffix(".partial").open("wb") as f, ThreadPoolExecutor(max_workers=grant()) as pool:
            for i in range(0, n, 16384):
                for out in pool.map(task, range(i, min(i + 16384, n), 1024)):
                    h.update(out)
                    f.write(out)
                if i % 1048576 == 0:
                    print(name, i, perf_counter() - start, flush=True)
        dst.with_suffix(".partial").rename(dst)
        return h.hexdigest()

    require(not (ROOT / "bits.json").exists(), "previous issue")
    controls = write("parents.u8", len(x.sid), True)
    bits = write("bits.u8", len(x.physical), False)
    p.blind.io.publish(
        ROOT / "bits.json",
        scope,
        program=digest(__file__),
        projection=digest(prep.encode.__file__),
        products=PRODUCTS,
        reused=int((lookup >= 0).sum()),
        checked=int(check.sum()),
        cache=PINS,
        controls=controls,
        bits=bits,
        elapsed=perf_counter() - start,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
