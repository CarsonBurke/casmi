"""Verify compressed neutral-mass issue on development only, before packing the public corpus."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import series_grade as frozen
from scripts.discovery import series_mobile_pack as pack
from scripts.discovery import series_products as products

mobile, io, ROOT = pack.mobile, pack.io, pack.ROOT


@njit(cache=True)
def equal(q, off, raw, truth, ptr, words):
    for i, x in enumerate(truth):
        if not np.array_equal(raw[off[i] : off[i + 1]], words[ptr[x] : ptr[x + 1]]):
            raise ValueError("different product certificate")
    return len(q)


def check(scope):
    data, _, axes = frozen.load()
    (
        signed,
        _,
    ) = products.offers()
    expected = getattr(signed, "global")
    pins, (n, _, owner, mass, _) = products.issue.precursors()
    io.require(axes == pins and len(expected) == n, "wrong inventory")
    e, sid = pack.inventory(False)
    search, heads, rep = pack.compile_index(e, sid)
    del e
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "check"
        pin = pack.write(folder, (("search", search),))
        size = (folder / "index.bin").stat().st_size
        del search
        index = mobile.restore(folder, pin, "search")
    print("size", size, flush=True)
    with ThreadPoolExecutor(grant()) as pool:
        outcomes = list(pool.map(lambda q: mobile.pick(index, np.unique(mass[owner == q])), range(n)))
        pairs = np.stack([t[0] for t in outcomes])
        scores = np.stack([t[1] for t in outcomes])
        live = pairs[:, :, 0] >= 0
        actual = np.full_like(expected, -1)
        chosen = pairs[live]
        actual[live] = np.column_stack((heads[chosen[:, 0]], rep[chosen[:, 1]]))
        delta = float(np.max(np.abs(signed.global_score - scores)))
        mismatches = int(np.sum(np.any(actual != expected, axis=2)))
        print("mismatches", mismatches, "delta", delta, flush=True)
        io.require(mismatches == 0 and delta < 1.0e-10, "wrong nomination")
        code = chosen[:, 0].astype(np.int64) * len(rep) + chosen[:, 1]
        _, first = np.unique(code, return_index=True)
        targets = data.idx[0][live]

        def one(ix):
            h, off, raw = mobile.drawings(index, chosen[ix])
            io.require(np.array_equal(h, data.digest[targets[ix]]), "digest mismatch")
            return equal(ix, off, raw, targets[ix], data.off, data.raw)

        exact = sum(pool.map(one, np.array_split(first, 256)))
    io.publish(
        ROOT / "mobile_check.json",
        scope,
        bytes=size,
        exact=exact,
        positions=int(live.sum()),
        error=delta,
        issuer=products.PIN,
        reference=frozen.PIN,
        program=io.digest(__file__),
        pack=io.digest(pack.__file__),
        runtime=io.digest(mobile.__file__),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        check(scope)
