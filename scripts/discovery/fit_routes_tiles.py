"""Index measured alternatives by compact packed-fingerprint tile without expanding prices."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import fit_routes, fit_routes_extend, observed_bank
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

SOURCE = "7f3b560e89ac0dec0ffefb43ff08f0e86debe9fc16c50c157d6686a084e1092c"
ROOT = fit_routes.ROOT / "tiles"
TILE = observed_bank.TILE
N = observed_bank.ROWS


@njit(cache=True, nogil=True)
def spans(owner, group, off, tile):
    """A stable counting sort preserves ascending owner, then physical order on every tile."""
    n = (off[-1] + tile - 1) // tile
    ptr = np.zeros(n + 1, np.int64)
    for g in group:
        for b in range(off[g] // tile, (off[g + 1] - 1) // tile + 1):
            ptr[b + 1] += 1
    ptr = ptr.cumsum()
    cursor = ptr[:-1].copy()
    rows = np.empty((ptr[-1], 4), np.int32)
    counts = np.zeros((n, 3), np.int64)
    previous = np.full(n, -1, np.int32)
    for j in range(len(owner)):
        q, g = owner[j], group[j]
        for b in range(off[g] // tile, (off[g + 1] - 1) // tile + 1):
            pos = cursor[b]
            i = max(0, off[g] - b * tile)
            k = min(tile, off[g + 1] - b * tile)
            rows[pos, 0] = q
            rows[pos, 1] = j
            rows[pos, 2] = i
            rows[pos, 3] = k
            cursor[b] += 1
            counts[b, 0] += previous[b] != q
            counts[b, 1] += k - i
            counts[b, 2] += (k - i + 15) // 16
            previous[b] = q
    return ptr, rows, counts


def binding():
    return dict(
        schema="casmi.discovery.fit.route.index.v1",
        issuer=data.digest(__file__),
        extend=data.digest(fit_routes_extend.__file__),
        projection=fit_routes.binding(),
        role="fit",
        input=SOURCE,
        tile=TILE,
        rows=N,
        allow_promotion=False,
    )


def describe(grid, source):
    r = source.routes
    off = np.r_[np.int64(0), grid.reps.cumsum(dtype=np.int64)]
    require(off[-1] == N and r.active.all(), "foreign catalogue or uncovered route")
    left = np.searchsorted(grid.off, source.banned, side="right") - 1
    removed = source.banned - grid.off[left]
    mask = removed < grid.reps[left]
    banned = (off[left] + removed)[mask].astype(np.int32)
    ptr, rows, counts = spans(r.owner, r.group, off, TILE)
    margin = np.empty(len(r.owner), np.float64)
    for a in range(0, len(margin), 1 << 20):
        s = slice(a, a + (1 << 20))
        margin[s] = np.log(r.probability[s]) - np.log(r.visible[s])
    require(np.isfinite(margin).all() and counts[:, 1].sum() == r.size.sum(), "changed exposure")
    live = np.diff(np.minimum(N, np.arange(len(ptr), dtype=np.int64) * TILE))
    stats = dict(
        rows=len(rows),
        owners=int(counts[:, 0].sum()),
        pairs=int(counts[:, 1].sum()),
        blocks=int(counts[:, 2].sum()),
        padded=int(counts[:, 0] @ live),
        exposed=int(live[counts[:, 0] > 0].sum()),
        tiles=int((counts[:, 0] > 0).sum()),
        per_tile=np.quantile(counts[:, 0], [0, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
    )
    return dict(ptr=ptr, span=rows, counts=counts, off=off, banned=banned, margin=margin), stats


def publish(scope):
    start = perf_counter()
    proof = binding()
    grid = fit_routes.observed_search.catalogue()
    full = fit_routes.load(SOURCE, grid)
    prior = fit_routes.load(fit_routes_extend.WAVE, grid)
    lo = full.routes.offsets[prior.rows]
    ends = full.routes.offsets[prior.rows + 1]
    keep = np.repeat(lo - prior.routes.offsets[:-1], ends - lo) + np.arange(len(prior.routes.owner))
    for k in fit_routes.FIELDS:
        if k != "counts":
            require(
                np.array_equal(getattr(full.routes, k)[keep], getattr(prior.routes, k)),
                "changed earlier cell",
            )
    print("verified", len(keep), perf_counter() - start, flush=True)
    del prior, keep
    arrays, stats = describe(grid, full)
    print("indexed", stats, perf_counter() - start, flush=True)
    del full
    with TemporaryDirectory(dir=fit_routes.ROOT) as tmp:
        dest = Path(tmp) / "tiles"
        dest.mkdir()
        files = {}
        for k, x in arrays.items():
            p = dest / (k + ".npy")
            np.save(p, x, allow_pickle=False)
            files[p.name] = data.digest(p)
        check = dest / "receipt.json"
        check.write_text(
            json.dumps(
                dict(binding=proof, files=files, stats=stats, usage=usage.process(), scope=scope.report()),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        print("sealed", data.digest(check))
        dest.rename(ROOT)


def load(pin):
    check = ROOT / "receipt.json"
    require(not check.is_symlink() and data.digest(check) == pin, "changed route index")
    doc = json.loads(check.read_bytes())
    require(doc["binding"] == binding(), "changed route index policy")
    out = {}
    for name, witness in doc["files"].items():
        path = ROOT / name
        require(not path.is_symlink() and path.parent == ROOT and data.digest(path) == witness, "wrong tile")
        out[path.stem] = np.load(path, allow_pickle=False, mmap_mode="r")
    return out


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
