"""Eliminate any slate whose generating rule identifies the original member."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_twins_census as census
from scripts.discovery import atom_twins_graph as edits
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "df2950a74e5e0679b984d982a053ea7e3d707088d7fa86a32379dc360cf25e33"
ROOT = census.ROOT


@njit(cache=True)
def _signatures(atom, bond, moves, keys, rich):
    for r, row in enumerate(moves):
        i, s, t, j, _ = row
        if i < 0:
            return r
        edits.edit(atom, bond, i, s, t, j)
        rich[r] = edits.fingerprint(atom, bond, True)
        edits.edit(atom, bond, i, t, s, j)
        for p in range(r):
            if keys[r] == keys[p]:
                raise ValueError("equivalent placement")
    return len(moves)


@njit(cache=True)
def reciprocal(atom, bond, moves, keys):
    rich = np.empty_like(keys)
    k = _signatures(atom, bond, moves, keys, rich)
    if k < 2:
        return False
    slate = np.empty_like(moves)
    alt = np.empty_like(keys)
    check = np.empty_like(keys)
    for r in range(1, k):
        i, s, t, j, _ = moves[r]
        edits.edit(atom, bond, i, s, t, j)
        slate.fill(-1)
        edits.choose(atom, bond, slate, alt)
        n = _signatures(atom, bond, slate, alt, check)
        edits.edit(atom, bond, i, t, s, j)
        if n != k:
            return False
        if alt[0] != keys[r] or check[0] != rich[r]:
            raise ValueError("failed inverse")
        for v in range(n):
            u = 0
            while u < k and keys[u] != alt[v]:
                u += 1
            if u == k or rich[u] != check[v] or moves[u, 4] != slate[v, 4]:
                return False
    return True


@njit(cache=True, nogil=True)
def _batch(start, end, ids, graph, moves, keys, ok):
    ao, bo, atoms, bonds = graph
    for r in range(start, end):
        if moves[r, 0, 0] < 0:
            continue
        d = ids[r]
        a = atoms[ao[d] : ao[d + 1]].copy()
        b = bonds[bo[d] : bo[d + 1]].copy()
        ok[r] = reciprocal(a, b, moves[r], keys[r])


def screen(pool, x, graph):
    ok = np.zeros(len(x.ids), bool)

    def task(i):
        _batch(i, min(len(x.ids), i + 256), x.ids, graph, x.moves, x.keys, ok)

    list(pool.map(task, range(0, len(x.ids), 256)))
    valid = (x.moves[x.restore, :, 0] >= 0) & ok[x.restore, None]
    count = valid.sum(1)
    stats = dict(
        histogram=np.bincount(count, minlength=9).tolist(),
        total=int(valid.sum()),
        donors=int(ok[x.restore].sum()),
        exchange=int(((x.moves[:, 0, 3] >= 0) & ok).sum()),
    )
    print("reciprocal", stats, usage.process(), flush=True)
    return ok, stats


def training(owners, y, index):
    doc = census.read_receipt(ROOT / "training.json", PIN)
    require(
        doc["binding"] == census.binding() and sha(owners) == doc["owners"] and sha(y.train) == doc["train"],
        "stale training inputs",
    )
    x = census.archive.load(ROOT / "training.npz", doc["sha256"])
    require(
        np.array_equal(x.rows, np.flatnonzero(y.train))
        and np.array_equal(index[x.rows, y.target[x.rows]], x.ids[x.restore]),
        "different native training ids",
    )
    return x


def run(pool, scope):
    owners, y, index, graph = census.targets(pool)
    x = training(owners, y, index)
    ok, stats = screen(pool, x, graph)
    checksum = census.archive.save(ROOT / "reciprocal.npz", ok=ok)
    census.archive.publish(
        ROOT / "reciprocal.json",
        scope,
        sha256=checksum,
        stats=stats,
        source=PIN,
        code=digest(__file__),
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        run(pool, scope)
