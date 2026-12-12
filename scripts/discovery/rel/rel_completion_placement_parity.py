"""Fingerprint parity by channel on the unlabelled pilot of actual edit choices."""

import numpy as np

from casmi import cache, usage
from scripts.discovery import rel_completion_placement_bits as b


def counts(x, y):
    return [
        [int(np.any(x[:, a:c] != y[:, a:c], 1).sum()), int(np.unpackbits(x[:, a:c] ^ y[:, a:c]).sum())]
        for a, c in ((0, 256), (256, 768), (768, 1024), (1024, 1152))
    ]


def run():
    p, _ = b.base.load("profile", b.PINS["profile"], ("op", "digest"))
    bank, _ = b.rel_bank.open_bank()
    for a in bank.bits._data:
        cache.random_access(a)
    columns = b.grammar.model.store_columns()
    graph = tuple(columns[k] for k in b.base.COLS)
    jobs = np.repeat(np.arange(len(p["jobs"])), p["counts"][:, 3])
    recipes = np.column_stack((p["jobs"][jobs], p["op"])).astype(np.int32)
    owner = p["owners"][p["ptr"][jobs]]
    store = b.digests.DigestStore()
    ids = store.identity
    cache.random_access(ids)
    k, rows = [], []
    for i, j in enumerate(p["ptr"][:-1]):
        g = bank.group[p["owners"][j]]
        a = bank.rep_start[g]
        prior = ids[a : a + bank.off[g + 1] - bank.off[g]]
        jx = np.flatnonzero(jobs == i)
        sort = np.argsort(prior)
        q = p["digest"][jx]
        idx = np.minimum(np.searchsorted(prior[sort], q), len(prior) - 1)
        h = prior[sort[idx]] == q
        k.extend(jx[h])
        rows.extend(a + sort[idx[h]])
    rows = np.asarray(rows)
    k = np.asarray(k)
    parent = recipes[k]
    group = bank.group[owner[k]]
    before = bank.bits[rows - bank.rep_start[group] + bank.off[group]]
    rebuilt = np.zeros_like(before)
    native = np.zeros_like(before)
    b._fingerprints(graph, parent, np.zeros(len(k), bool), rebuilt)
    scratch = np.zeros(b.pickled.FP_DIM, np.int64)
    rem = np.zeros_like(scratch)
    for i, r in enumerate(rows):
        b.encode.projection(*b.base.native.native(r, *graph), native[i], scratch, rem)
    mismatch = np.any(rebuilt != before, axis=1)
    result = dict(
        total=len(k),
        mismatch=int(mismatch.sum()),
        projected=counts(before, rebuilt),
        direct=counts(before, native),
        action=counts(native, rebuilt),
        sample=rows[mismatch][:5].tolist(),
    )
    print(result, flush=True)
    for i in np.flatnonzero(mismatch)[:2]:
        a, r = parent[i], rows[i]
        z, e, o = b._product(graph, a)
        native_z, *_ = b.base.native.native(r, *graph)
        print(
            r,
            a,
            np.unique(z & 255),
            np.sort(z).tolist() == np.sort(native_z).tolist(),
            np.flatnonzero(np.unpackbits(before[i] ^ rebuilt[i]))[:16],
        )
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        data = run()
    b.grammar.stamp(
        b.base.ROOT / "parity.json",
        dict(
            result=data,
            profile=b.PINS["profile"],
            code=b.grammar.digest(__file__),
            usage=usage.process(),
            scope=scope.report(),
        ),
    )
    print(usage.process(), scope.report())
