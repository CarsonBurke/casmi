"""All-site support without catalogue membership. Store parent digests solely for self exclusion."""

import numpy as np

from casmi import usage
from casmi.structure.digests import DigestStore
from scripts.discovery import series_links as links

io = links.io
ROOT = links.ROOT


def build(e, sid):
    store = DigestStore()
    store.check()
    identity = store.identity[sid].copy()
    support = np.searchsorted(sid, e["f4"]).astype(np.int32)
    io.require(np.array_equal(sid[support], e["f4"]), "foreign parent")
    order = np.argsort(e["f0"], kind="stable").astype(np.int32)
    unique, freq = np.unique(e["f1"], return_counts=True)
    by = np.argsort(-freq, kind="stable")
    gap = int(freq[by[23]] - freq[by[24]])
    upper = int(np.bincount(support).max())
    print(
        "frequency gap, upper bound, missing identities", gap, upper, int((identity == 0).sum()), flush=True
    )
    common = unique[by[:24]]
    # Rare frequency boundaries can be removed from the common set before evaluation.
    index = dict(core=e["f0"][order], parent=support[order], identity=identity, common=common)
    return index, dict(gap=gap, upper=upper, missing=int((identity == 0).sum()), shard=store.root.name)


def run(scope):
    e = links.read()
    index, info = build(e, links.corpus.roster())
    payload = io.save(ROOT / "site.npz", **index)
    io.publish(
        ROOT / "site.json", scope, payload=payload, corpus=links.PIN, program=io.digest(__file__), **info
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
