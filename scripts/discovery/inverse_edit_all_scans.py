"""Normalize directional event weights over every matched acquisition of an observed pair."""

from itertools import groupby
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import inverse_edit_movement as m
from scripts.discovery.refit_model_data import digest, require, sha

d = m.d
PIN = "59017045ec4e8d18dde8b14f19585d120eb7cc17bd19d46d5c005df7284d6a39"


def binding():
    return dict(prior=PIN, movement=m.binding(), operator=digest(__file__))


def pool(rows, owner):
    for ident, items in groupby(rows, key=lambda r: owner[r[0]]):
        entries = list(items)
        common, site, y, w = (
            np.concatenate([r[i] for r in entries], axis=(1 if i == 3 else 0)) for i in (2, 3, 4, 5)
        )
        yield ident, None, common, site, y, w, None


def all_pairs(edges, pairs, groups, lib, extract, store):
    # The same directed measured identity pair can support more than one operation.
    keys = np.column_stack([lib.key[pairs[:, 1]], lib.key[pairs[:, 2]]])
    _, owner = np.unique(keys, axis=0, return_inverse=True)
    order = np.argsort(owner, kind="stable")
    owner = owner[order].ravel()
    pairs = pairs[order].copy()
    link = pairs[:, 0].copy()
    component = groups[link]
    first = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]
    require(np.array_equal(component, component[first][owner]), "crossed fold")
    distinct = edges[link].copy()
    require(np.array_equal(distinct[:, 1], link), "foreign scan address")
    distinct[:, 1] = pairs[:, 0] = np.arange(len(link))
    rows = m.blocks(distinct, pairs, lib, extract, extract, store)
    return m.learn(pool(rows, owner), component[first])


def run():
    receipt = m.read_receipt(m.ROOT / "movement.json", PIN)
    require(receipt["binding"] == m.binding(), "movement drift")
    with np.load(d.checked(m.ROOT / "movement.npz", receipt["file"])) as f:
        prior = dict(f)
    x = m.load()
    ids, q, lib = d.reference()
    require(np.array_equal(prior["ids"], ids), "owner drift")
    edges, pairs, groups = m.supervised(lib)
    store = m.structures(edges, x, lib)
    source = d.ref.raw.source
    peaks = source._arrays(d.ref.metadata.panel_spectra.LIBRARY, source.PHYSICAL)
    idx = np.unique(np.r_[pairs[:, 1:].ravel(), x["pairs"][:, 2]])
    off, mz, power = d.ref.measured.packed(
        SimpleNamespace(off=peaks.peak_off, mz=peaks.mz, power=peaks.intensity), lib.row[idx]
    )
    local = m.scans((off, mz, power), lib.pmz[idx])

    def extract(j):
        return local(np.searchsorted(idx, j))

    coef, stats = all_pairs(edges, pairs, groups, lib, extract, store)
    rows = m.blocks(x["edges"], x["pairs"], lib, m.scans(q.native, q.pmz), extract, store)
    score = x["score"]
    strength, site, compete = m.intervention(rows, len(score), coef)
    require(
        np.array_equal(strength, prior["strength"]) and np.array_equal(compete, prior["compete"]),
        "changed application",
    )
    shifts = dict(all_site=4 * site, all_combined=4 * site + 2 * strength)
    orders = {
        k: np.lexsort((np.arange(len(score)), -score - shift, x["owner"])) for k, shift in shifts.items()
    }
    path = m.ROOT / "all_scans.npz"
    with path.open("xb") as f:
        np.savez(f, **orders)
    return dict(binding=binding(), orders=list(orders), owners=sha(ids), file=digest(path), fit=stats)


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run()
    report.update(process=usage.process(), scope=scope.report())
    print(report["process"])
    d.io.stamp(m.ROOT / "all_scans.json", report)
