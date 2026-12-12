"""Require a directly resolved measured-parent comparison for every rank crossing."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import inverse_edit_movement as m
from scripts.discovery.refit_model_data import digest, require

PIN = "59017045ec4e8d18dde8b14f19585d120eb7cc17bd19d46d5c005df7284d6a39"
d = m.d


def evidence(rows, coef):
    table = {}
    for _, positions, common, site, labels, w, strength in rows:
        pos, back = np.unique(positions, return_inverse=True)
        if len(pos) < 2:
            continue
        z = common @ coef[:-2] + site @ coef[-2:]
        ll = (labels * z - np.logaddexp(z, 0)) @ w
        scores = np.bincount(back, ll) / np.bincount(back)
        for i, j in combinations(range(len(pos)), 2):
            pair = (pos[i], pos[j])
            margin = scores[i] - scores[j]
            if abs(margin) > 1e-7 and (pair not in table or table[pair][0] < strength):
                table[pair] = strength, margin
    return {p: t[1] for p, t in table.items()}


def adjacent(order, score, table, sign):
    result = order.copy()
    swaps = 0
    for k in range(1, len(order)):
        b = result[k]
        while k:
            a = result[k - 1]
            margin = table.get((b, a), 0.0) - table.get((a, b), 0.0)
            if margin == 0 or score[b] + 4 * sign * margin <= score[a]:
                break
            swaps += 1
            result[k - 1], result[k] = b, a
            k -= 1
    return result, swaps


def issue():
    receipt = m.read_receipt(m.ROOT / "movement.json", PIN)
    require(receipt["binding"] == m.binding(), "motion drift")
    with np.load(d.checked(m.ROOT / "movement.npz", receipt["file"])) as f:
        y = dict(f)
    x = m.load()
    ids, q, lib = d.reference()
    require(np.array_equal(ids, y["ids"]), "wrong owner order")
    store = m.structures(np.empty((0, 3), np.int32), x, lib)
    source = d.ref.raw.source
    peaks = source._arrays(d.ref.metadata.panel_spectra.LIBRARY, source.PHYSICAL)
    idx = np.unique(x["pairs"][:, 2])
    off, mz, power = d.ref.measured.packed(
        SimpleNamespace(off=peaks.peak_off, mz=peaks.mz, power=peaks.intensity), lib.row[idx]
    )
    extract = m.scans((off, mz, power), lib.pmz[idx])

    def parent(j):
        return extract(np.searchsorted(idx, j))

    rows = list(m.blocks(x["edges"], x["pairs"], lib, m.scans(q.native, q.pmz), parent, store))
    coef = np.array(receipt["fit"]["coef"])
    values = m.intervention(rows, len(x["owner"]), coef)
    require(
        all(
            np.array_equal(z, y[k])
            for z, k in zip(values, ("strength", "site_delta", "compete"), strict=True)
        ),
        "changed evidence",
    )
    table = evidence(rows, coef)
    orders = {}
    swaps = {}
    for name in ("base", "spectral"):
        orders[name] = y[name]
        score = x["score"] + (2 * y["strength"] if name == "spectral" else 0.0)
        for direction, sign in (("forward", 1), ("inverted", -1)):
            k = name + "_" + direction
            orders[k], swaps[k] = adjacent(y[name], score, table, sign)
    path = m.ROOT / "adjacent.npz"
    with path.open("xb") as f:
        np.savez(f, **orders, ids=ids)
    return dict(
        pin=PIN,
        operator=digest(__file__),
        file=digest(path),
        orders=list(orders),
        pairs=len(table),
        swaps=swaps,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = issue()
    report.update(process=usage.process(), scope=scope.report())
    print(report)
    d.io.stamp(m.ROOT / "adjacent.json", report)
