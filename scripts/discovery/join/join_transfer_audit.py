"""Test whether the transfer penalty can be reduced by a query keyed only by FIT formula."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import counterjoin, fit_projection
from scripts.discovery.refit_model_data import require


def _count(packed):
    return np.bitwise_count(packed).sum(axis=-1, dtype=np.int32)


def _margin(q, truth, other):
    """Use FP64 and packed set intersections for the normalized explicit channel."""
    common = _count(q & truth) / np.sqrt(_count(truth)) - _count(q & other) / np.sqrt(_count(other))
    return 40 * common / np.sqrt(_count(q))


def measure(bits, groups, pairs, negative, *, block=1024):
    ids, first, counts = np.unique(groups, return_index=True, return_counts=True)
    require(np.array_equal(ids, np.arange(len(ids))), "non-dense groups")
    lookup = first[groups]
    i, j, _, _ = pairs.T
    same = groups[i] == groups[j]
    singles = counts[groups] == 1
    untouched = (i != lookup[i]) & (j != lookup[j]) & ~same
    own = np.empty((len(i), 2))
    off = np.empty_like(own)
    for start in range(0, len(pairs), block):
        sl = slice(start, start + block)
        a, b, x, y = pairs[sl].T
        qa, qb = bits[lookup[a]], bits[lookup[b]]
        for col, (q, r, pos, neg) in enumerate(((qa, qb, a, x), (qb, qa, b, y))):
            truth, other = bits[pos], negative[neg]
            own[sl, col] = _margin(q, truth, other)
            off[sl, col] = _margin(r, truth, other)
    transfer = 0.5 * (own - off)
    require(np.all(transfer[same] == 0) and np.isfinite(transfer).all(), "unexpected formula lookup")

    def stats(values):
        return {
            "win": int((values > 0).sum()),
            "tie": int((values == 0).sum()),
            "rate": float((np.sign(values).mean() + 1) / 2),
            "loss": float(np.logaddexp(0, -values).mean()),
        }

    def cell(mask):
        return dict(n=int(mask.sum()), direct=stats(own[mask]), transfer=stats(transfer[mask]))

    return dict(
        formulas=len(ids),
        singletons=int(singles.sum()),
        both_single=int((singles[i] & singles[j]).sum()),
        identical=int(same.sum()),
        all=cell(np.ones(len(i), dtype=bool)),
        neither=cell(untouched),
    )


def main():
    data = fit_projection.load()
    support = counterjoin.load()
    require(np.array_equal(data.spectra.owners, support.owners), "wrong FIT axis")
    return measure(data.bits, data.groups, support.pairs, support.bits)


if __name__ == "__main__":
    with usage.Scope() as scope:
        results = main()
    print(json.dumps(dict(results=results, usage=usage.process(), scope=scope.report()), allow_nan=False))
