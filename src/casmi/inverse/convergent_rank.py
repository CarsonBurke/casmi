"""Integrate independent edit paths without letting symmetric sites or aliases vote twice."""

import numpy as np
from numba import njit

from casmi.inverse.convergent_support import merge
from casmi.metric import TIE_RTOL


@njit(cache=True)
def best(classes, widths, prices, physical):
    winner = np.full(len(classes), -1, np.int64)
    for j, k in enumerate(classes):
        old = winner[k]
        if (
            old < 0
            or widths[j] < widths[old]
            or (
                widths[j] == widths[old]
                and (prices[j] > prices[old] or (prices[j] == prices[old] and physical[j] < physical[old]))
            )
        ):
            winner[k] = j
    return winner[winner >= 0]


@njit(cache=True, nogil=True)
def representatives(path, request, equation, identity, score, physical, legal, n):
    """Return subset log normalizers, reciprocal volume, and peer contact identifiers."""
    pairs = np.zeros(len(n) + 1, np.int64)
    for i, k in enumerate(n):
        pairs[i + 1] = pairs[i] + k * (k - 1) // 2
    key = np.empty(pairs[-1], np.int64)
    mass = np.zeros(len(n))
    total = np.zeros(len(n))
    for i, k in enumerate(n):
        req = request[path[i] : path[i + 1]]
        if not len(req):
            if k != 0:
                raise ValueError("unsupported class")
            continue
        if len(req) == 1:
            prob = 1.0 / legal[equation[req[0]]]
            mass[i] = prob
            total[i] = np.log1p(prob)
            if k != 1:
                raise ValueError("impossible class count")
            continue
        graphs = equation[req]
        width = legal[graphs]
        classes = np.arange(len(req))
        sk = identity[graphs]
        price = score[req]
        for a in range(len(req)):
            for b in range(a):
                scale = max(1.0, abs(price[a]), abs(price[b]))
                if sk[a] == sk[b] or abs(price[a] - price[b]) <= TIE_RTOL * scale:
                    merge(classes, a, b)
        selected = best(classes, width, price, physical[graphs])
        if len(selected) != k:
            raise ValueError("class disagreement")
        idx = pairs[i]
        for u, j in enumerate(selected):
            prob = 1.0 / width[j]
            mass[i] += prob
            total[i] += np.log1p(prob)
            for v in range(u):
                r, t = np.int64(req[j]), np.int64(req[selected[v]])
                key[idx] = min(r, t) * len(equation) + max(r, t)
                idx += 1
        if idx != pairs[i + 1]:
            raise ValueError("incomplete pair coverage")
    return pairs, key, mass, total


def contributions(candidates, proposals, fallback):
    """All equations of a query have unique addresses, including shared physical parents."""
    n = candidates["counts"][:, -1]
    pairs, key, mass, total = representatives(
        candidates["path"],
        candidates["request"],
        proposals["eq"],
        proposals["skeleton"],
        proposals["score"],
        proposals["sid"],
        candidates["legal"],
        n,
    )
    if not np.allclose(mass, candidates["opportunity"][:, -1], atol=1e-8, rtol=1e-6):
        raise ValueError("independent reciprocal volume drift")
    _, ix, frequency = np.unique(key, return_inverse=True, return_counts=True)
    discount = 1.0 / frequency[ix.ravel()]
    shared = np.bincount(np.repeat(np.arange(len(n)), np.diff(pairs)), weights=discount, minlength=len(n))
    missing = n == 0
    prev = candidates["previous"][missing]
    if (prev < 0).any():
        raise ValueError("novel proposal without native support")
    mass[missing] = np.minimum(1.0, fallback[prev])
    total[missing] = np.log1p(mass[missing])
    if not np.isfinite(total).all() or not (mass > 0).all():
        raise ValueError("no legal parent evidence")
    return dict(
        count=np.maximum(n, 1), mass=mass, shared=shared, partition=total + np.log(-np.expm1(-total))
    ), dict(
        pairs=len(key), independent=len(frequency), repeated=int((discount < 1).sum()), fallback=len(prev)
    )
