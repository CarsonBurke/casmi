from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np
import polars as pl

TRUNCATION = 25


@dataclass
class ListMeta:
    starts: np.ndarray
    key: np.ndarray
    pos: np.ndarray
    weight: np.ndarray

    @staticmethod
    def build(qids: np.ndarray, label: np.ndarray, keys: np.ndarray, weight: np.ndarray,
              per_row: bool = False) -> ListMeta:
        starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
        own = np.char.add(b"#", np.arange(len(keys)).astype("S12"))
        k = own if per_row else np.where(keys == b"", own, keys)
        code = (pl.DataFrame({"q": qids, "k": k.astype("S16")})
                .select(pl.struct("q", "k").rank("dense")).to_series().to_numpy().astype(np.int64) - 1)
        pos = label.astype(np.bool_)
        pos = np.bincount(code, weights=pos, minlength=code.max() + 1)[code] > 0
        return ListMeta(np.r_[starts, len(qids)].astype(np.int64), code, pos, weight.astype(np.float64))


@nb.njit(cache=True)
def _active(s: np.ndarray, key: np.ndarray, a: int, b: int) -> np.ndarray:
    n = b - a
    order = np.argsort(key[a:b], kind="mergesort")
    out = np.empty(n, np.int64)
    m = 0
    i = 0
    while i < n:
        j = i
        best = order[i]
        while j < n and key[a + order[j]] == key[a + order[i]]:
            if s[a + order[j]] > s[a + best]:
                best = order[j]
            j += 1
        out[m] = best
        m += 1
        i = j
    return out[:m]


@nb.njit(cache=True)
def _gain(rank: int, kind: int) -> float:
    if kind == 0:
        return 1.0 / np.log2(1.0 + rank)
    if rank > TRUNCATION:
        return 0.0
    return 1.0 / rank


@nb.njit(parallel=True, cache=True)
def _lambda(s, key, pos, weight, starts, kind):
    grad = np.zeros(len(s))
    hess = np.zeros(len(s))
    for qi in nb.prange(len(starts) - 1):
        a, b = starts[qi], starts[qi + 1]
        act = _active(s, key, a, b) + a
        n = len(act)
        npos = 0
        for r in act:
            if pos[r]:
                npos += 1
        if npos == 0 or npos == n:
            continue
        sc = np.empty(n)
        for i in range(n):
            sc[i] = -s[act[i]]
        order = np.argsort(sc, kind="mergesort")
        rank = np.empty(n, np.int64)
        for i in range(n):
            rank[order[i]] = i + 1
        ideal = 0.0
        for r in range(1, min(npos, TRUNCATION) + 1):
            ideal += _gain(r, kind)
        smax, smin = -np.inf, np.inf
        for r in act:
            smax = max(smax, s[r])
            smin = min(smin, s[r])
        lam = np.zeros(n)
        hs = np.zeros(n)
        total = 0.0
        for i in range(n):
            hi = act[i]
            if not pos[hi]:
                continue
            for k in range(n):
                lo = act[k]
                if pos[lo]:
                    continue
                if rank[i] > TRUNCATION and rank[k] > TRUNCATION:
                    continue
                delta = abs(_gain(rank[i], kind) - _gain(rank[k], kind)) / ideal
                if delta == 0.0:
                    continue
                if smax != smin:
                    delta /= 0.01 + abs(s[hi] - s[lo])
                rho = 1.0 / (1.0 + np.exp(s[hi] - s[lo]))
                pl_ = delta * rho
                ph = delta * rho * (1.0 - rho)
                lam[i] -= pl_
                lam[k] += pl_
                hs[i] += ph
                hs[k] += ph
                total += 2.0 * pl_
        if total <= 0.0:
            continue
        norm = np.log2(1.0 + total) / total
        w = weight[act[0]]
        for i in range(n):
            grad[act[i]] = w * norm * lam[i]
            hess[act[i]] = w * norm * hs[i]
    return grad, hess


@nb.njit(parallel=True, cache=True)
def _softmax(s, key, pos, weight, starts):
    grad = np.zeros(len(s))
    hess = np.zeros(len(s))
    for qi in nb.prange(len(starts) - 1):
        a, b = starts[qi], starts[qi + 1]
        act = _active(s, key, a, b) + a
        npos = 0
        mx = -np.inf
        for r in act:
            if pos[r]:
                npos += 1
            mx = max(mx, s[r])
        if npos == 0:
            continue
        den = 0.0
        for r in act:
            den += np.exp(s[r] - mx)
        w = weight[act[0]]
        for r in act:
            pr = np.exp(s[r] - mx) / den
            grad[r] = w * (pr - (1.0 / npos if pos[r] else 0.0))
            hess[r] = w * max(pr * (1.0 - pr), 1e-12)
    return grad, hess


def key_ndcg(meta: ListMeta):
    def f(preds, data):
        return _lambda(preds, meta.key, meta.pos, meta.weight, meta.starts, 0)
    return f


def key_mrr(meta: ListMeta):
    def f(preds, data):
        return _lambda(preds, meta.key, meta.pos, meta.weight, meta.starts, 1)
    return f


def key_softmax(meta: ListMeta):
    def f(preds, data):
        return _softmax(preds, meta.key, meta.pos, meta.weight, meta.starts)
    return f


OBJECTIVES = {"key_ndcg": key_ndcg, "key_mrr": key_mrr, "key_softmax": key_softmax}
