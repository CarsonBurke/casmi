"""Key-level ranking objectives for LightGBM (custom `objective` callables).

The issued list and the official scorer read a query's candidates one slot per metric key, the key at its best-scored
drawing (`casmi.metric.grouped_rr`): a truth spelled several ways (tautomers with distinct standard InChIKeys) counts
once, at its best spelling, and so does a rival. LightGBM's lambdarank instead labels every true drawing positive and
treats every drawing as its own item. These objectives work on *active* rows: per (query, key), the drawing the
current model scores highest; other drawings get no gradient. A training query has exactly one true key.

  key_ndcg     LambdaRank's pairwise lambdas (positive against each active rival), |delta NDCG| weighted, with
               LightGBM's truncation and normalisation (rank_objective.hpp: delta / (.01 + |score gap|), then the
               query's lambdas scaled by log2(1 + sum) / sum): isolates the drawing/key handling from the metric.
               With every row its own key (`ListMeta.build(..., per_row=True)`) it is LightGBM's lambdarank.
  key_mrr      the same with |delta RR@25| (the competition's metric) in place of |delta NDCG|.
  key_softmax  listwise cross-entropy of the true key over the active rows (softmax over keys at their best drawing).

Every query's gradient and Hessian are scaled by its training weight (LightGBM's convention for weighted lambdarank).
"""

from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np
import polars as pl

TRUNCATION = 25  # casmi.rank.PARAMS["lambdarank_truncation_level"]; also MRR's cut-off


@dataclass
class ListMeta:
    starts: np.ndarray  # first row of each query (rows grouped by query, contiguous), and the end
    key: np.ndarray  # per row, a code unique to its (query, metric key); a row without a key is its own key
    pos: np.ndarray  # per row, whether it is a drawing of the truth
    weight: np.ndarray  # per row, its query's training weight

    @staticmethod
    def build(qids: np.ndarray, label: np.ndarray, keys: np.ndarray, weight: np.ndarray,
              per_row: bool = False) -> "ListMeta":
        starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
        own = np.char.add(b"#", np.arange(len(keys)).astype("S12"))
        k = own if per_row else np.where(keys == b"", own, keys)
        code = (pl.DataFrame({"q": qids, "k": k.astype("S16")})
                .select(pl.struct("q", "k").rank("dense")).to_series().to_numpy().astype(np.int64) - 1)
        return ListMeta(np.r_[starts, len(qids)].astype(np.int64), code, label.astype(np.bool_),
                        weight.astype(np.float64))


@nb.njit(cache=True)
def _active(s: np.ndarray, key: np.ndarray, a: int, b: int) -> np.ndarray:
    """Rows a..b-1 that are their key's best-scored drawing (first on ties), as offsets from a."""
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
    """The metric's value at 1-based `rank`: 0 NDCG's discount 1/log2(1+r) (LightGBM truncates the pairs, not the
    discount), 1 RR@25 (1/r, 0 past the cut-off: the competition's metric)."""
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
        p = -1
        for r in act:
            if pos[r]:
                p = r
        if p < 0:
            continue
        # ranks among the active rows (1-based, descending score)
        sc = np.empty(len(act))
        for i in range(len(act)):
            sc[i] = -s[act[i]]
        order = np.argsort(sc, kind="mergesort")
        rank = np.empty(len(act), np.int64)
        for i in range(len(order)):
            rank[order[i]] = i + 1
        rp = 0
        for i in range(len(act)):
            if act[i] == p:
                rp = rank[i]
        gp = _gain(rp, kind)
        smax, smin = -np.inf, np.inf
        for r in act:
            smax = max(smax, s[r])
            smin = min(smin, s[r])
        total = 0.0
        lam = np.zeros(len(act))
        hs = np.zeros(len(act))
        for i in range(len(act)):
            j = act[i]
            if j == p:
                continue
            rj = rank[i]
            if rp > TRUNCATION and rj > TRUNCATION:
                continue  # LightGBM's truncation: only pairs with one side in the top
            delta = abs(gp - _gain(rj, kind))
            if delta == 0.0:
                continue
            if smax != smin:
                delta /= 0.01 + abs(s[p] - s[j])  # LightGBM's lambdarank_norm score-gap scaling
            rho = 1.0 / (1.0 + np.exp(s[p] - s[j]))
            lam[i] = delta * rho
            hs[i] = delta * rho * (1.0 - rho)
            total += lam[i]
        if total <= 0.0:
            continue
        norm = np.log2(1.0 + total) / total  # LightGBM's lambdarank_norm
        w = weight[p]
        for i in range(len(act)):
            if lam[i] == 0.0:
                continue
            j = act[i]
            grad[j] += w * norm * lam[i]
            grad[p] -= w * norm * lam[i]
            hess[j] += w * norm * hs[i]
            hess[p] += w * norm * hs[i]
    return grad, hess


@nb.njit(parallel=True, cache=True)
def _softmax(s, key, pos, weight, starts):
    grad = np.zeros(len(s))
    hess = np.zeros(len(s))
    for qi in nb.prange(len(starts) - 1):
        a, b = starts[qi], starts[qi + 1]
        act = _active(s, key, a, b) + a
        p = -1
        mx = -np.inf
        for r in act:
            if pos[r]:
                p = r
            mx = max(mx, s[r])
        if p < 0:
            continue
        den = 0.0
        for r in act:
            den += np.exp(s[r] - mx)
        w = weight[p]
        for r in act:
            pr = np.exp(s[r] - mx) / den
            grad[r] = w * (pr - (1.0 if r == p else 0.0))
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
