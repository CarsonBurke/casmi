from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np
import polars as pl

from casmi.core.chem import metric_key

MAX_RANK = 25
TIE_RTOL = 1e-5


def reciprocal_rank(guesses: Sequence[str], answer_key: str, keys: Mapping[str, str | None] | None = None) -> float:
    for rank, smiles in enumerate(guesses[:MAX_RANK], 1):
        key = keys[smiles] if keys is not None and smiles in keys else metric_key(smiles)
        if key == answer_key:
            return 1.0 / rank
    return 0.0


def rank_of_key(guess_keys: Sequence[str | None], answer_key: str) -> int | None:
    for rank, key in enumerate(guess_keys, 1):
        if key == answer_key:
            return rank
    return None


_H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, MAX_RANK + 1))])


def expected_rr(better: np.ndarray, tied: np.ndarray) -> np.ndarray:
    lo = np.minimum(better, MAX_RANK)
    hi = np.minimum(better + tied + 1, MAX_RANK)
    return (_H[hi] - _H[lo]) / (tied + 1)


def place(s: np.ndarray, st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s, st = np.asarray(s, np.float64), np.asarray(st, np.float64)
    finite = np.isfinite(st)
    tol = np.where(finite, TIE_RTOL * np.maximum(1.0, np.abs(np.where(finite, st, 0.0))), 0.0)
    with np.errstate(invalid="ignore"):
        tied = (s == st) | (np.abs(s - st) <= tol)
        return (s > st) & ~tied, tied


def place_expr(x: pl.Expr, best: pl.Expr, scale: pl.Expr | None = None) -> tuple[pl.Expr, pl.Expr]:
    scale = best if scale is None else scale
    tol = pl.when(scale.is_finite()).then(TIE_RTOL * pl.max_horizontal(pl.lit(1.0), scale.abs())).otherwise(0.0)
    tied = (x == best) | ((x - best).abs() <= tol)
    return (x > best) & ~tied, tied


def key_representatives(starts: np.ndarray, keys: Sequence[str | None], scores: np.ndarray) -> np.ndarray:
    starts = np.asarray(starts, dtype=np.int64)
    n = len(keys)
    if n == 0:
        return np.zeros(0, dtype=bool)
    k = np.asarray(keys, dtype=object)
    null = np.equal(k, None)
    _, code = np.unique(np.where(null, "", k).astype(str), return_inverse=True)
    code = np.where(null, -1 - np.arange(n), code)
    group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n]))
    s = np.asarray(scores, dtype=np.float64)
    order = np.lexsort((np.arange(n), -np.where(np.isnan(s), -np.inf, s), code, group))
    g, c = group[order], code[order]
    first = np.r_[True, (g[1:] != g[:-1]) | (c[1:] != c[:-1])]
    keep = np.zeros(n, dtype=bool)
    keep[order[first]] = True
    return keep


def key_counts(starts: np.ndarray, is_true: np.ndarray, scores: np.ndarray,
               keys_of: Callable[[np.ndarray], Sequence[str | None]] | None = None,
               counted: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts = np.asarray(starts, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    assert not np.isnan(s).any(), "map unscored rows before counting"
    is_true = np.asarray(is_true, dtype=bool)
    counted = np.ones(len(s), dtype=bool) if counted is None else np.asarray(counted, dtype=bool)
    sizes = np.diff(np.r_[starts, len(s)])
    group = np.repeat(np.arange(len(starts)), sizes)
    has = np.logical_or.reduceat(is_true, starts) if len(s) else np.zeros(len(starts), dtype=bool)
    st = np.maximum.reduceat(np.where(is_true, s, -np.inf), starts) if len(s) else np.zeros(len(starts))
    if keys_of is not None:
        rows = np.flatnonzero(has[group] & (is_true | (counted & np.logical_or(*place(s, st[group])))))
        k = np.asarray(keys_of(rows), dtype=object)
        g = group[rows]
        truth_keys = {(int(a), x) for a, x, t in zip(g, k, is_true[rows], strict=True) if t and x is not None}
        true = is_true[rows] | np.array([x is not None and (int(a), x) in truth_keys for a, x in zip(g, k, strict=True)],
                                        dtype=bool)
        sub_starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]) if len(rows) else np.zeros(0, np.int64)
        keep = key_representatives(sub_starts, list(k), s[rows])
        is_true = is_true.copy()
        is_true[rows] = true
        st = np.maximum.reduceat(np.where(is_true, s, -np.inf), starts)
        drop = np.zeros(len(s), dtype=bool)
        drop[rows[~keep]] = True
        counted = counted & ~drop
    neg = ~is_true & counted
    above, level = place(s, st[group])
    better = np.bincount(group, neg & above, minlength=len(starts)).astype(np.int64)
    tied = np.bincount(group, neg & level, minlength=len(starts)).astype(np.int64)
    return st, better, tied, has


def grouped_rr(starts: np.ndarray, is_true: np.ndarray, scores: np.ndarray,
               keys: Sequence[str | None] | None = None) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    scored = ~np.isnan(s)
    k = None if keys is None else np.asarray(keys, dtype=object)
    st, better, tied, has = key_counts(starts, is_true, np.where(scored, s, -np.inf),
                                       None if k is None else (lambda rows: k[rows]), counted=scored)
    rr = np.where(np.isfinite(st), expected_rr(better, tied), 0.0)
    return np.where(has, rr, np.nan)


def mrr(ranks: Iterable[int | None], max_rank: int = MAX_RANK) -> float:
    rr = [1.0 / r if r is not None and r <= max_rank else 0.0 for r in ranks]
    return float(np.mean(rr)) if rr else float("nan")


def dedupe_by_key(smiles: Sequence[str], keys: Sequence[str | None], limit: int = MAX_RANK) -> list[int]:
    seen: set[str] = set()
    out: list[int] = []
    for i, key in enumerate(keys):
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append(i)
        if len(out) == limit:
            break
    return out
