"""MRR@25 exactly as the competition scores it (see docs/history/casmi-mean-reciprocal-rank.ipynb).

A guess matches when its tautomer-canonical InChIKey14 equals the answer's; only the first match
counts. Unparseable guesses still occupy their rank.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np
import polars as pl

from casmi.chem import metric_key

MAX_RANK = 25
TIE_RTOL = 1e-5  # scores this close, relative to max(1, |truth's score|), are a tie (`place`)


def reciprocal_rank(guesses: Sequence[str], answer_key: str, keys: Mapping[str, str | None] | None = None) -> float:
    for rank, smiles in enumerate(guesses[:MAX_RANK], 1):
        key = keys[smiles] if keys is not None and smiles in keys else metric_key(smiles)
        if key == answer_key:
            return 1.0 / rank
    return 0.0


def rank_of_key(guess_keys: Sequence[str | None], answer_key: str) -> int | None:
    """1-based rank of the first guess (given as metric keys) equal to the answer, else None."""
    for rank, key in enumerate(guess_keys, 1):
        if key == answer_key:
            return rank
    return None


_H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, MAX_RANK + 1))])  # _H[k] = sum_{r<=k} 1/r


def expected_rr(better: np.ndarray, tied: np.ndarray) -> np.ndarray:
    """The canonical reciprocal rank of a scored candidate list: E[1/rank, 0 beyond MAX_RANK] when the truth is
    uniformly placed among `tied` negatives level with it (`place`) after `better` ones above it. A submission breaks ties
    by an order unrelated to the truth, so this is what it scores in expectation; 1 / the midrank
    (`casmi.eval.report.true_ranks`), the historical offline definition, understates it when the truth is tied."""
    lo = np.minimum(better, MAX_RANK)
    hi = np.minimum(better + tied + 1, MAX_RANK)
    return (_H[hi] - _H[lo]) / (tied + 1)


def place(s: np.ndarray, st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Masks of the scores `s` that rank above the truth's score `st` (broadcast against `s`) and of those tied
    with it. A tie is a difference within `TIE_RTOL` x max(1, |st|): a score's last digits come from its reduction
    order (batch layout, kernel, precision), so a candidate the evidence cannot separate from the truth (no peak
    tells them apart, only an identical prior) must not be ordered by that noise; expected RR then scores it as
    the tie it is. An infinite `st` (no scored truth) has no tolerance: only an equal score ties it."""
    s, st = np.asarray(s, np.float64), np.asarray(st, np.float64)
    finite = np.isfinite(st)
    tol = np.where(finite, TIE_RTOL * np.maximum(1.0, np.abs(np.where(finite, st, 0.0))), 0.0)
    with np.errstate(invalid="ignore"):  # inf - inf: an unscored row level with an unscored truth, caught by ==
        tied = (s == st) | (np.abs(s - st) <= tol)
        return (s > st) & ~tied, tied


def place_expr(x: pl.Expr, best: pl.Expr, scale: pl.Expr | None = None) -> tuple[pl.Expr, pl.Expr]:
    """`place` as polars expressions: `x` above `best` and `x` tied with it, the tolerance relative to `scale`
    (default `best`). A caller that ranks shifted scores (query-centred) passes the truth's raw score as `scale`,
    so the tolerance is the one its unshifted scores would get. A null on either side is neither."""
    scale = best if scale is None else scale
    tol = pl.when(scale.is_finite()).then(TIE_RTOL * pl.max_horizontal(pl.lit(1.0), scale.abs())).otherwise(0.0)
    tied = (x == best) | ((x - best).abs() <= tol)
    return (x > best) & ~tied, tied


def key_representatives(starts: np.ndarray, keys: Sequence[str | None], scores: np.ndarray) -> np.ndarray:
    """Rows that stand for their (query, metric key): the key's best-scored row (NaN lowest, the first row on ties),
    as the issued list holds one row per key (`dedupe_by_key` keeps the first occurrence in score order). A row with
    no key (None) stands alone. Rows are grouped by query contiguously, `starts` the first row of each group."""
    starts = np.asarray(starts, dtype=np.int64)
    n = len(keys)
    if n == 0:
        return np.zeros(0, dtype=bool)
    k = np.asarray(keys, dtype=object)
    null = np.equal(k, None)
    _, code = np.unique(np.where(null, "", k).astype(str), return_inverse=True)
    code = np.where(null, -1 - np.arange(n), code)  # a keyless row is a key of its own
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
    """Per query (rows grouped contiguously, `starts` the first row of each): the truth's score (the best true row's;
    -inf for none), the negatives scored above it and tied with it (`place`), and whether a true row exists.

    `scores` hold no NaN (the caller's unscored policy maps them first); `counted` (default all) marks the negatives
    that may count at all. With `keys_of` the list is read as issued, one row per metric key (`casmi.chem.metric_key`):
    a negative key counts once, at its best-scored drawing (`key_representatives`), and a row sharing its key with a
    true row is the truth. Only the rows at or above their query's truth can change a count, so `keys_of(rows)` is
    asked for the metric keys (None: none) of those rows and the true ones alone, and its cost follows them."""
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
    """Expected RR per query from candidate scores, with the missing-score policy made explicit.

    Rows are grouped by query, contiguously, with `starts` the first row of each group. NaN marks a candidate the
    scorer did not score. The best-scored true row stands for the truth (tautomer rows merge; other true rows never
    push it down).
    - An unscored negative ranks below every finite truth score. It is never tied with the truth: a submission
      places unscored candidates after scored ones.
    - A query whose true rows are all unscored is a miss (0), not a tie among the unscored.
    - A query with no true row gives NaN; callers decide whether that counts as a miss.
    - With `keys` (metric keys, `casmi.chem.metric_key`), the list is read as issued: one row per key (`key_counts`).
      Without keys, duplicate drawings of one rival take one slot each.
    Ad hoc better/tied counts have twice tied unscored rivals with finite truths (toy-observe, toy-discriminate);
    use this instead."""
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
    """Indices of the first occurrence of each metric key, in order, dropping unparseable ones."""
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
