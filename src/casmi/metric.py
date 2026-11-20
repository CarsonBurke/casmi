"""MRR@25 exactly as the competition scores it (see docs/history/casmi-mean-reciprocal-rank.ipynb).

A guess matches when its tautomer-canonical InChIKey14 equals the answer's; only the first match
counts. Unparseable guesses still occupy their rank.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from casmi.chem import metric_key

MAX_RANK = 25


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
    uniformly placed among `tied` equal negatives after `better` strictly better ones. A submission breaks ties
    by an order unrelated to the truth, so this is what it scores in expectation; 1 / the midrank
    (`casmi.eval.report.true_ranks`), the historical offline definition, understates it when the truth is tied."""
    lo = np.minimum(better, MAX_RANK)
    hi = np.minimum(better + tied + 1, MAX_RANK)
    return (_H[hi] - _H[lo]) / (tied + 1)


def key_representatives(starts: np.ndarray, keys: Sequence[str | None], scores: np.ndarray) -> np.ndarray:
    """Rows that stand for their (query, metric key): the key's best-scored row (NaN lowest, the first row on ties),
    as the issued list holds one row per key (`dedupe_by_key` keeps the first occurrence in score order). A row with
    no key (None) stands alone. Rows are grouped by query contiguously, `starts` the first row of each group."""
    starts = np.asarray(starts, dtype=np.int64)
    n = len(keys)
    k = np.asarray(keys, dtype=object)
    null = np.array([x is None for x in k], dtype=bool)
    k = np.where(null, np.array([f"\0{i}" for i in range(n)], dtype=object), k)
    _, code = np.unique(k.astype(str), return_inverse=True)
    group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n]))
    s = np.asarray(scores, dtype=np.float64)
    order = np.lexsort((np.arange(n), -np.where(np.isnan(s), -np.inf, s), code, group))
    first = np.r_[True, (group[order][1:] != group[order][:-1]) | (code[order][1:] != code[order][:-1])] if n else np.zeros(0, bool)
    keep = np.zeros(n, dtype=bool)
    keep[order[first]] = True
    return keep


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
    - With `keys` (metric keys, `casmi.chem.metric_key`), the list is read as issued: one row per key. A negative
      key counts once, at its best-scored drawing (`key_representatives`), and every row sharing a key with a true
      row is the truth. Without keys, duplicate drawings of one rival take one slot each.
    Ad hoc better/tied counts have twice tied unscored rivals with finite truths (toy-observe, toy-discriminate);
    use this instead."""
    starts = np.asarray(starts, dtype=np.int64)
    is_true = np.asarray(is_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    count = np.ones(len(s), dtype=bool)
    if keys is not None:
        k = list(keys)
        tk = {(int(g), x) for g, x, t in zip(np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(s)])), k, is_true, strict=True)
              if t and x is not None}
        group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(s)]))
        is_true = is_true | np.array([x is not None and (int(g), x) in tk for g, x in zip(group, k, strict=True)], dtype=bool)
        count = key_representatives(starts, k, s)
    scored = ~np.isnan(s)
    s = np.where(scored, s, -np.inf)
    st = np.maximum.reduceat(np.where(is_true, s, -np.inf), starts)
    has = np.logical_or.reduceat(is_true, starts)
    st_row = np.repeat(st, np.diff(np.r_[starts, len(s)]))
    neg = ~is_true & scored & count
    better = np.add.reduceat((neg & (s > st_row)).astype(np.int64), starts)
    tied = np.add.reduceat((neg & (s == st_row)).astype(np.int64), starts)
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
