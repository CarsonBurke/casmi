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
