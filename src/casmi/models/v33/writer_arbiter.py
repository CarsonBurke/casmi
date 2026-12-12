"""CPU inference for the v32 search / V5 writer contrast.

This module can ship as a single file alongside the numeric weights. Inputs
are already canonical metric keys. Search scores are larger-is-better v32
logits, and writer keys are in the native V5 order. Absolute search score
offsets are irrelevant except in the empty-writer fallback.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from numbers import Real
from typing import Literal, NamedTuple

import numpy as np

SCHEMA = "casmi.writer-arbiter.v1"
WIDTH = {"global": 6, "gate": 9}
FOLDS = 5
DEPTH = 25
WRITER_DEPTH = 16


class RankedKey(NamedTuple):
    key: str
    score: float


def _validate_key(key: str) -> None:
    if not isinstance(key, str) or not key or key != key.strip():
        raise ValueError("expected a nonempty canonical key")


def _matrix(values: list, width: int) -> np.ndarray:
    if (
        not isinstance(values, list)
        or len(values) != FOLDS
        or any(not isinstance(row, list) or len(row) != width for row in values)
        or any(type(x) not in (float, int) or not math.isfinite(x) for row in values for x in row)
    ):
        raise ValueError("invalid coefficient matrix")
    weights = np.asarray(values, dtype=np.float64)
    if (weights[:, 0] <= 0).any() or (weights[:, [1, 3, 5]] < 0).any():
        raise ValueError("nonmonotone coefficients")
    return weights


class WriterArbiter:
    """Rank unique keys with one immutable global or gated coefficient vector.

    Supply the matching held-out fold for an external cross-fit check. With
    fold=None, average the five logits for new owners. The latter must never
    score the development roster, since other folds can have seen that owner.
    """

    __slots__ = ("_weights",)

    def __init__(
        self,
        package: bytes,
        *,
        variant: Literal["global", "gate"],
        fold: int | None = None,
    ):
        payload = json.loads(package)
        if not isinstance(payload, dict) or set(payload) != {"schema", *WIDTH} or payload["schema"] != SCHEMA:
            raise ValueError("wrong arbiter package")
        if variant not in WIDTH:
            raise ValueError("unknown arbiter variant")
        if fold is not None and (type(fold) is not int or not 0 <= fold < FOLDS):
            raise ValueError("unknown fold")
        models = {name: _matrix(payload[name], width) for name, width in WIDTH.items()}
        weights = models[variant]
        self._weights = weights.mean(axis=0) if fold is None else weights[fold].copy()
        self._weights.setflags(write=False)

    def infer(
        self,
        search: Iterable[Iterable[tuple[str, float]]],
        writer: Iterable[Iterable[str]],
        *,
        limit: int | None = DEPTH,
    ) -> list[list[RankedKey]]:
        """Rank aligned batches by descending score and then ascending key.

        Search duplicates take their best score. Writer duplicates keep
        their first occurrence and ranks are compacted. At most 16 distinct
        writer keys are allowed. An empty source preserves the other list.
        limit=None returns the entire union. No score tolerance is applied
        to issued order. Expected ties are a separate offline judgment.
        """
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("invalid result depth")
        return [self._rank(a, b, limit) for a, b in zip(search, writer, strict=True)]

    def _rank(self, search, writer, limit):
        if isinstance(writer, str) or isinstance(search, str):
            raise ValueError("expected proposal lists")
        best = {}
        for key, score in search:
            _validate_key(key)
            if not isinstance(score, Real) or isinstance(score, bool) or not math.isfinite(score):
                raise ValueError("invalid search score")
            best[key] = max(float(score), best.get(key, -math.inf))
        ranks = {}
        for key in writer:
            _validate_key(key)
            ranks.setdefault(key, len(ranks) + 1)
        if len(ranks) > WRITER_DEPTH:
            raise ValueError("too many distinct writer proposals")
        if not best:
            return [RankedKey(k, 1 / i) for k, i in ranks.items()][:limit]

        keys = sorted(best, key=lambda k: (-best[k], k))
        if not ranks:
            return [RankedKey(k, best[k]) for k in keys[:limit]]
        search_scores = np.fromiter((best[k] for k in keys), float, len(keys))
        keys.extend(sorted(ranks.keys() - best.keys()))
        writer_ranks = np.fromiter((ranks.get(k, 0) for k in keys), float, len(keys))
        scores = self._score(search_scores, writer_ranks)
        order = np.lexsort((keys, -scores))[:limit]
        return [RankedKey(keys[i], float(scores[i])) for i in order]

    def _score(self, search, writer):
        # Search keys first in score order. Exact score ties have midrank.
        n = len(search)
        edges = np.r_[0, 1 + np.flatnonzero(search[1:] != search[:-1]), n]
        rank = np.repeat((edges[:-1] + edges[1:] + 1) / 2, np.diff(edges))
        with np.errstate(over="raise", invalid="raise"):
            gap = search[0] - search
            x = np.zeros((len(writer), len(self._weights)))
            x[:n, 0] = -np.log(rank)
            x[:n, 1] = -np.log1p(gap)
            # Each new key gets a writer-only offset and rank decay. Shared
            # keys retain their search evidence and get a separate boost.
            x[n:, 2] = 1
            x[n:, 3] = -np.log(writer[n:])
            shared = np.flatnonzero(writer[:n])
            x[shared, 4] = 1
            x[shared, 5] = -np.log(writer[shared])
            if x.shape[1] == WIDTH["gate"]:
                x[n:, 6] = np.log1p(gap[1]) if n > 1 else 0
                x[n:, 7] = np.log(np.exp(-gap[:DEPTH]).sum())
                x[n:, 8] = (1 / (rank[shared] * writer[shared])).sum()
            scores = x @ self._weights
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite output")
        return scores
