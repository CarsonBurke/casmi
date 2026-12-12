from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np


class Ranking(NamedTuple):
    scores: np.ndarray
    order: np.ndarray
    start: np.ndarray


class Incumbent(NamedTuple):
    start: np.ndarray
    direct: np.ndarray
    owner: np.ndarray
    order: np.ndarray
    limit: int

    def apply(self, challenger, valid) -> Ranking:
        for col, dtype in ((challenger, np.float64), (valid, bool)):
            if not isinstance(col, np.ndarray) or col.shape != self.direct.shape or col.dtype != dtype:
                raise ValueError("expected aligned float64 scores and boolean support")
        if not np.isfinite(challenger[valid]).all():
            raise ValueError("nonfinite supported challenger score")
        order = self.order.copy()
        positions = np.flatnonzero(valid[order])
        source = order[positions]
        dest = source[np.lexsort((-challenger[source], self.owner[source]))]
        scores = self.direct.copy()
        scores[dest] = self.direct[source]
        order[positions] = dest

        width = np.diff(self.start)
        offsets = self.start.copy()
        if (width > self.limit).any():
            offsets[1:] = np.minimum(width, self.limit).cumsum()
            order = order[np.arange(len(order)) - self.start[self.owner] < self.limit]
        result = Ranking(scores, order, offsets)
        for a in result:
            a.flags.writeable = False
        return result


def validate(start, keys, direct, limit=25) -> Incumbent:
    keys = np.asarray(keys, dtype=object)
    if keys.ndim != 1:
        raise ValueError("expected a vector of canonical keys")
    n = len(keys)
    if (
        not isinstance(start, np.ndarray)
        or start.dtype != np.int64
        or start.ndim != 1
        or not len(start)
        or start[0] != 0
        or start[-1] != n
        or (start[1:] < start[:-1]).any()
    ):
        raise ValueError("invalid owner offsets")
    if type(limit) is not int or limit <= 0:
        raise ValueError("expected a positive integer limit")
    if not isinstance(direct, np.ndarray) or direct.shape != (n,) or direct.dtype != np.float64:
        raise ValueError("expected aligned float64 Direct scores")
    if not np.isfinite(direct).all():
        raise ValueError("nonfinite Direct score")
    token = re.compile(r"[!-~]+").fullmatch
    if not all(isinstance(k, str) and token(k) for k in keys):
        raise ValueError("expected nonempty printable ASCII keys without whitespace")
    if any(len(set(keys[i:j])) != j - i for i, j in zip(start[:-1], start[1:], strict=True)):
        raise ValueError("duplicate canonical key within owner")

    width = np.diff(start)
    owner = np.repeat(np.arange(len(width), dtype=np.int64), width)
    order = np.lexsort((keys, -direct, owner))
    incumbent = Incumbent(start.copy(), direct.copy(), owner, order, limit)
    for a in (incumbent.start, incumbent.direct, owner, order):
        a.flags.writeable = False
    return incumbent


def rank(start, keys, direct, challenger, valid, limit=25) -> Ranking:
    return validate(start, keys, direct, limit).apply(challenger, valid)
