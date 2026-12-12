from dataclasses import dataclass
from math import fsum

import numpy as np


@dataclass(frozen=True)
class DoseSeries:
    ce: np.ndarray
    off: np.ndarray
    scores: np.ndarray

    def mean(self) -> np.ndarray:
        totals = np.add.reduceat(self.scores, self.off[:-1], axis=0)
        counts = np.diff(self.off)
        return totals / (counts if totals.ndim == 1 else counts[:, None])


def collapse_doses(ce: np.ndarray, scores: np.ndarray, off: np.ndarray) -> DoseSeries:
    ce, scores, off = map(np.asarray, (ce, scores, off))
    if scores.ndim not in (1, 2) or not scores.size or scores.dtype.kind not in "iuf":
        raise ValueError("expected a nonempty scan vector or scan by score matrix")
    n = len(scores)
    if (
        off.ndim != 1
        or off.dtype.kind != "i"
        or len(off) < 2
        or off[0] != 0
        or off[-1] != n
        or np.any(off[1:] <= off[:-1])
    ):
        raise ValueError("invalid series offsets")
    if ce.shape != (n, 6) or ce.dtype.kind not in "iuf" or np.isinf(ce).any() or (ce < 0).any():
        raise ValueError("expected six nonnegative energy slots with zero or NaN padding")
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite signed score")

    levels = np.sort(np.where(ce > 0, ce, 0))
    levels[:, 1:] *= levels[:, 1:] != levels[:, :-1]
    levels = np.take_along_axis(levels, np.argsort(levels == 0, stable=True), axis=1)
    width = np.count_nonzero(levels, axis=1)
    if not width.all():
        raise ValueError("unknown dose cannot identify a collision setting")
    energy = levels.sum(axis=1, dtype=float) / width
    group = np.repeat(np.arange(len(off) - 1), np.diff(off))
    order = np.lexsort((*levels.T[::-1], energy, group))
    levels = levels[order]
    start = np.r_[True, np.any(levels[1:] != levels[:-1], axis=1)]
    start[off[:-1]] = True
    first = np.flatnonzero(start)
    result = scores[order[first]].astype(float)
    columns = result.reshape(len(first), -1)
    sizes = np.diff(np.r_[first, n])
    for i in np.flatnonzero(sizes > 1):
        block = scores[order[first[i] : first[i] + sizes[i]]].reshape(sizes[i], -1)
        for column, values in enumerate(block.T):
            distinct = np.unique(values)
            columns[i, column] = fsum(distinct) / len(distinct)
    return DoseSeries(levels[first], np.searchsorted(first, off), result)
