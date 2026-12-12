from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _Segments:
    start: np.ndarray
    length: np.ndarray

    @classmethod
    def split(cls, change):
        start = np.flatnonzero(np.r_[True, change]) if len(change) else np.array([0])
        return cls(start, np.diff(np.r_[start, len(change) + 1]))

    def normalizer(self, x):
        return np.repeat(np.logaddexp.reduceat(x, self.start), self.length)

    def reweight(self, x, reference):
        y = x + (self.normalizer(reference) - self.normalizer(x))
        single = self.start[self.length == 1]
        y[single] = reference[single]
        return y


class Support:
    def __init__(self, groups, signature):
        if not (
            groups.ndim == 2
            and signature.shape == groups.shape
            and groups.dtype.kind == "i"
            and signature.dtype.kind == "i"
            and (groups >= -1).all()
            and (signature >= -1).all()
            and np.array_equal(groups < 0, signature < 0)
        ):
            raise ValueError("misaligned support classes")
        row, col = np.nonzero(groups >= 0)
        order = np.lexsort((signature[row, col], groups[row, col], row))
        self.cells = (row[order], col[order])
        self.shape = groups.shape
        if not len(row):
            empty = np.empty(0, np.int64)
            self.formula = self.support = _Segments(empty, empty)
            return
        formula = (np.diff(self.cells[0]) != 0) | (np.diff(groups[self.cells]) != 0)
        self.formula = _Segments.split(formula)
        self.support = _Segments.split(formula | (np.diff(signature[self.cells]) != 0))

    def restore(self, x):
        out = np.zeros(self.shape, np.float64)
        out[self.cells] = x
        return out

    def price(self, prior, native, total, a, b, *, matched=False):
        if not (
            0 <= a <= 1
            and 0 <= b <= 1
            and all(x.shape == self.shape and x.dtype.kind == "f" for x in (total, native, prior))
        ):
            raise ValueError("invalid adjustment")
        p, u, x = (q[self.cells].astype(np.float64, copy=False) for q in (prior, native, total))
        if not len(x):
            return self.restore(x)
        if not all(np.isfinite(y).all() for y in (p, u, x)):
            raise ValueError("nonfinite physical score")
        target = x - b * u
        if matched:
            scalar = x - a * u
            matched_price = self.formula.reweight(scalar, target)
            return self.restore(self.support.reweight(x, matched_price))
        common = self.support.normalizer(p) - self.support.normalizer(p - u)
        single = self.support.start[self.support.length == 1]
        common[single] = u[single]
        return self.restore(self.formula.reweight(x - a * common, target))
