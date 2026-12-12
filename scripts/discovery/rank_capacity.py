"""Exact positive-dependence certificates and conservative RR loss packing.

All certificates live only in memory. A nonempty positive combination
of answer-minus-rival differences that is exactly zero rules out strict
wins on the whole support under one linear score.
"""

from __future__ import annotations

import time
import warnings
from fractions import Fraction

import numpy as np
from scipy.linalg import qr
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix, vstack


def require(ok, why):
    if not ok:
        raise ValueError(why)


def _lp(c, **kw):
    # Thread count is a native HiGHS option. SciPy forwards it after warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*", category=OptimizeWarning)
        return linprog(
            c, method="highs-ds", options={"threads": 1, "parallel": False, "time_limit": 1.8}, **kw
        )


def dyadic(x):
    """Scale each represented binary64 column to *exact* integers before subtracting."""
    require(np.isfinite(x).all() and x.dtype == np.float64, "invalid coordinates")
    exponents = np.frexp(x)[1].min(axis=0)
    powers = 53 - np.minimum(0, exponents)
    y = np.ldexp(x, powers)
    require(np.isfinite(y).all() and np.array_equal(y, np.rint(y)), "dyadic scaling overflow")
    return y


def positive_null(rows, pivot):
    """Integer Bareiss elimination. Check all columns, including unpivoted ones.

    A nonzero minor of size m−1 and a positive exact null vector imply a
    minimal linear dependence of the m selected rows. QR and the numerical
    LP only select candidate rows and columns, never certify them.
    """
    m = len(rows)
    if m < 2 or len(pivot) != m - 1:
        return None
    a = [[row[j] for row in rows] for j in pivot]
    prev = 1
    for i in range(m - 1):
        k = next((k for k in range(i, m - 1) if a[k][i]), None)
        if k is None:
            return None
        a[k], a[i] = a[i], a[k]
        p = a[i][i]
        for j in range(i + 1, m - 1):
            q = a[j][i]
            for t in range(i + 1, m):
                a[j][t] = (p * a[j][t] - q * a[i][t]) // prev
        prev = p
    w = [0] * (m - 1) + [abs(prev)]
    for i in reversed(range(m - 1)):
        val = -sum(t * u for t, u in zip(a[i][i + 1 :], w[i + 1 :], strict=True))
        w[i], rem = divmod(val, a[i][i])
        if rem or w[i] <= 0:
            return None
    if any(sum(t * u for t, u in zip(col, w, strict=True)) for col in zip(*rows, strict=True)):
        return None
    return w


class Differences:
    """Store the original exact operands, and a scaled floating search matrix."""

    def __init__(self, x, truth, other, signs=(0, 1, 3, 5)):
        self.truth = truth
        self.other = other
        self.scaled = dyadic(x)
        self.n = len(other)
        self.p = x.shape[1]
        self.signs = tuple(signs)
        self.extra = np.arange(self.n, self.n + len(signs))
        unit = np.eye(self.p)[list(signs)]
        d = x[truth] - x[other]
        self.alias = (d == 0).all(axis=1)
        length = np.max(abs(d), axis=1)
        self.search = np.vstack((d / np.where(length > 0, length, 1)[:, None], unit))
        self.x = x
        self._integers = {}

    def row(self, i):
        if i not in self._integers:
            if i >= self.n:
                j = self.signs[i - self.n]
                self._integers[i] = [int(t == j) for t in range(self.p)]
            else:
                a, b = self.scaled[self.truth[i]], self.scaled[self.other[i]]
                self._integers[i] = [int(x) - int(y) for x, y in zip(a, b, strict=True)]
        return self._integers[i]

    def certify(self, subset):
        d = self.search[subset]
        if len(subset) > self.p + 1:
            return None
        _, _, perm = qr(d, pivoting=True, mode="economic", check_finite=False)
        return positive_null([self.row(int(i)) for i in subset], perm[: len(subset) - 1])

    def circuit(self, ids, *, signed=False, cost=None):
        """Seek one contradiction. A numerical solver failure is inconclusive."""
        if not len(ids):
            return None
        if signed:
            ids = np.r_[ids, self.extra]
        a = self.search[ids]
        c = np.zeros(len(a)) if cost is None else cost
        result = _lp(c, A_eq=np.vstack((a.T, np.ones(len(a)))), b_eq=np.r_[np.zeros(self.p), 1.0])
        if not result.success:
            return None
        for tol in (1e-10, 0.0, 1e-7):
            selected = ids[result.x > tol]
            w = self.certify(selected)
            if w is not None:
                return selected, w
        return None

    def feasible(self, ids, signed=False):
        """Find a strict ordering, then verify every inequality in integer arithmetic."""
        if not len(ids):
            return True
        if signed:
            ids = np.r_[ids, self.extra]
        a = self.search[ids]
        fit = _lp(np.zeros(self.p), A_ub=-a, b_ub=-np.ones(len(ids)), bounds=(None, None))
        if not fit.success:
            return False
        # Convert the proposed coefficients to the scaled row coordinates.
        # Converting exact products by a common positive power of two
        # preserves their signs even on numerically marginal cases.
        ratios = [float(t).as_integer_ratio() for t in fit.x]
        den = [b << int(p) for (_, b), p in zip(ratios, self.powers, strict=True)]
        common = max(den)
        w = [a * (common // d) for (a, _), d in zip(ratios, den, strict=True)]
        return all(sum(v * t for v, t in zip(self.row(int(i)), w, strict=True)) > 0 for i in ids)

    @property
    def powers(self):
        if not hasattr(self, "_powers"):
            self._powers = 53 - np.minimum(0, np.frexp(self.x)[1].min(axis=0))
        return self._powers

    def breaks(self, proof, left, right):
        """Whether adding one product coordinate removes this minimal dependence."""
        ids, w = proof
        value = 0
        for i, t in zip(ids, w, strict=True):
            if i < self.n:
                a, b = self.scaled[self.truth[i]], self.scaled[self.other[i]]
                value += t * (int(a[left]) * int(a[right]) - int(b[left]) * int(b[right]))
        return value != 0


def tie_loss(m):
    """Minimum expected RR25 loss if m rivals are at least level with the answer."""
    return 1 - sum((Fraction(1, i) for i in range(1, min(25, m + 1) + 1)), Fraction()) / (m + 1)


def incidence(sets, n):
    cols = [np.unique(s) for s in sets]
    return csc_matrix(
        (np.ones(sum(map(len, cols))), np.concatenate(cols), np.r_[0, np.cumsum([len(s) for s in cols])]),
        shape=(n, len(sets)),
    )


def min_failures(sets, owner, deadline=float("inf")):
    """A fractional disjoint packing gives a lower bound on failed owner count."""
    if not sets or time.process_time() >= deadline:
        return 0
    m = incidence([owner[a] for a in sets], owner.max() + 1)
    sol = _lp(-np.ones(len(sets)), A_ub=m, b_ub=np.ones(m.shape[0]))
    if not sol.success:
        return 0
    # Any nonnegative integer loads certify the ratio, including suboptimal ones.
    units = np.floor(np.maximum(sol.x, 0) * 10**7).astype(np.int64)
    high = int((m.astype(np.int64) @ units).max())
    return (int(units.sum()) + high - 1) // high if high else 0


def packed_loss(sets, owner, weights, steps=6, deadline=float("inf")):
    """Allow multiple failures per owner using sorted-prefix loss constraints.

    Every positive circuit needs at least one nonpositive margin. A failed
    edge can service all circuits containing it. For m failures on an owner,
    bound paid mass by the m largest incident edge loads. No independence
    across repeated owners or across circuits is assumed.
    """
    if not sets or time.process_time() >= deadline:
        return Fraction()
    ids = np.unique(np.concatenate(sets))
    q = owner[ids]
    groups, inv = np.unique(q, return_inverse=True)
    pos = np.argsort(inv, kind="stable")
    slices = np.split(pos, np.cumsum(np.bincount(inv))[:-1])
    weight = [weights[i] for i in groups]
    edges = incidence([np.searchsorted(ids, s) for s in sets], len(ids)).tocsr()
    kmax = max(map(len, slices))
    loss = [tie_loss(i) for i in range(kmax + 1)]
    # Unit-normalized objective for HiGHS. Final verification below uses
    # exact rational capacities and does not trust the LP tolerance.
    base = max(weight)
    caps = [[float(w / base * x) for x in loss] for w in weight]
    constraints = edges
    bounds = np.array([caps[j][1] for j in inv])
    best = Fraction()
    for _ in range(steps):
        if time.process_time() >= deadline:
            break
        sol = _lp(-np.ones(len(sets)), A_ub=constraints, b_ub=bounds)
        if not sol.success:
            break
        units = np.floor(np.maximum(sol.x, 0) * 10**8).astype(np.int64)
        loads = edges.astype(np.int64) @ units
        scale = None
        additions = []
        for j, rows in enumerate(slices):
            order = rows[np.argsort(-loads[rows])]
            sums = np.cumsum(loads[order])
            summ = sums * 1e-8
            over = summ - caps[j][1 : len(rows) + 1]
            if over.max() > 1e-7:
                k = int(over.argmax())
                additions.append((order[: k + 1], caps[j][k + 1]))
            for k, total in enumerate(sums, 1):
                if total:
                    bound = weight[j] * loss[k] / int(total)
                    scale = min(scale, bound) if scale is not None else bound
        if scale is not None:
            best = max(best, int(units.sum()) * scale)
        if not additions:
            break
        cuts = incidence([r for r, _ in additions], len(ids)).T @ edges
        rhs = np.array([v for _, v in additions])
        constraints = vstack((constraints, cuts)).tocsr()
        bounds = np.r_[bounds, rhs]
    return best
