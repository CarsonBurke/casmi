"""Ex-post RR25 limits on an immutable, one-slot-per-key ranking.

One dimension uses all crossings, including the exact tolerance boundaries.
Two dimensions use branch-and-bound on four compact projective triangles.
Neither method exports a maximizing parameter or a modified ranking.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import count, product

import numpy as np

from casmi.eval.replay import require
from casmi.metric import TIE_RTOL, expected_rr


@dataclass(frozen=True)
class Ranks:
    """Compact owner and negative indices, restricted to owners with a truth."""

    slot: np.ndarray
    q: np.ndarray
    target: np.ndarray
    total: np.ndarray
    size: int

    @classmethod
    def make(cls, owner, truth, n):
        require(
            owner.ndim == 1 and truth.shape == owner.shape and truth.dtype == bool and n > 0, "wrong roster"
        )
        width = np.bincount(owner, minlength=n)
        require(len(width) == n and (width > 0).all(), "missing owner")
        hits = np.bincount(owner[truth], minlength=n)
        require((hits <= 1).all(), "more than one slot per key")
        target = np.full(n, -1)
        target[owner[truth]] = np.flatnonzero(truth)
        slot = np.flatnonzero(~truth & (hits[owner] == 1))
        return cls(slot, owner[slot], target, width - 1, len(owner))

    def scores(self, *vectors):
        require(all(x.shape == (self.size,) and np.isfinite(x).all() for x in vectors), "invalid scores")

    def rr(self, better, worse):
        tied = self.total - better - worse
        require((tied >= 0).all(), "negative ties")
        return np.where(self.target >= 0, expected_rr(better, tied), 0.0)

    def grade(self, scores):
        self.scores(scores)
        delta = scores[self.slot] - scores[self.target[self.q]]
        tol = TIE_RTOL * np.maximum(1, np.abs(scores[self.target[self.q]]))
        n = len(self.total)
        return self.rr(
            np.bincount(self.q[delta > tol], minlength=n), np.bincount(self.q[delta < -tol], minlength=n)
        )


def intervals(r, base, direction, side):
    """For each rival, return the open interval of strict superiority or inferiority.

    side*(rival - answer) must exceed all three affine functions
    eps, eps*answer and -eps*answer simultaneously.
    """
    idx = r.target[r.q]
    y, x = base[idx], direction[idx]
    delta = side * (base[r.slot] - y)
    slope = side * (direction[r.slot] - x)
    lo = np.full(len(y), -np.inf, dtype=y.dtype)
    hi = -lo
    for p, q in ((1, 0), (y, x), (-y, -x)):
        a = delta - TIE_RTOL * p
        b = slope - TIE_RTOL * q
        flat = b == 0
        lo[flat & (a <= 0)] = np.inf
        cut = np.divide(-a, b, where=~flat, out=np.zeros_like(b))
        np.maximum(lo, cut, out=lo, where=b > 0)
        np.minimum(hi, cut, out=hi, where=b < 0)
    valid = lo < hi
    q = r.q[valid]
    lo, hi = lo[valid], hi[valid]
    lower, upper = np.isfinite(lo), np.isfinite(hi)
    initial = np.bincount(q[~lower], minlength=len(r.total))
    points = np.r_[hi[upper], lo[lower]]
    ids = np.r_[q[upper], q[lower]]
    step = np.where(np.arange(len(ids)) < upper.sum(), -1, 1)
    return initial, points, ids, step


def sweep(r, base, direction, weights):
    """All real additive coefficients. Each column of weights is one objective.

    At a crossing remove all closing strict intervals, score the point with
    its ties, then add all opening intervals. Include zero and both rays.
    The higher-dimensional oracle allowing a different coefficient on every
    owner falls out of the same cumulative events.
    """
    r.scores(base, direction)
    n = len(r.total)
    require(
        weights.ndim == 2 and len(weights) == n and (weights >= 0).all() and np.isfinite(weights).all(),
        "invalid objective",
    )
    d = base.astype(np.longdouble)
    x = direction.astype(np.longdouble)
    b, pb, qb, sb = intervals(r, d, x, 1)
    w, pw, qw, sw = intervals(r, d, x, -1)
    initial = r.rr(b, w)
    if not (len(pb) + len(pw)):
        fixed = initial @ weights
        return dict(best=fixed, positive=fixed, negative=fixed, owner=initial, breakpoints=0)
    p = np.r_[pb, pw]
    q = np.r_[qb, qw]
    opening = np.r_[sb, sw] > 0
    # Sort by coefficient, point before right limit, then owner. Collapse
    # simultaneous changes per owner before consulting expected_rr.
    order = np.lexsort((q, opening, p))
    p, q, opening = p[order], q[order], opening[order]
    boundary = (p[1:] != p[:-1]) | (opening[1:] != opening[:-1])
    by_owner = np.flatnonzero(np.r_[True, boundary | (q[1:] != q[:-1])])
    step_b = np.add.reduceat(np.r_[sb, np.zeros_like(sw)][order], by_owner)
    step_w = np.add.reduceat(np.r_[np.zeros_like(sb), sw][order], by_owner)
    p, q, opening = p[by_owner], q[by_owner], opening[by_owner]
    perm = q.argsort(kind="stable")
    ids = q[perm]
    start = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])

    def prefix(init, step):
        total = np.cumsum(step[perm])
        offsets = np.zeros(n, dtype=np.int64)
        offsets[ids[start]] = total[start] - step[perm[start]]
        result = np.empty_like(total)
        result[perm] = total - offsets[ids] + init[ids]
        return result

    after_b, after_w = prefix(b, step_b), prefix(w, step_w)
    ties = r.total[q] - after_b - after_w
    require((ties >= 0).all() and (after_b >= 0).all() and (after_w >= 0).all(), "invalid event counts")
    after = expected_rr(after_b, ties)
    before = expected_rr(after_b - step_b, ties + step_b + step_w)
    owner_best = initial.copy()
    np.maximum.at(owner_best, q, after)
    # Each objective has the same event order, but need not attain a
    # maximum at the same coefficient. Never return optimizing positions.
    end = np.flatnonzero(np.r_[(p[1:] != p[:-1]) | (opening[1:] != opening[:-1]), True])
    zero = int(np.count_nonzero((p[end] < 0) | ((p[end] == 0) & ~opening[end])))
    start_score = initial @ weights
    curve = np.empty((len(end) + 1, weights.shape[1]))
    curve[0] = start_score
    curve[1:] = start_score + np.cumsum((after - before)[:, None] * weights[q], axis=0)[end]
    np.testing.assert_allclose(curve[zero], r.grade(base) @ weights, atol=1e-11, rtol=0)
    return dict(
        best=curve.max(0),
        positive=curve[zero:].max(0),
        negative=curve[: zero + 1].max(0),
        owner=owner_best,
        breakpoints=int(1 + (p[1:] != p[:-1]).sum()),
    )


@dataclass
class Vertex:
    point: np.ndarray
    flags: np.ndarray


class Plane:
    """Bound RR over two additive corrections with unlimited signs and magnitudes.

    Represent (a,b) by homogeneous coordinates (z,u,v), z>0, a=u/z, b=v/z.
    All comparisons are linear tests in these coordinates including the tie
    convention. A strict lower certificate on each finite vertex and a weak
    one on each infinite vertex holds over every finite point of a triangle.
    """

    def __init__(self, r, base, x, y, weights):
        r.scores(base, x, y)
        require(
            weights.shape == r.total.shape and (weights >= 0).all() and np.isfinite(weights).all(),
            "bad weights",
        )
        self.r, self.weights = r, weights
        self.base, self.x, self.y = base, x, y
        self.delta = tuple(t[r.slot] - t[r.target[r.q]] for t in (base, x, y))
        self.err = tuple(np.abs(d) for d in self.delta)
        self.ans = tuple(t[r.target] for t in (base, x, y))
        self.best = float(weights @ r.grade(base))
        self.calls = 0

    def vertex(self, p):
        z, u, v = p
        self.calls += 1
        d = z * self.delta[0] + u * self.delta[1] + v * self.delta[2]
        t = z * self.ans[0] + u * self.ans[1] + v * self.ans[2]
        eps_t = (TIE_RTOL * t)[self.r.q]
        # Widen the possible rank set for near-cancelling affine tests.
        # Exact structural zeros at infinity do not block strict interior claims.
        scale = z * self.err[0] + abs(u) * self.err[1] + abs(v) * self.err[2]
        sy = z * np.abs(self.ans[0]) + abs(u) * np.abs(self.ans[1]) + abs(v) * np.abs(self.ans[2])
        d -= 32 * np.finfo(float).eps * (scale + TIE_RTOL * sy[self.r.q])
        tol = np.maximum(TIE_RTOL * z, np.abs(eps_t))
        flags = (d > tol if z else d >= tol).astype(np.uint8)
        # A single *common* linear witness that the rival is not worse
        # suffices, even though the tie band itself is nonconvex.
        flags |= (d >= -TIE_RTOL * z).astype(np.uint8) << 1
        flags |= (d >= -eps_t).astype(np.uint8) << 2
        flags |= (d >= eps_t).astype(np.uint8) << 3
        if z:
            rr = self.r.grade(self.base + (u / z) * self.x + (v / z) * self.y)
            self.best = max(self.best, float(self.weights @ rr))
        return Vertex(p, flags)

    def upper(self, vertices):
        common = vertices[0].flags & vertices[1].flags & vertices[2].flags
        n = len(self.r.total)
        better = np.bincount(self.r.q[(common & 1) != 0], minlength=n)
        uncertain = np.bincount(self.r.q[common == 0], minlength=n)
        return float(self.weights @ self.r.rr(better, uncertain))

    def search(self, gap=1e-5, budget=2400):
        require(gap >= 0 and budget >= 0, "invalid certificate budget")
        sequence = count()
        heap = []

        def enqueue(vertices):
            upper = self.upper(vertices)
            if upper > self.best:
                heapq.heappush(heap, (-upper, next(sequence), vertices))

        zero = self.vertex(np.array([1.0, 0.0, 0.0]))
        xs = [self.vertex(np.array([0.0, k, 0.0])) for k in (-1.0, 1.0)]
        ys = [self.vertex(np.array([0.0, 0.0, k])) for k in (-1.0, 1.0)]
        for a, b in product(xs, ys):
            enqueue((zero, a, b))
        steps = 0
        while heap and -heap[0][0] > self.best + gap and steps < budget:
            _, _, tri = heapq.heappop(heap)
            # Longest-edge bisection. Evaluate the midpoint once for both children.
            i = max(range(3), key=lambda j: np.sum((tri[j - 2].point - tri[j - 1].point) ** 2))
            c, a, b = tri[i], tri[i - 2], tri[i - 1]
            mid = self.vertex(0.5 * (a.point + b.point))
            enqueue((c, a, mid))
            enqueue((c, mid, b))
            steps += 1
        upper = max(self.best, -heap[0][0]) if heap else self.best
        return dict(
            lower=self.best,
            upper=upper,
            gap=upper - self.best,
            splits=steps,
            active=len(heap),
            vertices=self.calls,
            tolerance=gap,
            budget=budget,
        )
