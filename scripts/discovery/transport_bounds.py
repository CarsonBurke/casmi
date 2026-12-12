"""Judge-only sensitivity to joint acquisition and membership shift.

Every feature that identifies an acquisition cell is available before proposal.
Validation membership enters only as a possible change of population composition.
These routines never return rankings or select a forecast from release outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp

from casmi.eval.acquisition import ess, host_design, normalize
from casmi.eval.replay import require
from scripts.kaggle.protocol_panel import BANDS


def cells(frame, coarse=False):
    """Scan count and low-mass flag first. Never read responses or class here."""
    cols = ["scans", "band", "has_positive", "has_negative", "multi_pmz"]
    require(not any(frame.select(cols).null_count().row(0)), "missing acquisition metadata")
    scans = frame["scans"].to_numpy()
    band = frame["band"].to_numpy()
    require(np.isin(band, BANDS).all() and (scans >= 1).all(), "unknown acquisition cell")
    x = [np.minimum(scans, 4) if coarse else scans, band == BANDS[0], band == BANDS[2]]
    if not coarse:
        x.extend(frame[k].to_numpy() for k in cols[2:])
    return np.column_stack(x).astype(np.int64)


def moments(x, masked, mean, share):
    design, n_eq = host_design(x[:, 0], x[:, 1], mean)
    if share is not None:
        require(masked.dtype == bool and 0 < share < 1, "invalid composition")
        design = np.column_stack([masked.astype(float) - share, design])
        n_eq += 1
    return design[:, :n_eq], design[:, n_eq:]


def balanced(x, masked, mean=3.75, share=0.15):
    """KL projection onto all constraints in one step. No access to Y."""
    eq, upper = moments(x, masked, mean, share)
    design = np.column_stack([eq, upper])

    def dual(theta):
        log_w = design @ theta
        total = logsumexp(log_w)
        return total, np.exp(log_w - total) @ design

    fit = minimize(
        dual,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * eq.shape[1] + [(None, 0.0)] * upper.shape[1],
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500},
    )
    if not fit.success:
        return None
    log_w = design @ fit.x
    w = np.exp(log_w - logsumexp(log_w))
    if max(np.abs(w @ eq).max(), (w @ upper).max()) > 1e-7:
        return None
    return w


def profile(w, x, masked, family):
    weight = normalize(w)
    return dict(
        **ess(weight, family),
        masked=float(weight @ masked),
        low=float(weight @ x[:, 1]),
        scans=float(weight @ x[:, 0]),
        below_three=float(weight @ (x[:, 0] < 3)),
        above_three=float(weight @ (x[:, 0] > 3)),
    )


def overlap(x, source, target, family):
    """Equal target-owner mass within support, then uniform source within each cell."""
    require(source.dtype == target.dtype == bool and source.any() and target.any(), "invalid roles")
    require(not np.intersect1d(family[source], family[target]).size, "shared family")
    _, cell = np.unique(x, axis=0, return_inverse=True)
    width = int(cell.max()) + 1
    n = np.bincount(cell[source], minlength=width)
    matched = target & (n[cell] > 0)
    mass = np.bincount(cell[matched], minlength=width)
    w = (mass / np.maximum(n, 1))[cell] * source
    require(np.isclose(w.sum(), matched.sum()), "lost target mass")
    return w / target.sum(), matched


def conditional_auc(x, masked, family, generated):
    """No fitted direction. Positive means more generated proposals on masked owners."""
    a, b = np.flatnonzero(masked), np.flatnonzero(~masked)
    _, cell = np.unique(x, axis=0, return_inverse=True)
    i, j = np.nonzero((cell[a, None] == cell[b]) & (family[a, None] != family[b]))
    delta = generated[a[i]] - generated[b[j]]
    return dict(
        pairs=len(i),
        masked=len(np.unique(i)),
        members=len(np.unique(j)),
        auc=float(np.mean((delta > 0) + 0.5 * (delta == 0))) if len(delta) else None,
    )


@dataclass
class Population:
    """A variable for each observed acquisition × validation-class cell."""

    x: np.ndarray
    masked: np.ndarray
    p: np.ndarray
    cell: np.ndarray

    @classmethod
    def observed(cls, x, masked):
        require(
            x.ndim == 2 and masked.shape == (len(x),) and len(x) > 0 and masked.dtype == bool,
            "invalid population",
        )
        grid, cell, counts = np.unique(
            np.column_stack([x, masked]), axis=0, return_inverse=True, return_counts=True
        )
        return cls(grid[:, :-1], grid[:, -1].astype(bool), counts / len(x), cell)

    def averages(self, y):
        require(len(y) == len(self.cell) and y.ndim == 2 and np.isfinite(y).all(), "misaligned response")
        totals = np.zeros((len(self.p), y.shape[1]))
        np.add.at(totals, self.cell, y)
        return totals / np.bincount(self.cell)[:, None]

    def odds(self, gamma):
        """Within mixed cells allow a ratio of class density ratios up to gamma."""
        if gamma is None:
            return np.empty((0, len(self.p)))
        require(np.isfinite(gamma) and gamma >= 1, "invalid odds tolerance")
        # np.unique sorts membership last, placing the two observed states side by side.
        i = np.flatnonzero(np.all(self.x[1:] == self.x[:-1], axis=1))
        j = i + 1
        require(not self.masked[i].any() and self.masked[j].all(), "bad conditional order")
        rows = np.zeros((2 * len(i), len(self.p)))
        k = np.arange(len(i)) * 2
        rows[k, i], rows[k, j] = self.p[j], -gamma * self.p[i]
        rows[k + 1, j], rows[k + 1, i] = self.p[i], -gamma * self.p[j]
        return rows / self.p.min()

    def problem(self, *, gamma, cap, share, mean, missing=0.0, min_cap=False):
        """Return linear constraints independent of all model responses.

        Unobserved rows at 1, 3 and 16 scans suffice. Any other count is a
        convex combination of these with no more mass on either median tail.
        """
        require(0 <= missing <= 1 and (cap is None or cap >= 1), "invalid mass or density")
        grid = self.x[:, :2]
        m = self.masked
        if missing:
            extra = np.array(list(product((1, 3, 16), (0, 1), (0, 1))))
            grid = np.vstack((grid, extra[:, :2]))
            m = np.r_[m, extra[:, 2].astype(bool)]
        eq, upper = moments(grid, m, mean, share)
        n, k = len(grid), len(self.p)
        eq = np.column_stack((np.ones(n), eq)).T
        upper = np.vstack((upper.T, np.pad(self.odds(gamma), ((0, 0), (0, n - k)))))
        rhs = np.zeros(len(upper))
        unknown = (np.arange(n) >= k).astype(float)
        if missing:
            upper = np.vstack((upper, unknown))
            rhs = np.r_[rhs, missing]
        if min_cap:
            eq = np.column_stack([eq, np.zeros(len(eq))])
            upper = np.block([[upper, np.zeros((len(upper), 1))], [np.eye(k, n), -self.p[:, None]]])
            rhs = np.r_[rhs, np.zeros(k)]
            cost = np.r_[np.zeros(n), 1.0]
        else:
            cost = unknown
            if cap is not None:
                upper = np.vstack((upper, np.eye(k, n)))
                rhs = np.r_[rhs, cap * self.p]
        return dict(
            A_eq=eq,
            b_eq=np.r_[1.0, np.zeros(len(eq) - 1)],
            A_ub=upper,
            b_ub=rhs,
        ), cost

    def envelope(self, y, minimum, maximum, **scenario):
        """Each endpoint may choose a different distribution. Never export its weights."""
        constraints, missing = self.problem(**scenario)
        if solve(missing, constraints) is None:
            return None
        averages = self.averages(y)
        width = int(missing.sum())
        limits = []
        for sign, edge in ((1, minimum), (-1, maximum)):
            matrix = np.vstack([averages, np.broadcast_to(edge, (width, len(edge)))])
            limits.append([sign * solve(sign * v, constraints) for v in matrix.T])
        return np.array(limits).T


def solve(cost, constraints):
    """Feasibility failure is distinct from solver failure."""
    fit = linprog(cost, **constraints, method="highs")
    if fit.status == 2:
        return None
    require(
        fit.success and np.max(np.abs(fit.eqlin.residual)) < 1e-7 and np.min(fit.ineqlin.residual) > -1e-7,
        f"invalid solver result {fit.message}",
    )
    return float(fit.fun)
