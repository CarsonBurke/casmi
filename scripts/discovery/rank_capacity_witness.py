"""Achievability diagnostic. Return aggregate numbers, never a price or model."""

from __future__ import annotations

import numpy as np

from casmi import metric
from scripts.discovery.rank_capacity import require


def _interval(s, d, truth, other, sign):
    """Open interval in t where sign * rival advantage is strictly above tolerance."""
    advantage = (s[other] - s[truth]) * sign
    slope = (d[other] - d[truth]) * sign
    lo = np.full(len(truth), -np.inf)
    hi = np.full(len(truth), np.inf)
    tol = metric.TIE_RTOL
    for offset, change in ((1.0, 0.0), (s[truth], d[truth]), (-s[truth], -d[truth])):
        a, b = advantage - tol * offset, slope - tol * change
        boundary = np.divide(-a, b, out=np.zeros_like(a), where=b != 0)
        lo = np.where(b > 0, np.maximum(lo, boundary), lo)
        hi = np.where(b < 0, np.minimum(hi, boundary), hi)
        hi[(b == 0) & (a <= 0)] = -np.inf
    return lo, hi


def line(s, d, a, b, owner, weights, lo, hi):
    """Sweep one price direction, including entries into and exits from ties.

    Only the interior of score cells is proposed. A direct evaluation under
    the external tie metric is required before accepting any improvement.
    """
    n = len(weights)
    q = owner[a]
    better = np.zeros(n, int)
    tied = np.bincount(q, minlength=n)
    times, groups, db, dt = [], [], [], []
    for sign in (-1, 1):
        left, right = _interval(s, d, a, b, sign)
        init = (left < right) & (left <= lo) & (right > lo)
        z = np.bincount(q[init], minlength=n)
        tied -= z
        if sign == 1:
            better += z
        for limit, direction in ((left, 1), (right, -1)):
            mask = (left < right) & (lo < limit) & (limit < hi)
            times.append(limit[mask])
            groups.append(q[mask])
            db.append(np.full(mask.sum(), direction if sign == 1 else 0))
            dt.append(np.full(mask.sum(), -direction))
    t = np.concatenate(times)
    if not len(t):
        return 0.0
    # For coincident events evaluate the net change by grouping per
    # (owner,t). This avoids transient negative tie counts.
    group = np.concatenate(groups)
    order = np.lexsort((t, group))
    t, g = t[order], group[order]
    ix = np.flatnonzero(np.r_[True, (t[1:] != t[:-1]) | (g[1:] != g[:-1])])
    t, g = t[ix], g[ix]
    first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    length = np.diff(np.r_[first, len(g)])

    def steps(change, initial):
        val = np.add.reduceat(np.concatenate(change)[order], ix)
        c = np.cumsum(val)
        after = initial[g] + c - np.repeat((c - val)[first], length)
        return after - val, after

    before_b, after_b = steps(db, better)
    before_t, after_t = steps(dt, tied)
    gain = weights[g] * (metric.expected_rr(after_b, after_t) - metric.expected_rr(before_b, before_t))
    order = np.argsort(t)
    t = t[order]
    ids = np.flatnonzero(np.r_[True, np.diff(t) != 0])
    steps = np.r_[0.0, np.cumsum(np.add.reduceat(gain[order], ids))]
    limits = np.r_[lo, t[ids], hi]
    k = steps.argmax()
    return 0.5 * (limits[k] + limits[k + 1])


def seek(panel, d, seed):
    """Evaluate one global in-sample linear score, with native monotonicity restrictions."""
    x = d.x
    owner = panel["owner"]
    active = panel["active"][owner]
    fixed = np.isfinite(panel["fallback"])
    weights = panel["weight"]

    def value(beta):
        z = np.where(fixed, panel["fallback"], x @ beta)
        rr = np.nan_to_num(metric.grouped_rr(panel["start"], panel["truth"], z))
        return z, rr

    def summary(rr):
        return dict(
            rr=float(weights @ rr),
            first=int(((rr == 1) & panel["active"]).sum()),
            writer_rr=float(rr[panel["writer"]].mean()),
        )

    # All registered slopes are feasible for a single global witness.
    # Their mean is another admissible point. No outcome or feature is
    # transported to any different axis.
    candidates = [*seed, np.mean(seed, axis=0)]
    values = np.array([weights @ value(v)[1] for v in candidates])
    beta = candidates[values.argmax()].copy()
    s, rr = value(beta)
    initial = summary(rr)
    accepted = 0
    lower = np.full(len(beta), -100.0)
    lower[[0, 1, 3, 5]] = [1e-3, 0.0, 0.0, 0.0]
    require(
        np.all(beta >= lower) and np.all(beta < 100) and np.isfinite(s[active]).all(), "wrong price bounds"
    )
    # Breakpoints are estimated from arithmetic on the stored rows. A
    # directional maximum is sufficient for a lower bound, no optimality claim.
    for _ in range(3):
        prev = accepted
        for j in range(len(beta)):
            shift = line(s, x[:, j], d.truth, d.other, owner, weights, lower[j] - beta[j], 100 - beta[j])
            proposal = beta.copy()
            proposal[j] = np.clip(beta[j] + shift, lower[j], 100.0)
            new, trial = value(proposal)
            if weights @ (trial - rr) > 1e-11:
                beta, s, rr = proposal, new, trial
                accepted += 1
        if prev == accepted:
            break
    return dict(initial=initial, optimized=summary(rr), accepted=int(accepted))
