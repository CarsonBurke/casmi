"""One normalised distribution per query over its catalogue rows, the writer's structures and "neither".

    log P(item) = z(item) - logsumexp over the query's items and the null outcome

    catalogue row i   z = theta_c . c_i                     (c_i: score gap to the list head, log release rank)
    write j           z = theta_w . w_j + beta_w . h + a_w  (w_j: the writer's own evidence for j)
    neither           z = beta_0 . h + a_0                  (truth in neither channel)

h holds query-level evidence. Shifting every logit of a query by one constant changes nothing, so the catalogue
channel is the reference and carries no query offset: the query evidence moves mass between channels, the item
features order items within one. The target is the set of items carrying the truth's key (aliases share its
likelihood); a query whose truth is in no item targets the null outcome.

Ranking by P(item) maximises expected reciprocal rank when P is calibrated; so a write's place in the list is where
its probability falls among the catalogue rows', and the gate (the absent-truth mass) is P(writes) + P(neither).
The catalogue coefficients are bounded so that P decreases along the release order (a score gap up, a deeper rank
down), which keeps the catalogue's own order intact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class Lists:
    """Items of contiguous queries. `*_q` give each item's query (0..n-1), sorted ascending."""

    cat_x: np.ndarray  # (n_cat, Pc)
    cat_q: np.ndarray
    cat_y: np.ndarray  # bool: carries the truth's key
    w_x: np.ndarray  # (n_w, Pw)
    w_q: np.ndarray
    w_y: np.ndarray
    h: np.ndarray  # (n, Ph) query evidence

    @property
    def n(self) -> int:
        return len(self.h)

    @property
    def null_y(self) -> np.ndarray:
        hit = np.bincount(self.cat_q, self.cat_y, self.n) + np.bincount(self.w_q, self.w_y, self.n)
        return hit == 0

    def subset(self, keep: np.ndarray) -> Lists:
        """The queries where `keep`, renumbered in order."""
        new = np.cumsum(keep) - 1
        c, w = keep[self.cat_q], keep[self.w_q]
        return Lists(self.cat_x[c], new[self.cat_q[c]], self.cat_y[c], self.w_x[w], new[self.w_q[w]], self.w_y[w],
                     self.h[keep])


@dataclass(frozen=True)
class Params:
    theta_c: np.ndarray
    theta_w: np.ndarray
    beta_w: np.ndarray
    beta_0: np.ndarray
    a_w: float
    a_0: float

    @staticmethod
    def sizes(lists: Lists) -> tuple[int, int, int]:
        return lists.cat_x.shape[1], lists.w_x.shape[1], lists.h.shape[1]

    @classmethod
    def unpack(cls, v: np.ndarray, pc: int, pw: int, ph: int) -> Params:
        i = np.cumsum([pc, pw, ph, ph, 1])
        return cls(v[:i[0]], v[i[0]:i[1]], v[i[1]:i[2]], v[i[2]:i[3]], float(v[i[3]]), float(v[i[4]]))

    def pack(self) -> np.ndarray:
        return np.concatenate([self.theta_c, self.theta_w, self.beta_w, self.beta_0, [self.a_w, self.a_0]])


@dataclass(frozen=True)
class LogProbs:
    cat: np.ndarray
    w: np.ndarray
    null: np.ndarray
    w_q: np.ndarray

    def absent(self) -> np.ndarray:
        """Per query, the gate: P(truth not among the catalogue rows)."""
        return np.bincount(self.w_q, np.exp(self.w), len(self.null)) + np.exp(self.null)


def _logits(p: Params, lists: Lists) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zc = lists.cat_x @ p.theta_c
    zw = lists.w_x @ p.theta_w + (lists.h @ p.beta_w + p.a_w)[lists.w_q]
    z0 = lists.h @ p.beta_0 + p.a_0
    return zc, zw, z0


def segment_max(values: np.ndarray, q: np.ndarray, n: int) -> np.ndarray:
    """Per-query maximum of items sorted by query (-inf for a query without items)."""
    starts = np.searchsorted(q, np.arange(n + 1))
    nonempty = starts[:-1] < starts[1:]
    out = np.full(n, -np.inf)
    if nonempty.any():
        out[nonempty] = np.maximum.reduceat(values, starts[:-1][nonempty])
    return out


def logsumexp3(zc: np.ndarray, zw: np.ndarray, z0: np.ndarray, lists: Lists) -> np.ndarray:
    """Per query, log of the summed exp over its catalogue items, write items and null logit (-inf entries allowed)."""
    m = np.maximum(np.maximum(z0, segment_max(zc, lists.cat_q, lists.n)), segment_max(zw, lists.w_q, lists.n))
    m = np.where(np.isfinite(m), m, 0.0)
    s = np.exp(z0 - m) + np.bincount(lists.cat_q, np.exp(zc - m[lists.cat_q]), lists.n)
    s += np.bincount(lists.w_q, np.exp(zw - m[lists.w_q]), lists.n)
    with np.errstate(divide="ignore"):
        return m + np.log(s)


def log_probs(p: Params, lists: Lists) -> LogProbs:
    zc, zw, z0 = _logits(p, lists)
    lse = logsumexp3(zc, zw, z0, lists)
    return LogProbs(zc - lse[lists.cat_q], zw - lse[lists.w_q], z0 - lse, lists.w_q)


def objective(v: np.ndarray, lists: Lists, l2: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean per-query NLL of the truth's key (aliases summed) plus an L2 penalty, and its gradient."""
    pc, pw, ph = Params.sizes(lists)
    p = Params.unpack(v, pc, pw, ph)
    zc, zw, z0 = _logits(p, lists)
    lse = logsumexp3(zc, zw, z0, lists)
    # The target is a distribution over the truth's items in proportion to their probability (alias posterior).
    zt_c = np.where(lists.cat_y, zc, -np.inf)
    zt_w = np.where(lists.w_y, zw, -np.inf)
    zt0 = np.where(lists.null_y, z0, -np.inf)
    lse_t = logsumexp3(zt_c, zt_w, zt0, lists)
    n = lists.n
    loss = float(np.sum(lse - lse_t)) / n
    # d loss / d z = p - t
    gc = (np.exp(zc - lse[lists.cat_q]) - np.exp(zt_c - lse_t[lists.cat_q])) / n
    gw = (np.exp(zw - lse[lists.w_q]) - np.exp(zt_w - lse_t[lists.w_q])) / n
    g0 = (np.exp(z0 - lse) - np.exp(zt0 - lse_t)) / n
    gw_q = np.bincount(lists.w_q, gw, n)
    grad = np.concatenate([lists.cat_x.T @ gc, lists.w_x.T @ gw, lists.h.T @ gw_q, lists.h.T @ g0,
                           [gw_q.sum(), g0.sum()]])
    loss += 0.5 * float(np.sum(l2 * v * v))
    return loss, grad + l2 * v


def fit(lists: Lists, l2: float, monotone: tuple[int, ...] = (1, -1),
        start: Params | None = None) -> tuple[Params, dict]:
    """L-BFGS-B fit and its convergence record; `monotone` gives the sign each catalogue feature's coefficient is
    bounded to (0: free)."""
    pc, pw, ph = Params.sizes(lists)
    size = pc + pw + 2 * ph + 2
    penalty = np.full(size, l2)
    penalty[-2:] = 0.0  # intercepts
    v0 = start.pack() if start is not None else np.zeros(size)
    if start is None:
        v0[:pc] = [0.1 * s for s in monotone]
    bounds = [(0.0, None) if s > 0 else (None, 0.0) if s < 0 else (None, None) for s in monotone]
    bounds += [(None, None)] * (size - pc)
    res = minimize(objective, v0, args=(lists, penalty), jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 2000, "maxcor": 30, "ftol": 1e-12, "gtol": 1e-7})
    if not res.success and "ABNORMAL" not in str(res.message):
        raise RuntimeError(f"fit did not converge: {res.message}")
    # Projected gradient: a coordinate held at its bound by a gradient pointing outward is stationary.
    pg = res.jac.copy()
    sign = np.zeros(size)
    sign[:pc] = monotone
    pg[(res.x == 0) & (sign * pg > 0)] = 0.0
    info = {"success": bool(res.success), "message": str(res.message), "iterations": int(res.nit),
            "loss": float(res.fun), "grad_inf": float(np.abs(pg).max())}
    return Params.unpack(res.x, pc, pw, ph), info


def query_nll(p: Params, lists: Lists) -> np.ndarray:
    """Per-query NLL of the truth's key under `p` (held-out reads)."""
    lp = log_probs(p, lists)
    return -logsumexp3(np.where(lists.cat_y, lp.cat, -np.inf), np.where(lists.w_y, lp.w, -np.inf),
                       np.where(lists.null_y, lp.null, -np.inf), lists)
