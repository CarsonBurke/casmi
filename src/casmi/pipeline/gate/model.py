from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class Lists:
    cat_x: np.ndarray
    cat_q: np.ndarray
    cat_y: np.ndarray
    w_x: np.ndarray
    w_q: np.ndarray
    w_y: np.ndarray
    h: np.ndarray

    @property
    def n(self) -> int:
        return len(self.h)

    @property
    def null_y(self) -> np.ndarray:
        hit = np.bincount(self.cat_q, self.cat_y, self.n) + np.bincount(self.w_q, self.w_y, self.n)
        return hit == 0

    def subset(self, keep: np.ndarray) -> Lists:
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
        return np.bincount(self.w_q, np.exp(self.w), len(self.null)) + np.exp(self.null)


def _logits(p: Params, lists: Lists) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zc = lists.cat_x @ p.theta_c
    zw = lists.w_x @ p.theta_w + (lists.h @ p.beta_w + p.a_w)[lists.w_q]
    z0 = lists.h @ p.beta_0 + p.a_0
    return zc, zw, z0


def segment_max(values: np.ndarray, q: np.ndarray, n: int) -> np.ndarray:
    starts = np.searchsorted(q, np.arange(n + 1))
    nonempty = starts[:-1] < starts[1:]
    out = np.full(n, -np.inf)
    if nonempty.any():
        out[nonempty] = np.maximum.reduceat(values, starts[:-1][nonempty])
    return out


def logsumexp3(zc: np.ndarray, zw: np.ndarray, z0: np.ndarray, lists: Lists) -> np.ndarray:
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
    pc, pw, ph = Params.sizes(lists)
    p = Params.unpack(v, pc, pw, ph)
    zc, zw, z0 = _logits(p, lists)
    lse = logsumexp3(zc, zw, z0, lists)
    zt_c = np.where(lists.cat_y, zc, -np.inf)
    zt_w = np.where(lists.w_y, zw, -np.inf)
    zt0 = np.where(lists.null_y, z0, -np.inf)
    lse_t = logsumexp3(zt_c, zt_w, zt0, lists)
    n = lists.n
    loss = float(np.sum(lse - lse_t)) / n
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
    pc, pw, ph = Params.sizes(lists)
    size = pc + pw + 2 * ph + 2
    penalty = np.full(size, l2)
    penalty[-2:] = 0.0
    v0 = start.pack() if start is not None else np.zeros(size)
    if start is None:
        v0[:pc] = [0.1 * s for s in monotone]
    bounds = [(0.0, None) if s > 0 else (None, 0.0) if s < 0 else (None, None) for s in monotone]
    bounds += [(None, None)] * (size - pc)
    res = minimize(objective, v0, args=(lists, penalty), jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 2000, "maxcor": 30, "ftol": 1e-12, "gtol": 1e-7})
    if not res.success and "ABNORMAL" not in str(res.message):
        raise RuntimeError(f"fit did not converge: {res.message}")
    pg = res.jac.copy()
    sign = np.zeros(size)
    sign[:pc] = monotone
    pg[(res.x == 0) & (sign * pg > 0)] = 0.0
    info = {"success": bool(res.success), "message": str(res.message), "iterations": int(res.nit),
            "loss": float(res.fun), "grad_inf": float(np.abs(pg).max())}
    return Params.unpack(res.x, pc, pw, ph), info


def query_nll(p: Params, lists: Lists) -> np.ndarray:
    lp = log_probs(p, lists)
    return -logsumexp3(np.where(lists.cat_y, lp.cat, -np.inf), np.where(lists.w_y, lp.w, -np.inf),
                       np.where(lists.null_y, lp.null, -np.inf), lists)
