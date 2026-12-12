"""Optional likelihood update with fixed probability for each candidate origin.

A start offset per owner indexes a flat array of distinct candidates. Origins are
nonnegative integer categories fixed before scoring. Pass only training owners to
fit(). Their base logits must not depend on the receiving fold. For example, use
one independent frozen base scorer, or inner out-of-fold scores within each outer
training partition. Apply the fitted correction to the receiving rows separately.

Only NumPy is needed for inference. A fixed outside option remains untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Tilt:
    """Portable coefficients. Only origins with supervised contrasts are recorded.

    Round-trip via dataclasses.asdict, JSON and Tilt(**decoded). Keep evidence
    columns in the same order on both sides. Do not pass an owner ID as an origin.
    """

    shared: tuple[float, ...]
    origins: tuple[int, ...]
    deviations: tuple[tuple[float, ...], ...]
    comparisons: tuple[int, ...]

    def __post_init__(self):
        _check(
            len(self.shared)
            and len(self.origins) == len(self.deviations) == len(self.comparisons)
            and all(type(o) is int and 0 <= o <= np.iinfo(np.int64).max for o in self.origins)
            and list(self.origins) == sorted(set(self.origins))
            and all(type(n) is int and n > 0 for n in self.comparisons),
            "invalid fitted origins",
        )
        w = np.asarray([self.shared, *self.deviations])
        _check(
            w.shape == (len(self.origins) + 1, len(self.shared))
            and w.dtype.kind in "fiu"
            and np.isfinite(w).all()
            and (len(self.origins) or not w.any()),
            "invalid tilt coefficients",
        )
        object.__setattr__(self, "origins", tuple(self.origins))
        object.__setattr__(self, "comparisons", tuple(self.comparisons))
        object.__setattr__(self, "shared", tuple(map(float, self.shared)))
        object.__setattr__(self, "deviations", tuple(tuple(map(float, row)) for row in self.deviations))


def _inputs(start, origin, logits, evidence, available):
    start, origin, logits, x = map(np.asarray, (start, origin, logits, evidence))
    _check(
        logits.ndim == 1
        and logits.dtype.kind in "fiu"
        and np.isfinite(logits).all()
        and origin.shape == logits.shape
        and origin.dtype.kind in "biu"
        and (origin >= 0).all()
        and (origin <= np.iinfo(np.int64).max).all()
        and x.ndim == 2
        and x.dtype.kind in "fiu"
        and len(x) == len(logits)
        and x.shape[1] > 0,
        "invalid slot data",
    )
    _check(
        start.ndim == 1
        and start.dtype.kind in "iu"
        and (
            (not len(start) and not len(logits))
            or (len(start) and start[0] == 0 and start[-1] < len(logits) and (start[1:] > start[:-1]).all())
        ),
        "invalid owner offsets",
    )
    valid = np.ones(len(logits), bool) if available is None else np.asarray(available)
    _check(
        valid.shape == logits.shape and valid.dtype == bool and np.isfinite(x[valid]).all(),
        "invalid evidence support",
    )
    return (
        start.astype(np.int64, copy=False),
        origin.astype(np.int64, copy=False),
        logits.astype(float, copy=False),
        x.astype(float, copy=False),
        valid,
    )


@dataclass(frozen=True)
class _Groups:
    """Origin-major ordering permits a single reduction for each origin's gradient."""

    index: np.ndarray
    start: np.ndarray
    row: np.ndarray
    origin: np.ndarray
    base: np.ndarray
    x: np.ndarray


def _index(start, n):
    return np.repeat(np.arange(len(start)), np.diff(np.r_[start, n]))


def _groups(start, origin, logits, evidence, valid):
    """Index only available slots, with stable order inside an owner and origin."""
    owner = _index(start, len(logits))
    ix = np.flatnonzero(valid)
    ix = ix[np.lexsort((owner[ix], origin[ix]))]
    boundary = (owner[ix[1:]] != owner[ix[:-1]]) | (origin[ix[1:]] != origin[ix[:-1]])
    first = np.flatnonzero(np.r_[True, boundary]) if len(ix) else np.empty(0, int)
    row = _index(first, len(ix))
    # Center within each group before multiplication. Offsets cannot act as
    # information about frequency, even when the raw evidence has a large mean.
    x = evidence[ix] - evidence[ix[first[row]]]
    base = logits[ix]
    if len(ix):
        base -= np.maximum.reduceat(base, first)[row]
    _check(np.isfinite(x).all() and np.isfinite(base).all(), "unrepresentable contrast")
    return _Groups(ix, first, row, origin[ix[first]], base, x)


def _boundaries(origins):
    return np.flatnonzero(np.r_[True, origins[1:] != origins[:-1]])


def _normalized(logits, start, row):
    centered = logits - np.maximum.reduceat(logits, start)[row]
    return centered - np.log(np.add.reduceat(np.exp(centered), start))[row]


def apply(model, start, origin, logits, evidence, available=None, *, unseen="identity"):
    """Return full-slate logits. Unsupported candidates stay exactly at base.

    The default also keeps unseen origins fixed. Pass unseen="shared" explicitly
    to transfer the pooled slope to an origin with no training comparisons.
    model=None disables the update. No training labels or fold information enter.
    """
    start, origin, logits, evidence, valid = _inputs(start, origin, logits, evidence, available)
    _check(unseen in ("identity", "shared"), "invalid unsupported-origin policy")
    out = logits.copy()
    if model is None:
        return out
    _check(isinstance(model, Tilt) and len(model.shared) == evidence.shape[1], "incompatible model width")
    if not valid.any() or not model.origins:
        return out
    g = _groups(start, origin, logits, evidence, valid)
    delta = np.zeros(len(g.index))
    shared = np.asarray(model.shared)
    offsets = dict(zip(model.origins, model.deviations, strict=True))
    first = _boundaries(g.origin)
    for j, a, b in zip(first, g.start[first], np.r_[g.start[first[1:]], len(delta)], strict=True):
        code = g.origin[j]
        if code in offsets or unseen == "shared":
            delta[a:b] = g.x[a:b] @ (shared + offsets.get(code, 0.0))
    _check(np.isfinite(delta).all(), "invalid tilt")
    # Leave entire constant, singleton and untargeted segments bit-for-bit
    # unchanged. Compute both log-partitions in a common numerical frame.
    changed = np.logical_or.reduceat(delta != 0, g.start)[g.row]
    if changed.any():
        old = logits[g.index]
        log_mass = np.maximum.reduceat(old, g.start) + np.log(np.add.reduceat(np.exp(g.base), g.start))
        updated = log_mass[g.row] + _normalized(g.base + delta, g.start, g.row)
        _check(np.isfinite(updated).all(), "unrepresentable tilt")
        out[g.index[changed]] = updated[changed]
    return out


@dataclass(frozen=True)
class _Objective:
    x: np.ndarray
    base: np.ndarray
    start: np.ndarray
    row: np.ndarray
    answer: np.ndarray
    block_start: np.ndarray
    block: np.ndarray
    penalty: np.ndarray

    def __call__(self, flat):
        coef = flat.reshape(len(self.penalty), -1)
        slopes = coef[0] + coef[1:]
        logits = self.base + np.einsum("ij,ij->i", self.x, slopes[self.block])
        logp = _normalized(logits, self.start, self.row)
        weighted = coef * self.penalty[:, None]
        loss = -logp[self.answer].sum() + 0.5 * (coef * weighted).sum()
        residual = np.exp(logp)
        residual[self.answer] -= 1
        local = np.add.reduceat(self.x * residual[:, None], self.block_start, axis=0)
        grad = np.vstack((local.sum(axis=0), local)) + weighted
        return float(loss), grad.ravel()


def _objective(g, truth, shared_penalty, deviation_penalty):
    """Remove only groups which contribute a constant to the conditional loss."""
    if not len(g.index):
        return None
    y = truth[g.index]
    chosen = np.logical_or.reduceat(y, g.start)
    informative = np.logical_or.reduceat((g.x != 0).any(axis=1), g.start)
    keep = chosen & informative
    if not keep.any():
        return None
    use = keep[g.row]
    count = np.diff(np.r_[g.start, len(g.index)])[keep]
    start = count.cumsum() - count
    origins = g.origin[keep]
    first = _boundaries(origins)
    blocks = start[first]
    codes = origins[first]
    comparisons = np.diff(np.r_[first, len(origins)])
    obj = _Objective(
        g.x[use],
        g.base[use],
        start,
        np.repeat(np.arange(len(start)), count),
        y[use],
        blocks,
        _index(blocks, int(count.sum())),
        np.r_[shared_penalty, np.full(len(codes), deviation_penalty)],
    )
    return obj, codes, comparisons


def fit(
    start,
    origin,
    logits,
    evidence,
    truth,
    available=None,
    *,
    shared_penalty=1.0,
    deviation_penalty=4.0,
):
    """Fit conditional log likelihood, pooling origins with Gaussian shrinkage.

    truth is a Boolean per distinct candidate. Zero or one can be true per owner.
    Entirely absent answers and unavailable truth slots make no contribution.
    The optimizer teaches no preference to groups lacking a supervised contrast.
    """
    start, origin, logits, evidence, valid = _inputs(start, origin, logits, evidence, available)
    y = np.asarray(truth)
    _check(
        y.shape == logits.shape
        and y.dtype == bool
        and (not len(start) or (np.add.reduceat(y.astype(int), start) <= 1).all()),
        "need zero or one answer per owner",
    )
    _check(
        np.isfinite([shared_penalty, deviation_penalty]).all()
        and shared_penalty > 0
        and deviation_penalty > 0,
        "invalid shrinkage",
    )
    p = evidence.shape[1]
    data = _objective(_groups(start, origin, logits, evidence, valid), y, shared_penalty, deviation_penalty)
    if data is None:
        return Tilt((0.0,) * p, (), (), ())
    from scipy.optimize import minimize

    obj, codes, counts = data
    result = minimize(
        obj,
        np.zeros((len(codes) + 1) * p),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-9},
    )
    _check(
        result.success and np.isfinite(result.fun) and np.isfinite(result.x).all(),
        f"fit failed: {result.message}",
    )
    coef = result.x.reshape(-1, p)
    return Tilt(tuple(coef[0]), tuple(codes.tolist()), tuple(map(tuple, coef[1:])), tuple(counts.tolist()))


def density_inputs(design, arm):
    """Project a prepared density_grade.Design onto disjoint nomination origins.

    Return origin, evidence and availability. Origin 0 is search only, 1 shared
    and 2 writer only. This split describes nominations, not database membership.
    Ignore the fixed Direct and missing columns in the augmented design. Do not
    update owners on which the original scorer was replaced by its fallback.
    """
    menu = design.menu
    direct = menu.x["direct"]
    augmented = menu.x[arm]
    valid = np.asarray(design.valid)
    n = len(menu.owner)
    _check(
        direct.shape == (n, 16)
        and augmented.ndim == 2
        and augmented.shape[0] == n
        and augmented.shape[1] > 17
        and np.array_equal(augmented[:, :16], direct)
        and valid.dtype == bool
        and valid.shape == (n,)
        and np.array_equal(augmented[:, 16], 0.5 * ~valid)
        and np.isin(direct[:, [2, 4]], [0, 1]).all()
        and (direct[:, 2] + direct[:, 4] <= 1).all()
        and menu.fallback.shape == (n,)
        and not np.isinf(menu.fallback).any(),
        "invalid density design",
    )
    code = (2 * direct[:, 2] + direct[:, 4]).astype(np.int64)
    return code, augmented[:, 17:], valid & np.isnan(menu.fallback)
