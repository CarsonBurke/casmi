"""Train Direct under exhaustive loss of one redundant search nomination.

Each identity remains available from the writer. The retained set therefore
stays fixed even at the search-exclusive cutoff. The pre-cut search is needed
to rebuild midranks and concentration when a deep shared identity disappears.
Only unmodified menus are scored at prediction time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit

from casmi.eval.replay import require
from casmi.metric import MAX_RANK
from scripts.discovery import choice_model

DIRECT = "direct"
NATIVE = "canonical/native"
MASKED = "masked/native"
PLAIN = "masked/direct"
CORRECTED = "corrected/native"
ARMS = (DIRECT, NATIVE, MASKED, PLAIN, CORRECTED)


def omit(full_scores, retained, physical, inverse, origin, j):
    """Delete a candidate from search only. Return the design in original key order."""
    row = retained[j]
    require(origin[j, 4] == 1 and np.isfinite(full_scores[row]), "can only remove shared nominations")
    survivor = np.isfinite(full_scores)
    survivor[row] = False
    s = full_scores[survivor]
    require(len(s) and (s[1:] <= s[:-1]).all(), "expected descending surviving search")
    known = survivor[retained]
    value = full_scores[retained[known]]
    left = np.searchsorted(-s, -value, side="left")
    right = np.searchsorted(-s, -value, side="right")
    fresh = origin.copy()
    fresh[known, 0] = -np.log((left + right + 1) / 2)
    fresh[known, 1] = -np.log1p(s[0] - value)
    fresh[j] = (0, 0, 1, origin[j, 5], 0, 0)
    margin = np.log1p(s[0] - s[min(1, len(s) - 1)])
    mass = np.log(np.exp(s[:MAX_RANK] - s[0]).sum())
    # Recompute every relative physical feature, including the baseline when
    # the omitted identity had the highest measurement. Preserve key evidence.
    phys = physical.copy()
    phys[j] = np.nan
    direct = choice_model.direct(inverse, phys, fresh)
    return np.column_stack((fresh, direct)), np.array([1.0, margin, mass])


@dataclass(frozen=True)
class Views:
    """One view per original owner plus one per shared key, with no outcomes."""

    owner: np.ndarray  # view -> original owner
    removed: np.ndarray  # view -> omitted retained slot, -1 for the factual view
    weight: np.ndarray
    start: np.ndarray
    slots: np.ndarray  # row -> retained slot
    x: np.ndarray
    outside: np.ndarray

    def fit_rows(self, owners):
        views = owners[self.owner]
        widths = np.diff(np.r_[self.start, len(self.slots)])
        valid = np.repeat(views, widths)
        sizes = widths[views]
        return valid, sizes.cumsum() - sizes, self.outside[views], self.weight[views]


def prepare(d, physical, inverse, native):
    """Construct all training designs using only committed pre-outcome observations."""
    owner = d.owner[d.retain]
    n = len(owner)
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    origin = d.x[d.retain, :6]
    require(
        len(start) == len(d.start)
        and physical.shape == (n, 3)
        and inverse.shape == (n, 4)
        and native.shape == (n, 3)
        and np.isfinite(inverse).all()
        and np.isfinite(native).all()
        and (np.isfinite(physical) == np.isfinite(d.base[d.retain])[:, None]).all()
        and (d.retain | ~np.isfinite(d.writer)).all(),
        "incomplete evidence",
    )
    shared = np.flatnonzero(origin[:, 4])
    frequency = np.bincount(owner[shared], minlength=len(start))
    views = np.r_[np.arange(len(start)), owner[shared]]
    removed = np.r_[np.full(len(start), -1), shared]
    weight = np.r_[np.where(frequency, 0.5, 1.0), 0.5 / frequency[owner[shared]]]
    widths = np.diff(np.r_[start, n])[views]
    offsets = widths.cumsum() - widths
    slots = np.arange(widths.sum()) + np.repeat(start[views] - offsets, widths)
    x = np.empty((len(slots), 19))
    x[:n, :6] = origin
    x[:, 16:] = native[slots]
    outside = np.empty((len(views), 3))
    outside[: len(start)] = d.outside
    cursor = len(start)
    for i, (a, b, lo, hi) in enumerate(
        zip(start, np.r_[start[1:], n], d.start, np.r_[d.start[1:], len(d.base)], strict=True)
    ):
        physical_i, inverse_i = physical[a:b], inverse[a:b]
        x[a:b, 6:16] = choice_model.direct(inverse_i, physical_i, origin[a:b])
        retained = np.flatnonzero(d.retain[lo:hi])
        for _ in range(frequency[i]):
            dst = slice(offsets[cursor], offsets[cursor] + widths[cursor])
            x[dst, :16], outside[cursor] = omit(
                d.base[lo:hi], retained, physical_i, inverse_i, origin[a:b], removed[cursor] - a
            )
            cursor += 1
    require(
        cursor == len(views)
        and np.isfinite(x).all()
        and np.isfinite(outside).all()
        and np.allclose(np.bincount(views, weights=weight), 1, rtol=0, atol=1e-14),
        "incomplete training views",
    )
    has_writer = np.logical_or.reduceat(np.isfinite(d.writer[d.retain]), start)
    fallback = np.where(has_writer[owner], np.nan, d.base[d.retain])
    designs = {name: x[:n, :16] if name in (DIRECT, PLAIN) else x[:n] for name in ARMS}
    menu = choice_model.Menu(owner, start, designs, dict.fromkeys(ARMS, d.outside), fallback)
    return menu, Views(views, removed, weight, offsets, slots, x, outside)


def objective(x, outside, start, truth, weight):
    """Owner-weighted joint likelihood over the menu and one outside option."""
    width = x.shape[1]
    owner = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(x)]))
    missing = 1.0 - np.add.reduceat(truth.astype(float), start)
    require(
        truth.dtype == bool
        and truth.shape == owner.shape
        and weight.shape == start.shape
        and np.isfinite(weight).all()
        and (weight > 0).all()
        and (missing >= 0).all(),
        "invalid weighted targets",
    )
    response = np.r_[x[truth].T @ weight[owner[truth]], outside.T @ (weight * missing)]

    def evaluate(beta):
        scores = x @ beta[:width]
        absent = outside @ beta[width:]
        peak = np.maximum(absent, np.maximum.reduceat(scores, start))
        p = np.exp(scores - peak[owner])
        q = np.exp(absent - peak)
        total = np.add.reduceat(p, start) + q
        scale = weight / total
        loss = weight @ (peak + np.log(total)) - response @ beta + 0.5 * (beta @ beta)
        grad = np.r_[x.T @ (p * scale[owner]), outside.T @ (q * scale)] - response + beta
        return loss, grad

    return evaluate


def fit(x, outside, start, truth, weight):
    """Preserve Direct's ridge and monotonicity constraints under augmentation."""
    n = x.shape[1] + outside.shape[1]
    lower = {0: 1e-3, 1: 0.0, 3: 0.0, 5: 0.0}
    result = minimize(
        objective(x, outside, start, truth, weight),
        np.zeros(n),
        jac=True,
        bounds=[(lower.get(i), None) for i in range(n)],
        method="L-BFGS-B",
        options={"ftol": 1e-12},
    )
    require(result.success and np.isfinite(result.x).all(), f"fit failed: {result.message}")
    return result.x


def masses(menu, name, beta):
    """Return writer-only log odds and probability of missing on factual menus."""
    x = menu.x[name]
    scores = x @ beta[: x.shape[1]]
    missing = menu.outside[name] @ beta[x.shape[1] :]
    exclusive = x[:, 2] == 1
    new = np.logaddexp.reduceat(np.where(exclusive, scores, -np.inf), menu.start)
    old = np.logaddexp.reduceat(np.where(exclusive, -np.inf, scores), menu.start)
    return new - np.logaddexp(old, missing), np.exp(missing - np.logaddexp(missing, np.logaddexp(old, new)))


def correct(menu, train, baseline, augmented):
    """Recover clean training incidence with one intercept, without query labels."""
    clean = masses(menu, NATIVE, baseline)[0][train]
    odds = masses(menu, MASKED, augmented)[0][train]
    available = np.isfinite(clean)
    require(np.array_equal(available, np.isfinite(odds)), "price changed support")
    corrected = augmented.copy()
    if available.any():
        target = expit(clean).sum()
        diff = clean[available] - odds[available]
        corrected[2] += brentq(
            lambda shift: expit(odds + shift).sum() - target, diff.min() - 1, diff.max() + 1
        )
    return corrected


def fit_partition(menu, views, train, truth, clean):
    """Fit both treatments, reading targets only for selected original owners."""
    rows, start, outside, weights = views.fit_rows(train)
    x = views.x[rows]
    slots = views.slots[rows]
    require(train[menu.owner[slots]].all(), "non-training target access")
    labels = truth[slots]
    native = fit(x, outside, start, labels, weights)
    direct = fit(np.ascontiguousarray(x[:, :16]), outside, start, labels, weights)
    adjusted = correct(menu, train, clean, native)
    capture = labels & (x[:, 2] == 1)
    return {MASKED: native, PLAIN: direct, CORRECTED: adjusted}, dict(
        views=len(start),
        effective_owners=float(weights.sum()),
        effective_writer_answers=float(weights @ np.logical_or.reduceat(capture, start)),
    )
