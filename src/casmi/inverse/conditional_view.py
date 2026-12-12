"""Fixed-support evidence subtraction in conditional structure comparisons."""

from __future__ import annotations

import numpy as np

from casmi.inverse import conditional_native

POLICIES = ("unchanged", "half", "anchor", "exact", "context", "tail", "shapley", "orthogonal")


def _perpendicular(groups, half, full, delta):
    """Remove the owner's local temperature direction under the half posterior.

    A direction's conditional log-odds derivative has its within-formula
    expectation removed. The Fisher metric on those centered derivatives is
    the expectation over the owner's complete posterior. Scaling every
    position of an owner equally therefore leaves the projection unchanged.
    """
    residual = np.zeros_like(delta)
    slope = np.zeros(len(half), np.float64)
    r, c = np.nonzero(groups >= 0)
    if not len(r):
        return residual, slope
    order = np.lexsort((groups[r, c], r))
    r, c = r[order], c[order]
    g = groups[r, c]
    cuts = np.r_[0, np.flatnonzero((r[1:] != r[:-1]) | (g[1:] != g[:-1])) + 1]
    sizes = np.diff(np.r_[cuts, len(g)])
    price = half[r, c]
    level = np.maximum.reduceat(price, cuts)
    conditional = np.exp(price - np.repeat(level, sizes))
    conditional /= np.repeat(np.add.reduceat(conditional, cuts), sizes)
    peak = np.full(len(half), -np.inf)
    np.maximum.at(peak, r, price)
    weight = np.exp(price - peak[r])

    def center(z):
        x = z[r, c]
        # Subtract a reference first, so a constant column has exactly zero variance.
        x = x - np.repeat(x[cuts], sizes)
        return x - np.repeat(np.add.reduceat(conditional * x, cuts), sizes)

    f, d = center(full), center(delta)
    cov = np.bincount(r, weight * f * d, minlength=len(half))
    var = np.bincount(r, weight * f * f, minlength=len(half))
    np.divide(cov, var, out=slope, where=var > 1e-20)
    residual[r, c] = d - slope[r] * f
    return residual, slope


def prices(groups, native, base, physical, views):
    """Apply a single calibrated inverse to the four nested inputs.

    The last argument holds raw anchor, complement and acquisition-only
    responses on the original score scale. Context is included in both
    partial views. Every operation preserves the original composition totals.
    """
    values = np.asarray(views, dtype=np.float64)
    if (
        values.shape != (3, *np.shape(groups))
        or not np.isfinite(values).all()
        or values[:, np.asarray(groups) < 0].any()
    ):
        raise ValueError("unaligned view or nonzero padding")

    def price(term, mode="half"):
        return conditional_native.price(groups, term, base, physical, mode)

    a, b, c = values
    u = np.asarray(native, dtype=np.float64)
    half = price(u)
    orthogonal, slope = _perpendicular(groups, half, u, u - a)
    # Average credit from inserting the retained anchors first and last.
    # The difference form preserves exact equality on identical views.
    shared = a + 0.5 * ((u - a) - (b - c))
    return dict(
        unchanged=price(u, "unchanged"),
        half=half,
        anchor=price(a),
        exact=price(a, conditional_native.Weights(0.0)),
        context=price(c),
        tail=price(b),
        shapley=price(shared),
        orthogonal=price(u - orthogonal),
    ), slope
