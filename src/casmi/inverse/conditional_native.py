"""Condition structural preference on the evidence already supplied by the reader.

Use on an already admitted menu only. The native input is raw Structure
energy. The base includes that energy at its original transfer coefficient,
any attribute/graph contribution, formula terms and any post-admission
offset. The absolute input is the additive physical evidence.
"""

from typing import NamedTuple

import numpy as np

# Original full-fit Structure coefficient used by the serving transfer head.
NATIVE = 0.9092803001403809


class Weights(NamedTuple):
    native: float
    attributes: float = 1.0
    physical: float = 1.0


def checked(settings):
    if isinstance(settings, str):
        if settings == "unchanged":
            return Weights(1.0)
        if settings in ("half", "cross"):
            return Weights(0.5)
        raise ValueError("unknown conditional calibration")
    if isinstance(settings, dict):
        if set(settings) != set(Weights._fields):
            raise ValueError("incomplete weights")
        settings = Weights(**settings)
    if not isinstance(settings, Weights) or any(
        isinstance(x, (bool, np.bool_))
        or not isinstance(x, (float, int, np.floating))
        or not np.isfinite(x)
        or x < 0
        for x in settings
    ):
        raise ValueError("expected three finite nonnegative evidence weights")
    return settings


def price(groups, native, base, absolute, settings="unchanged"):
    """Return float64 prices on [owner, slot], with zeros on group -1 padding.

    The conditional intervention preserves the original unnormalized mass of
    every composition. Only the named cross control also changes that mass.
    """
    groups = np.asarray(groups)
    values = tuple(np.asarray(x) for x in (native, base, absolute))
    if (
        groups.ndim != 2
        or groups.dtype.kind != "i"
        or np.any(groups < -1)
        or any(x.shape != groups.shape or x.dtype.kind != "f" or not np.isfinite(x).all() for x in values)
    ):
        raise ValueError("invalid composition or energy axes")
    pad = groups == -1
    if any(x[pad].any() for x in values):
        raise ValueError("padding must be zero")
    w = checked(settings)
    native, base, absolute = (x.astype(np.float64, copy=False) for x in values)
    joint = base + absolute
    if not np.isfinite(joint).all():
        raise ValueError("nonfinite physical price")
    if w == Weights(1.0) or pad.all():
        return joint
    initial = NATIVE * native
    if settings == "cross":
        return joint - 0.5 * initial

    r, c = np.nonzero(~pad)
    perm = np.lexsort((groups[r, c], r))
    r, c = r[perm], c[perm]
    group = groups[r, c]
    starts = np.r_[0, 1 + np.flatnonzero((r[1:] != r[:-1]) | (group[1:] != group[:-1]))]
    lengths = np.diff(np.r_[starts, len(r)])
    original = joint[r, c]
    corrected = original + (w.native - 1) * initial[r, c]
    if w.attributes != 1.0:
        corrected += (w.attributes - 1) * (base[r, c] - initial[r, c])
    if w.physical != 1.0:
        corrected += (w.physical - 1) * absolute[r, c]
    mass = np.logaddexp.reduceat(original, starts)
    corrected -= np.repeat(np.logaddexp.reduceat(corrected, starts) - mass, lengths)
    singles = starts[lengths == 1]
    corrected[singles] = original[singles]
    if not np.allclose(np.logaddexp.reduceat(corrected, starts), mass, rtol=0, atol=1e-10):
        raise ValueError("conditional calibration moved composition mass")
    joint[r, c] = corrected
    return joint
