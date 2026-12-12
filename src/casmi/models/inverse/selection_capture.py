"""Infer relative registry omissions in each composition from list overlap."""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.e2s.isomers import COCONUT, LOTUS, PUBCHEM

SOURCE_ARMS = ("capture", "omitted", "natural")
ARMS = ("base", *SOURCE_ARMS, "extra", "density", "aggregate", "replace", "extra_capture", "density_capture")


@njit(cache=True, nogil=True)
def _omissions(off, reps, flags, denied):
    out = np.zeros((len(reps), 3), np.int32)
    pos = 0
    for group in range(len(reps)):
        for j in range(off[group], off[group] + reps[group]):
            while pos < len(denied) and denied[pos] < j:
                pos += 1
            if pos < len(denied) and denied[pos] == j:
                continue
            code = flags[j]
            if code & PUBCHEM:
                continue
            a = code & COCONUT != 0
            b = code & LOTUS != 0
            if a or b:
                out[group, int(a) + 2 * int(b) - 1] += 1
    return out


def omissions(off, reps, flags, denied):
    """Apply the same global withdrawal to every formula before computing overlap."""
    if not (
        off.ndim == reps.ndim == flags.ndim == denied.ndim == 1
        and len(off) == len(reps) + 1
        and off[0] == 0
        and off[-1] == len(flags)
        and all(v.dtype.kind == "i" for v in (off, reps, denied))
        and (reps > 0).all()
        and (reps <= np.diff(off)).all()
        and (denied >= 0).all()
        and (denied < len(flags)).all()
        and (np.diff(denied) > 0).all()
        and flags.dtype == np.uint8
    ):
        raise ValueError("invalid registration exposure")
    return _omissions(off, reps, flags, denied)


def coincidence(counts):
    """One pooled overlap regularizes singleton products across visible compositions."""
    if not (counts.ndim == 2 and counts.shape[1] == 3 and counts.dtype.kind == "i" and (counts >= 0).all()):
        raise ValueError("invalid capture counts")
    a, b, both = counts.astype(np.float64).T
    common = both.sum()
    if common == 0:
        raise ValueError("no overlapping population")
    hidden = (a * b + a * (b.sum() / common) + b * (a.sum() / common)) / (both + 1)
    if not hidden.sum() > 0:
        raise ValueError("no population disagreement")
    return hidden


def relative(est, total, log_q):
    if not (
        np.isfinite(log_q).all()
        and np.isfinite(est).all()
        and (est >= 0).all()
        and (est <= total).all()
        and np.isfinite(total)
        and total > 0
        and est.shape == log_q.shape
    ):
        raise ValueError("invalid registration odds")
    return np.log1p((est / total) * np.exp(-log_q)) - np.log(2.0)


def apply(group, old, totals, counts, hidden):
    """Correct the old extra count once. Written keys retain their search probability."""
    z = old["base"]
    if not (
        group.shape == z.shape
        and z.ndim == 2
        and z.shape[1] == 256
        and group.dtype.kind == "i"
        and totals.shape == (3,)
        and (totals > 0).all()
        and counts.shape == (len(hidden), 3)
        and all(v.shape == z.shape and np.array_equal(np.isfinite(v), np.isfinite(z)) for v in old.values())
    ):
        raise ValueError("inconsistent public source controls")
    live = np.isfinite(z)
    if not ((group[live] >= 0).all() and (group[live] < len(counts)).all() and np.isneginf(z[~live]).all()):
        raise ValueError("invalid composition addresses")
    target = live.copy()
    target[:, :128] = False
    key = group[target]
    log_q = old["tilt"][target] - z[target] - np.log(3.0 * totals[0])
    n_np = np.rint(np.expm1(old["natural"][target] - z[target]))
    supply = (
        (hidden[key], hidden.sum()),
        (counts[key].sum(1), counts.sum()),
        (n_np, totals[2]),
    )
    out = dict(base=z)
    for arm, (value, total) in zip(SOURCE_ARMS, supply, strict=True):
        y = z.copy()
        y[target] += relative(value, total, log_q)
        out[arm] = y
    out["extra"] = old["tilt"]
    size = old["size"][live] - z[live]
    for arm, key in (("density", "tilt"), ("aggregate", "formula"), ("replace", "replace")):
        y = old[key].copy()
        y[live] -= size
        out[arm] = y
    for parent in ("extra", "density"):
        y = out[parent].copy()
        y[target] += out["capture"][target] - z[target]
        out[parent + "_capture"] = y
    return out
