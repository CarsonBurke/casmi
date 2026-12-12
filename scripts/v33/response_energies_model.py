"""Score a single owner's dose series against two graphs, with no comparative spectrum.

The columns are signed differences. Swapping x and y negates every feature.
Scans within each series must share library, domain, adduct and charge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from casmi.eval.replay import require
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from scripts.v33 import physical_correction as pc

# A low-dimensional interaction keeps dose calibration separate from linked ions.
BASIS = (
    "raw",
    "obs",
    "unmatched",
    "evidence.unique.posterior_w",
    "evidence.shared.ll_w",
    "evidence.shared.cuts_w",
    "conditional.unique.under_w",
    "conditional.shared.absolute_w",
    "conditional.shared.centered_abs",
    "conditional.shared.cos_sqrt",
)


@njit(cache=True)
def _nearest(mz, start, stop, value):
    """Return the earliest nearest position. The caller excludes empty ranges."""
    lo, hi = start, stop
    while lo < hi:
        mid = (lo + hi) // 2
        if mz[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    if lo == stop or (lo > start and value - mz[lo - 1] <= mz[lo] - value):
        lo -= 1
        while lo > start and mz[lo - 1] == mz[lo]:
            lo -= 1
    return lo


@njit(cache=True)
def links(mz, off, series, energy):
    """Mutual nearest peaks of adjacent energies and endpoints, with stable duplicate ties."""
    found = np.empty((2 * len(mz), 3), np.int64)
    count = 0
    for k in range(len(series) - 1):
        a, b = series[k], series[k + 1]
        for i in range(a, b - 1):
            # Long-range endpoint in addition to each adjacent interval.
            for step in range(2 if i == a and b - a > 2 else 1):
                j = i + 1 if step == 0 else b - 1
                if energy[i] >= energy[j] or off[j] == off[j + 1]:
                    continue
                for li in range(off[i], off[i + 1]):
                    rj = _nearest(mz, off[j], off[j + 1], mz[li])
                    tol = max(MATCH_ABS, MATCH_PPM * 1e-6 * min(mz[li], mz[rj]))
                    if abs(mz[li] - mz[rj]) <= tol and _nearest(mz, off[i], off[i + 1], mz[rj]) == li:
                        found[count, 0] = k
                        found[count, 1] = li
                        found[count, 2] = rj
                        count += 1
    return found[:count]


def trajectory(obs, mz, off, series, energy):
    """Compare predicted intensity response to observed changes on recurring ions."""
    group, left, right = links(mz, off, series, energy).T
    n = len(series) - 1

    def total(v):
        return np.bincount(group, weights=v, minlength=n)

    # Use only predictions available on both measurements of this owner.
    # Non-detection can mean top-k censoring and cannot be a zero-intensity target.
    a, b = obs[left].astype(float), obs[right].astype(float)
    w0, w1 = a[:, :, 7].mean(1), b[:, :, 7].mean(1)
    live = (w0 > 0) & (w1 > 0)
    available = (a[:, :, 0] > 0) & (b[:, :, 0] > 0) & (a[:, :, 6] == 0) & (b[:, :, 6] == 0)
    available &= live[:, None]
    common = available.all(1)
    intensity = np.sqrt(w0 * w1)
    delta = np.log(w1.clip(min=1e-10)) - np.log(w0.clip(min=1e-10))
    pred = b[:, :, 5] - a[:, :, 5]
    error = delta[:, None] - pred
    posterior = np.minimum(a[:, :, 1], b[:, :, 1])
    support = common * posterior.min(1) * np.sqrt(intensity)
    # A change in normalization offsets all ratios of one measurement pair.
    scan = np.repeat(np.arange(len(off) - 1), np.diff(off))
    edges = scan[left] * len(off) + scan[right]
    _, edge = np.unique(edges, return_inverse=True)
    center = np.bincount(edge, weights=support * error.mean(1).clip(-6, 6)) / (
        0.1 + np.bincount(edge, weights=support)
    )
    centered = error - center[edge, None]
    values = {
        "persistent": available,
        "posterior": posterior * available,
        "cuts": (b[:, :, 12] - a[:, :, 12]) * available,
        "change": pred.clip(-6, 6) * common[:, None],
        "agreement": np.tanh(delta[:, None]) * np.tanh(pred) * common[:, None],
        "error": np.abs(error).clip(max=6) * common[:, None],
        "centered": np.abs(centered).clip(max=6) * common[:, None],
        "certain": np.abs(centered).clip(max=6) * posterior * common[:, None],
        "slope": np.tanh(centered * 0.5) * common[:, None],
        "over": np.maximum(-centered - 1, 0).clip(max=6) * common[:, None],
        "under": np.maximum(centered - 1, 0).clip(max=6) * common[:, None],
        "loss": (a[:, :, 1] - b[:, :, 1]) * available,
    }
    out = {}
    for prefix, weight in (("link", live), ("prominent", intensity)):
        normal = np.sqrt(total(weight * weight)).clip(min=1e-12)
        for name, v in values.items():
            diff = v[:, 0].astype(float) - v[:, 1].astype(float)
            out[f"{prefix}.{name}"] = total(weight * diff) / normal
    return out


@dataclass(frozen=True)
class Evidence:
    names: tuple[str, ...]
    scans: np.ndarray
    grouped: np.ndarray
    dose_width: int


def features(obs, g, off, mz, ce, series):
    """A serving adapter for ragged score groups, including singletons and stepped doses."""
    n = len(g)
    require(
        n > 0
        and series.ndim == 1
        and series.dtype.kind == "i"
        and series[0] == 0
        and series[-1] == n
        and (np.diff(series) > 0).all()
        and mz.shape == (len(obs),)
        and np.isfinite(mz).all()
        and ce.shape == (n, 6)
        and np.isfinite(ce).all()
        and (ce >= 0).all(),
        "invalid series, peaks or dose",
    )
    names, scans, _ = pc.features(obs, g, off)
    keep = pc.arm_indices(names, "conditional")
    scans = np.ascontiguousarray(scans[:, keep])
    names = tuple(k for k, ok in zip(names, keep, strict=True) if ok)
    m = np.flatnonzero(mz[1:] < mz[:-1]) + 1
    require(np.isin(m, off).all(), "unordered ion masses")
    counts = np.diff(series)
    owner = np.repeat(np.arange(len(counts)), counts)

    def mean(x):
        return np.add.reduceat(x, series[:-1], axis=0) / counts[:, None]

    # Mean energy orders the shots. The nonlinear basis sees every nonzero step.
    valid = ce > 0
    levels = valid.sum(1).clip(min=1)
    energy = ce.astype(float).sum(1) / levels
    require(((np.diff(energy) >= 0) | (np.diff(owner) != 0)).all(), "sort series by energy")
    pooled = mean(scans)
    steps = np.log1p(ce.astype(float)) - np.log(31)
    center = (steps * valid).sum(1) / levels
    spread = np.sqrt((((steps - center[:, None]) ** 2) * valid).sum(1) / levels)
    contrast = center - mean(center[:, None])[owner, 0]
    basis = scans[:, [names.index(k) for k in BASIS]]
    dose = {
        "dose": center,
        "within": contrast,
        "spread": spread,
        "distance": abs(contrast),
    }
    d = np.column_stack([mean(basis * v[:, None]) for v in dose.values()])
    names += tuple(f"{tag}.{key}" for tag in dose for key in BASIS)
    paths = trajectory(obs, mz, off, series, energy)
    grouped = np.column_stack((pooled, d, *paths.values()))
    require(np.isfinite(grouped).all(), "invalid trajectory")
    return Evidence(names + tuple(paths), scans, grouped, len(names))


def calibrate(names, x, labels, weight):
    """The signed conditional objective, evaluated only on the columns of one arm."""
    from scipy.optimize import minimize
    from scipy.special import expit

    require(
        x.shape == (len(labels), len(names))
        and (abs(labels) == 1).all()
        and weight.shape == labels.shape
        and (weight > 0).all()
        and names[0] == "raw"
        and np.isfinite(x).all(),
        "invalid calibration",
    )
    rms = np.sqrt(np.mean(x * x, axis=0))
    scale = np.where(rms > 1e-8, rms, 1.0)
    z = np.ascontiguousarray((x / scale).clip(-8, 8) * labels[:, None])
    margin = x[:, 0] * labels

    def objective(beta):
        error = -(margin + z @ beta)
        loss = weight @ np.logaddexp(0, error) + 0.5 * pc.RIDGE * (beta @ beta)
        return float(loss), pc.RIDGE * beta - z.T @ (weight * expit(error))

    result = minimize(
        objective,
        np.zeros(len(names)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-5, "maxcor": 30},
    )
    require(result.success and np.isfinite(result.x).all(), f"calibration failed: {result.message}")
    return dict(
        names=list(names),
        scale=scale.tolist(),
        beta=result.x.tolist(),
        iterations=int(result.nit),
        loss=float(result.fun),
        ridge=pc.RIDGE,
    )


def predict(model, names, x):
    """Raw score plus a learned correction. No fit moments come from serving data."""
    width = len(model["names"])
    require(list(names[:width]) == model["names"] and x.shape[1] >= width, "wrong model columns")
    z = (x[:, :width] / np.asarray(model["scale"])).clip(-8, 8)
    scores = x[:, 0] + z @ np.asarray(model["beta"])
    require(np.isfinite(scores).all(), "nonfinite prediction")
    return scores


def score(model, obs, g, off, mz, ce, series):
    """T4-compatible serving readout from the existing per-scan Forward outputs."""
    x = features(obs, g, off, mz, ce, series)
    return predict(model, x.names, x.grouped)
