"""Physical catalogue evidence shared by the fit and blind incidence reporter.

The formula table contains masses and counts only. The product-ion witness is
a necessary elemental constraint on candidate formulas, not a fragment model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numba import config, njit, prange, set_num_threads
from scipy.optimize import minimize
from scipy.special import expit, logit

from casmi.chem import PROTON, parse_adduct
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery.lineage_core import check

ROOT = Path("data/tmp/discovery_natural_incidence_20261211")
ISOMERS = Path("data/e2s/isomers")
INVENTORY = {
    "group_mass": "57b1a95e26b7379ce9723445263d67caa7ec372e78fc775a47134f2162c3e6c8",
    "group_off": "0c2483c4cb15b61a5f3b50ba96d9138a063e10f3f657908773434f8cbef2f6b3",
    "group_formula": "5c7d699c0fce59f4822199d808a610e75eac439edadd096dd9aaaf6aa87a1e9a",
    "strata_group_np": "4b9b9f7299cfc99676ee258844a5d1d7e27553b7bf45a82605253dafa4b5a177",
    "strata_off_np": "ec6071314ae5b27ee0b89df9dfd8375c7770a16a56b6d1b2804cd87dff28aec4",
}
MASS = ("log_mass", "sin_defect", "cos_defect")
SUPPORT = (*MASS, "closest", "formulas", "rows", "np", "top_rows", "broad_formulas", "broad_rows", "broad_np")
FEATURES = (*SUPPORT, "best_explained", "np_explained", "mean_explained", "explained_frag", "explained_loss")
SCOPES = ("outside_gnps", "outside_both", "all")
ARMS = {"constant": 0, "mass": len(MASS), "support": len(SUPPORT), "full": len(FEATURES)}
K = 12


def catalogue():
    def read(name):
        return np.load(checked(ISOMERS / f"{name}.npy", INVENTORY[name]), mmap_mode="r")

    mass, formula, off = map(read, ("group_mass", "group_formula", "group_off"))
    natural = np.zeros(len(mass), np.int32)
    natural[read("strata_group_np")] = np.diff(read("strata_off_np"))
    check(len(mass) == len(off) - 1 == len(formula) == 2925791, "unexpected catalogue")
    return mass, formula, off, natural


@dataclass(frozen=True)
class Physical:
    """Ordered scans and their CSR storage. A corpus scan may be backed by a sparse index."""

    rows: np.ndarray
    pmz: np.ndarray
    adducts: pl.Series
    off: np.ndarray
    mz: np.ndarray
    weight: np.ndarray
    owner_off: np.ndarray


def measured_masses(pmz, adducts):
    check(len(pmz) == len(adducts) and np.isfinite(pmz).all(), "invalid precursor")
    levels = adducts.unique().sort().to_list()
    labels = adducts.cast(pl.Enum(levels)).to_physical().to_numpy()
    shift, sign = np.empty(len(levels)), np.empty(len(levels))
    for i in range(len(levels)):
        ad = parse_adduct(levels[i])
        check(ad is not None and abs(ad.charge) == ad.n_mol == 1, "unknown carrier")
        shift[i], sign[i] = ad.neutral_mass(0), ad.charge
    neutral = pmz + shift[labels]
    check((neutral > 0).all(), "nonpositive neutral mass")
    return neutral, sign[labels]


@njit(cache=True)
def strongest(mz, weight, start, stop, parent):
    """Stable top-k in one pass, with the precursor region removed."""
    where = np.empty(K, np.int64)
    n = 0
    for p in range(start, stop):
        if mz[p] <= 0 or mz[p] >= parent - 2 or weight[p] <= 0:
            continue
        if n == K and weight[p] <= weight[where[K - 1]]:
            continue
        j = min(n, K - 1)
        while j > 0 and weight[p] > weight[where[j - 1]]:
            where[j] = where[j - 1]
            j -= 1
        where[j] = p
        n = min(K, n + 1)
    return where[:n]


# One guard bit per element makes all nine heavy-element comparisons exact
# by a single subtraction, with H stored separately. The binding makes the
# remaining zero-element columns explicit and refuses a wider inventory.
WIDTHS = (7, 7, 7, 6, 6, 6, 6, 5, 4)
GUARDS = np.uint64(sum(1 << (sum(WIDTHS[: j + 1]) + j) for j in range(len(WIDTHS))))


def pack_formulas(vectors):
    check(vectors.ndim == 2 and vectors.shape[1] == 16 and vectors.min() >= 0, "formula shape")
    maximum = vectors.max(axis=0)
    check(maximum[1] < 256 and not maximum[10:].any(), "unrepresentable formula")
    packed = np.zeros(len(vectors), np.uint64)
    shift = 0
    for element, width in zip((0, 2, 3, 4, 5, 6, 7, 8, 9), WIDTHS, strict=True):
        check(maximum[element] < 1 << width, "unrepresentable element")
        packed |= vectors[:, element].astype(np.uint64) << shift
        shift += width + 1
    return packed, vectors[:, 1].astype(np.uint8)


@njit(cache=True, inline="always")
def subset(vectors, parent, lo, hi):
    heavy, hydrogen = vectors
    counts = heavy[parent] | GUARDS
    h = hydrogen[parent]
    for j in range(lo, hi):  # noqa: SIM110 - numba cannot lower generators
        if ((counts - heavy[j]) & GUARDS) == GUARDS and h >= hydrogen[j]:
            return True
    return False


@njit(cache=True)
def ion_windows(mass, parent, sign, mz, weight, peaks):
    windows = np.empty((len(peaks), 4), np.int64)
    for j in range(len(peaks)):
        z = mz[peaks[j]]
        fragment = z - sign * PROTON
        loss = parent - z
        tol = max(0.003, z * 1e-5)
        lt = max(0.005, parent * 1.5e-5)
        windows[j, 0] = np.searchsorted(mass, fragment - tol)
        windows[j, 1] = np.searchsorted(mass, fragment + tol, side="right")
        windows[j, 2] = np.searchsorted(mass, loss - lt)
        windows[j, 3] = np.searchsorted(mass, loss + lt, side="right")
    weights = weight[peaks].astype(np.float64)
    if len(weights):
        weights /= weights.sum()
    return windows, weights


@njit(cache=True)
def scan_features(mass, formula, off, natural, neutral, pmz, sign, mz, weight, peaks):
    sigma = max(neutral * 5e-6, 0.005 / 3)
    near = np.searchsorted(mass, neutral - sigma * 3)
    end = np.searchsorted(mass, neutral + sigma * 3, side="right")
    lo = np.searchsorted(mass, neutral - sigma * 20)
    hi = np.searchsorted(mass, neutral + sigma * 20, side="right")
    windows, weights = ion_windows(mass, pmz, sign, mz, weight, peaks)
    err = 3.0
    groups = structures = np_support = maximum = 0.0
    best = best_np = total = best_frag = best_loss = 0.0
    for f in range(near, end):
        residual = abs(mass[f] - neutral) / sigma
        err = min(err, residual)
        similarity = np.exp(-0.5 * residual * residual)
        rows = similarity * (off[f + 1] - off[f])
        groups += similarity
        structures += rows
        np_support += natural[f] * similarity
        maximum = max(maximum, rows)
        explained = frag = lost = 0.0
        for j in range(len(peaks)):
            supported = subset(formula, f, windows[j, 0], windows[j, 1])
            loss = subset(formula, f, windows[j, 2], windows[j, 3])
            if supported or loss:
                explained += weights[j]
            if supported:
                frag += weights[j]
            if loss:
                lost += weights[j]
        best = max(best, explained)
        best_frag = max(best_frag, frag)
        best_loss = max(best_loss, lost)
        if natural[f]:
            best_np = max(best_np, explained)
        total += rows * explained
    return (
        np.log(neutral),
        np.sin(2 * np.pi * neutral),
        np.cos(2 * np.pi * neutral),
        err,
        np.log1p(groups),
        np.log1p(structures),
        np.log1p(np_support),
        np.log1p(maximum),
        np.log1p(hi - lo),
        np.log1p(off[hi] - off[lo]),
        np.log1p(natural[lo:hi].sum()),
        best,
        best_np,
        total / max(structures, 1e-12),
        best_frag,
        best_loss,
    )


@njit(cache=True, parallel=True)
def owner_means(
    mass, heavy, hydrogen, offsets, natural, rows, neutral, pmz, sign, off, mz, weight, owner_off
):
    X = np.zeros((len(owner_off) - 1, len(FEATURES)))
    for i in prange(len(X)):
        for j in range(owner_off[i], owner_off[i + 1]):
            r = rows[j]
            peaks = strongest(mz, weight, off[r], off[r + 1], pmz[j])
            values = scan_features(
                mass, (heavy, hydrogen), offsets, natural, neutral[j], pmz[j], sign[j], mz, weight, peaks
            )
            for k in range(len(values)):
                X[i, k] += values[k]
        for k in range(len(FEATURES)):
            X[i, k] /= owner_off[i + 1] - owner_off[i]
    return X


def transform(db, data: Physical):
    rows, groups = data.rows, data.owner_off
    check(
        groups[0] == 0
        and groups[-1] == len(rows) == len(data.pmz)
        and (np.diff(groups) > 0).all()
        and len(data.mz) == len(data.weight) == data.off[-1]
        and rows.min() >= 0
        and rows.max() < len(data.off) - 1
        and (data.off[rows + 1] > data.off[rows]).all(),
        "invalid physical projection",
    )
    neutral, sign = measured_masses(data.pmz, data.adducts)
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    mass, formula, off, natural = db
    packed = (mass, *pack_formulas(formula), off, natural)
    X = owner_means(*packed, rows, neutral, data.pmz, sign, data.off, data.mz, data.weight, groups)
    check(np.isfinite(X).all(), "invalid physical features")
    return X


def effects(features, y):
    """Fixed ridge logistic fit, then convert once to raw feature units for blind inference."""
    prevalence = float(y.mean())
    check(0 < prevalence < 1 and len(y) == len(features), "invalid event support")
    width = features.shape[1]
    if not width:
        return {"intercept": float(logit(prevalence)), "coefficient": []}
    mean, std = features.mean(axis=0), features.std(axis=0)
    std[std < 1e-10] = 1.0
    x = np.ascontiguousarray((features - mean) / std)

    def objective(theta):
        a, b = theta[0], theta[1:]
        eta = x @ b + a
        resid = expit(eta) - y
        loss = (np.logaddexp(0, eta) - y * eta).sum() + 5 * (b @ b)
        return loss, np.r_[resid.sum(), x.T @ resid + 10 * b]

    fit = minimize(
        objective,
        np.r_[logit(prevalence), np.zeros(width)],
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-11, "maxiter": 300},
    )
    check(fit.success and np.isfinite(fit.x).all(), "reporter optimization failed")
    slope = fit.x[1:] / std
    return {"intercept": float(fit.x[0] - slope @ mean), "coefficient": slope.tolist()}


def scores(features, models):
    check(features.ndim == 2 and features.shape[1] == len(FEATURES), "bad input width")
    output = {}
    check(set(models) == set(SCOPES), "missing source fit")
    for scope, record in models.items():
        check(set(record["fits"]) == set(ARMS), "incomplete reporter")
        for arm, width in ARMS.items():
            fit = record["fits"][arm]
            beta = np.array(fit["coefficient"], dtype=float)
            check(beta.shape == (width,), "incompatible coefficient")
            values = np.einsum("ij,j->i", features[:, :width], beta) + fit["intercept"]
            check(np.isfinite(values).all(), "invalid prediction")
            output[f"{scope}_{arm}"] = values
    return output
