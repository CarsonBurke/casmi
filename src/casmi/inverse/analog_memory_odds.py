"""Fixed source likelihood from independently convergent edit paths."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaincc, gammaln, logsumexp

from casmi.inverse.analog_memory_convergence import NAMES

LAWS = ("poisson", "geometric", "naive", "uncorrected", "remote")


def poisson(t, mu):
    """Integrated relative Poisson likelihood for an additive Exp(1) rate."""
    if np.any(mu <= 0) or np.any(t < 0):
        raise ValueError("nonpositive rate or negative count")
    return 2 * mu + gammaln(t + 1) + np.log(gammaincc(t + 1, 2 * mu)) - (t + 1) * np.log(2.0) - t * np.log(mu)


def geometric(t, mu):
    """Integrate a uniform continuation probability from q to one."""
    if np.any(mu <= 0) or np.any(t < 0):
        raise ValueError("nonpositive mean or negative count")
    log_q = -np.log1p(1 / mu)
    area = -np.expm1((t + 1) * log_q) / (t + 1) + np.expm1((t + 2) * log_q) / (t + 2)
    return np.log(area) + 2 * np.log1p(mu) - t * log_q


def evidence(values):
    def get(key):
        return values[..., NAMES.index(key)].astype(np.float64)

    n = get("parents")
    valid = n > 0
    k = n[valid]
    e = get("effective")[valid]
    weight = get("opportunity")[valid]
    if not (np.all((e >= 1) & (e <= k + 1e-6)) and np.all(weight > 0)):
        raise ValueError("invalid independent support")
    # The harmonic sibling exposure prevents a single high-volume donor
    # from making the half-event regularizer arbitrarily small.
    mu = get("other_multiplicity")[valid] + 0.5 * weight / (k * k)
    remote = 0.5 * (np.sqrt(1 + 8 * get("remote_pair")[valid]) - 1)
    out = np.zeros((len(LAWS), *n.shape))
    out[:, valid] = np.stack(
        [poisson(e - 1, mu), geometric(e - 1, mu), np.log(k), poisson(k - 1, mu), poisson(remote, mu)]
    )
    if not np.isfinite(out).all():
        raise ValueError("undefined excess law")
    return out


def centered(rates, db, active, groups):
    """Shift a proposal relative to the exact source-conditioned formula partition."""
    if (
        rates.shape[1:] != groups.shape
        or len(db) != len(groups)
        or db.shape[1] + active.shape[1] != groups.shape[1]
    ):
        raise ValueError("unaligned source partitions")
    width = db.shape[1]
    keep = np.isfinite(db)
    indexed = np.column_stack((keep, active))
    if np.any(groups[indexed] < 0):
        raise ValueError("unknown formula")
    # Compact only the owner×formula keys seen by an eligible branch.
    row, column = np.nonzero(indexed)
    stride = np.max(groups, initial=0) + 1
    identity = row * stride + groups[row, column]
    keys, local = np.unique(identity, return_inverse=True)
    source = column < width
    code = local[source]
    logits = db[keep]
    count = np.bincount(code, minlength=len(keys))
    if not np.all(count):
        raise ValueError("unanchored generated formula")

    def normalize(z):
        peak = np.full(len(keys), -np.inf)
        np.maximum.at(peak, code, z)
        mass = np.bincount(code, weights=np.exp(z - peak[code]), minlength=len(keys))
        return peak + np.log(mass)

    base = normalize(logits)
    result = np.zeros((len(rates), *active.shape))
    for i, law in enumerate(rates):
        denominator = normalize(logits + law[:, :width][keep]) - base
        result[i, active] = law[:, width:][active] - denominator[local[~source]]
    return result


def preserve(original, updated):
    mass = logsumexp(original, axis=1, keepdims=True)
    after = logsumexp(updated, axis=1, keepdims=True)
    if not np.array_equal(np.isfinite(original), np.isfinite(updated)):
        raise ValueError("source support changed")
    active = np.isfinite(mass)
    return updated + (np.where(active, mass, 0) - np.where(active, after, 0))
