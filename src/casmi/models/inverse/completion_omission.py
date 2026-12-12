"""Transport an unobserved listed key to the price scale of generated structures."""

import numpy as np
from numba import njit
from scipy.special import logit

from casmi.structure import certify, pickled

NAMES = (
    "donors",
    "volume",
    "kind",
    "size",
    "mean_size",
    "tiny",
    "two_hop",
    "gain",
    "mean_gain",
    "physical_support",
    "best_physical",
    "native_support",
    "best_prior",
    "native_gap",
    "correction_gap",
    "native_physical_gap",
    "leader_native",
    "leader_physical",
    "concentration",
    "formula_margin",
    "formula_density",
)
PRIORS = (0.005, 446 / 18038, 0.15)


def marginal(low, high):
    """Mean novelty prevalence under a uniform distribution on prior log odds."""
    if not 0 < low < high < 1:
        raise ValueError("invalid prior range")
    a, b = logit([low, high])
    return (np.logaddexp(0.0, b) - np.logaddexp(0.0, a)) / (b - a)


@njit(cache=True, nogil=True)
def _certificate(aoff, atoms, boff, bonds, features, row, move):
    a, b = aoff[row], aoff[row + 1]
    x, y = boff[row], boff[row + 1]
    labels = np.empty(b - a, np.int64)
    for i in range(b - a):
        z = atoms[a + i]
        labels[i] = pickled.ATOMIC_NUMBERS[z[0]] | ((int(z[3]) + 16) << 8) | (int(z[2]) << 13)
    edges = bonds[x:y].astype(np.int64)
    order = features[x:y, 0].astype(np.int64)
    if move:
        j, side, dest = move & 511, (move >> 9) & 1, (move >> 10) & 127
        old = edges[j, side]
        if old == dest or atoms[dest + a, 2] < 1 or order[j] != 1 or features[j + x, 2]:
            raise ValueError("invalid structural witness")
        labels[old] += 8192
        labels[dest] -= 8192
        edges[j, side] = dest
    return certify.certificate(labels, *certify.csr_of(len(labels), edges, order))


@njit(cache=True, nogil=True)
def confirms(aoff, atoms, boff, bonds, features, left, move, right):
    out = np.empty(len(right), np.bool_)
    for i in range(len(right)):
        x = _certificate(aoff, atoms, boff, bonds, features, left[i], int(move[i]))
        y = _certificate(aoff, atoms, boff, bonds, features, right[i], 0)
        out[i] = len(x) > 0 and len(x) == len(y) and np.all(x == y)
    return out


@njit(cache=True, nogil=True)
def signatures(native, prior, post, groups, mask, witness, visible, query, formula, raw, effect, deleted):
    """For a synthetic omission, recompute every reference on surviving keys.

    The four support scores in witness were measured relative to maximum
    donor prices. A deleted key contributed to the original max but never
    supplied a self move. Recenter using remaining donors only.
    """
    y = np.zeros((len(native), visible.shape[1], len(NAMES)), np.float32)
    for row in range(len(native)):
        best_full = -np.inf
        best_prior = -np.inf
        for k in range(native.shape[1]):
            if mask[row, k]:
                best_full = max(best_full, post[row, k])
                best_prior = max(best_prior, prior[row, k])
        for j in range(visible.shape[1]):
            if not visible[row, j]:
                continue
            g = formula[row, j]
            held = deleted[row, j]
            leader = -1
            atom = -1
            peak = -np.inf
            prior_peak = -np.inf
            joint = -np.inf
            n = 0
            for k in range(native.shape[1]):
                if k == held or not mask[row, k]:
                    continue
                peak = max(peak, post[row, k])
                prior_peak = max(prior_peak, prior[row, k])
                if groups[row, k] != g:
                    continue
                n += 1
                if leader < 0 or post[row, k] > post[row, leader]:
                    leader = k
                if atom < 0 or native[row, k] > native[row, atom]:
                    atom = k
                joint = max(joint, native[row, k] + post[row, k] - prior[row, k])
            if leader < 0:
                raise ValueError("offered move without live group support")
            mass = 0.0
            for k in range(native.shape[1]):
                if k != held and mask[row, k] and groups[row, k] == g:
                    mass += np.exp(post[row, k] - post[row, leader])
            h = witness[query[row, j]]
            result = y[row, j]
            result[:9] = h[:9]
            result[9] = h[9] + best_full - peak
            result[10] = h[10] + best_full - peak
            result[11] = h[11] + best_prior - prior_peak
            result[12] = h[12] + best_prior - prior_peak
            result[13] = raw[row, j] - native[row, atom]
            result[14] = effect[row, j] - (post[row, atom] - prior[row, atom])
            result[15] = raw[row, j] + effect[row, j] - joint
            result[16] = raw[row, j] - native[row, leader]
            result[17] = effect[row, j] - (post[row, leader] - prior[row, leader])
            result[18] = -np.log(mass)
            result[19] = post[row, leader] - peak
            result[20] = np.log(n)
    return y
