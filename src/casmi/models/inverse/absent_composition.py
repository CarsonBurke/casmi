"""Inventory omission and composition ranking using only surviving source equations."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import chem
from casmi.e2s import isomers
from casmi.inverse import novel_routes as law
from casmi.inverse import observed_acquisition as field

PARTITIONS = 4
SCOPES = PARTITIONS + 1
N_SHIFT = len(law.DELTA)
DEPTH = 128
ARMS = ("mass", "signed", "equations", "both")


@njit(cache=True, inline="always")
def _scatter(x):
    """The catalogue's bijective splitmix64 finalizer on an additive formula signature."""
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True, nogil=True)
def _support(signatures, masks):
    n = len(signatures)
    counts = np.zeros((n, SCOPES), np.uint8)
    keys = np.empty(n, np.uint64)
    for i in range(n):
        keys[i] = _scatter(signatures[i])
        if masks[i, 1] >> np.uint64(N_SHIFT - 64):
            raise ValueError("unknown graph displacement")
        for k in range(N_SHIFT):
            active = (masks[i, k // 64] >> np.uint64(k % 64)) & np.uint64(1)
            if active:
                parent = signatures[i] - law.DELTA_HASH[k]
                bucket = int(_scatter(parent) >> np.uint64(62))
                counts[i, 1 + bucket] += 1
                counts[i, 0] += 1
        if counts[i, 0] == 0:
            raise ValueError("empty equation")
        for j in range(1, SCOPES):
            counts[i, j] = counts[i, 0] - counts[i, j]
    return keys, counts


def buckets(vectors):
    return (isomers.formula_keys(vectors) >> np.uint64(62)).astype(np.int32)


def decode(records, formula):
    code = records["code"]
    if (code < 0).any() or (code // N_SHIFT >= len(formula)).any():
        raise ValueError("invalid equation address")
    k = code % N_SHIFT
    flags = records["masks"][np.arange(len(code)), k // 64]
    if not np.all((flags >> (k % 64).astype(np.uint64)) & np.uint64(1)):
        raise ValueError("inactive address")
    x = formula[code // N_SHIFT].astype(np.int32) + law.DELTA[k]
    if (x < 0).any() or (x[:, 0] < 1).any():
        raise ValueError("invalid elemental composition")
    return x


def support(vectors, masks):
    if masks.shape != (len(vectors), 2) or masks.dtype != np.uint64 or vectors.shape != (len(vectors), 16):
        raise ValueError("unaligned equation masks")
    return _support(law.signature(vectors), np.ascontiguousarray(masks))


def select(x, owners):
    off = np.r_[0, x.counts.cumsum()]
    spans = x.counts[owners]
    i = np.repeat(off[owners + 1] - spans.cumsum(), spans) + np.arange(spans.sum())
    return SimpleNamespace(counts=spans, adduct=x.adduct[i], mz=x.mz[i], values=x.values[i])


def measurement(values, counts, folds, weights):
    """Price a repeated formula identically across all omitted-source scenarios."""
    if values.shape != (int(counts.sum()), field.WIDTH) or folds.shape != counts.shape:
        raise ValueError("unaligned measurement basis")
    where = np.repeat(folds, counts)
    result = np.empty(len(values), np.float64)
    for key in np.unique(folds):
        i = where == key
        result[i] = field.transport(values[i], weights[int(key)])
    return result


def project(x, vocab, formula, counts, folds, weights):
    g = SimpleNamespace(formula=formula, mass=formula @ chem.ELEMENT_MASSES)
    z = field.physical.project(x, vocab, g, counts, np.arange(len(formula)))
    return measurement(z[:, field.COLUMNS], counts, folds, weights)


def rank(keys, mass, correction, number, depth=DEPTH):
    """Rank complete inputs. Store local positions and conditional log normalizers."""
    if (
        depth <= 0
        or keys.shape != mass.shape
        or correction.shape != keys.shape
        or number.shape != (len(keys), SCOPES)
        or not np.isfinite(mass).all()
        or not np.isfinite(correction).all()
        or np.unique(keys).size != len(keys)
    ):
        raise ValueError("invalid or ambiguous target axis")
    width = np.count_nonzero(number, axis=0).astype(np.int32)
    selected = np.full((SCOPES, len(ARMS), depth), -1, np.int32)
    normalizer = np.full((SCOPES, len(ARMS)), -np.inf)
    leaders = np.zeros((SCOPES, len(ARMS)))
    for scope in np.flatnonzero(width):
        j = np.flatnonzero(number[:, scope])
        prior = np.log(number[j, scope].astype(np.float64))
        original = mass[j].astype(np.float64)
        shifted = original + correction[j]
        for arm, y in enumerate((original, shifted, original + prior, shifted + prior)):
            if len(y) > depth:
                edge = np.partition(y, -depth)[-depth]
                positions = np.flatnonzero(y >= edge)
            else:
                positions = np.arange(len(j))
            best = positions[np.lexsort((keys[j[positions]], -y[positions]))[:depth]]
            selected[scope, arm, : len(best)] = j[best]
            top = y[best[0]]
            normalizer[scope, arm] = top + np.log(np.exp(y - top).sum())
            leaders[scope, arm] = np.exp(top - normalizer[scope, arm])
    return width, selected, normalizer, leaders
