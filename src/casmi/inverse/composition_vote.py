"""Condition emitted drawings on physical donor priors, operator and exact site.

All laws differ by a single offset per composition. Each target's conditional
order is shared and only its next unseen item needs to enter the active heap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

LAWS = (
    "mass",
    "signed",
    "equations",
    "both",
    "chemical",
    "signed_chemical",
    "count_chemical",
    "joint",
    "mass_products",
    "both_products",
    "signed_chemical_products",
    "joint_products",
)
PRIOR = ("conditional", "free")
OBJECTS = ("parent", "uniform", "paired")


def adjustment(terms, product):
    if (
        terms.shape != (len(product), 4)
        or product.ndim != 1
        or not np.isfinite(terms).all()
        or not np.isfinite(product).all()
    ):
        raise ValueError("unverified mass components")
    mass, signed, count, chemistry = terms.T
    root = np.column_stack((mass, mass + signed, mass + count, mass + signed + count))
    augmented = np.column_stack((root, root + chemistry[:, None]))
    return np.column_stack((augmented, augmented[:, [0, 3, 5, 7]] + product[:, None]))


@dataclass(slots=True)
class Choice:
    target: np.ndarray
    address: np.ndarray
    value: np.ndarray


@dataclass(slots=True)
class Ledger:
    parent: Choice
    uniform: Choice
    paired: Choice
    normalizer: np.ndarray
    copies: int
    converged: int
    residual: float


def _groups(index):
    p = np.argsort(index, kind="stable")
    offsets = np.flatnonzero(np.r_[True, np.diff(index[p]) != 0])
    return p, offsets


def allocate(target, native, offer, address, logp, widths, n_targets):
    """Allocate choices of a complete owner. `offer` maps each operator to its donor.

    Arguments carry no source/target membership or answer identity. Repeated
    operators and converging donors retain only one physical decision.
    """
    if (
        native.shape != target.shape
        or (target < 0).any()
        or (target >= n_targets).any()
        or not np.isfinite(native).all()
    ):
        raise ValueError("invalid target")
    if (
        len(address) != int(widths.sum())
        or widths.shape != offer.shape
        or (widths < 0).any()
        or np.any(offer < 0)
        or np.any(offer >= len(target))
        or (address < 0).any()
        or not np.isfinite(logp).all()
        or address.shape != logp.shape
    ):
        raise ValueError("invalid operator coverage")
    if not len(address):
        empty = Choice(np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0))
        return Ledger(empty, empty, empty, np.zeros(n_targets), 0, 0, 0.0)
    op = offer[widths > 0]
    starts = np.r_[0, widths[widths > 0].cumsum()[:-1]]
    weights = np.exp(logp.astype(np.float64))
    if not np.allclose(np.add.reduceat(weights, starts), 1.0, atol=1e-5, rtol=0):
        raise ValueError("invalid conditional distribution")
    row = np.repeat(offer, widths)
    multiplicity = np.bincount(op, minlength=len(target))
    active = np.flatnonzero(multiplicity)
    z = np.full(n_targets, -np.inf)
    np.logaddexp.at(z, target[active], native[active])
    z[~np.isfinite(z)] = 0.0
    parent = Choice(target[active], active, native[active] - z[target[active]])
    # First join repeated rules belonging to one source equation.
    code = (row.astype(np.int64) << 32) + address
    a, begin = _groups(code)
    rep = a[begin]
    donor = row[rep]
    cost = parent.value[np.searchsorted(active, donor)]
    uniform = cost - np.log(np.bincount(donor, minlength=len(target))[donor])
    logrule = logp[a].astype(np.float64) - np.log(multiplicity[row[a]])
    paired = cost + np.logaddexp.reduceat(logrule, begin)
    # Then join paths across different exact donors by drawing identity.
    b, first = _groups(address[rep])
    child = address[rep[b[first]]]
    groups = target[donor[b]]
    slot = groups[first]
    if not np.array_equal(np.minimum.reduceat(groups, first), np.maximum.reduceat(groups, first)):
        raise ValueError("one child with incompatible compositions")
    members = np.bincount(slot, minlength=n_targets) > 0
    values = [np.logaddexp.reduceat(v[b], first) for v in (uniform, paired)]
    residual = max(
        float(np.max(np.abs(np.bincount(slot, weights=np.exp(v), minlength=n_targets) - members)))
        for v in values
    )
    if not np.isfinite(residual) or residual > 1e-5:
        raise ValueError("conditional probability leakage")
    return Ledger(
        parent,
        Choice(slot, child, values[0]),
        Choice(slot, child, values[1]),
        z,
        len(address) - len(rep),
        len(rep) - len(child),
        residual,
    )


@njit(cache=True, inline="always")
def _beats(a, b, prices, keys):
    return prices[a] > prices[b] or (prices[a] == prices[b] and keys[a] < keys[b])


@njit(cache=True, inline="always")
def _push(heap, size, i, prices, keys):
    q = heap[i]
    j = 2 * i + 1
    while j < size:
        if j + 1 < size and _beats(heap[j + 1], heap[j], prices, keys):
            j += 1
        r = heap[j]
        if not _beats(r, q, prices, keys):
            break
        heap[i] = r
        i = j
        j = i * 2 + 1
    heap[i] = q


@njit(cache=True, nogil=True)
def _merge(entries, identity, values, tie, offsets, adjust, depth):
    n = len(offsets) - 1
    heap = np.empty(n, np.int32)
    p = np.empty(n, np.float64)
    key = np.empty(n, np.uint64)
    out = np.full((adjust.shape[1], depth), -1, np.int32)
    for k in range(adjust.shape[1]):
        ptr = offsets[:-1].copy()
        size = 0
        for i in range(n):
            if ptr[i] >= offsets[i + 1]:
                continue
            j = entries[ptr[i]]
            p[i] = values[j] + adjust[i, k]
            key[i] = tie[j]
            heap[size] = i
            size += 1
        for i in range(size // 2 - 1, -1, -1):
            _push(heap, size, i, p, key)
        for level in range(depth):
            if not size:
                break
            i = heap[0]
            out[k, level] = identity[entries[ptr[i]]]
            ptr[i] += 1
            if ptr[i] >= offsets[i + 1]:
                size -= 1
                heap[0] = heap[size]
            else:
                j = entries[ptr[i]]
                p[i] = values[j] + adjust[i, k]
                key[i] = tie[j]
            if size:
                _push(heap, size, 0, p, key)
    return out


def rank(choice, tie, adjust, normalizer, *, depth=128, within=8, verify=False):
    """Return policy × law × rank ordered choices and within-target leaders."""
    n, k = adjust.shape
    if (
        tie.shape != choice.address.shape
        or choice.address.shape != choice.target.shape
        or choice.value.shape != choice.target.shape
        or normalizer.shape != (n,)
        or depth <= 0
        or np.any(choice.target < 0)
        or np.any(choice.target >= n)
        or np.any(choice.address < 0)
        or np.any(choice.address > np.iinfo(np.int32).max)
        or not np.isfinite(choice.value).all()
        or not np.isfinite(adjust).all()
        or not np.isfinite(normalizer).all()
    ):
        raise ValueError("invalid target axes")
    # Scalar offsets leave each target's order invariant. Use exact float64
    # scores first and a stable physical-key order for equal scores.
    log = np.asarray(choice.value, np.float64)
    keys = np.asarray(tie, np.uint64)
    addresses = np.asarray(choice.address, np.int32)
    p = np.lexsort((keys, -log, choice.target))
    off = np.r_[0, np.bincount(choice.target, minlength=n).cumsum()]
    added = np.column_stack((adjust, adjust + normalizer[:, None]))
    # Addition can collapse sub-ULP differences. Preserve the conditional
    # price as secondary order, then use the independent physical key.
    priority = np.empty(len(p), np.uint64)
    priority[np.lexsort((keys, -log))] = np.arange(len(p))
    out = _merge(p, addresses, log, priority, off, added, depth)
    if verify:
        for i, shift in enumerate(added.T):
            full = log + shift[choice.target]
            check = np.lexsort((keys, -log, -full))[:depth]
            if not np.array_equal(out[i, : len(check)], addresses[check]) or np.any(
                out[i, len(check) :] != -1
            ):
                raise ValueError("priority merge differs from exhaustive order")
    ids = off[:-1, None] + np.arange(within)
    ok = ids < off[1:, None]
    top = np.full(ids.shape, -1, np.int32)
    top[ok] = addresses[p[ids[ok]]]
    return out.reshape(2, k, depth), top
