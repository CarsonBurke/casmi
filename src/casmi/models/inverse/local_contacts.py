"""Exact catalogue contacts for proposals. Digest matches always require certificate equality."""

import numpy as np
from numba import njit

from casmi.inverse import local_transduction as law
from casmi.structure.pickled import ATOMIC_NUMBERS

Z = np.asarray(ATOMIC_NUMBERS, np.int64)


@njit(cache=True, nogil=True)
def graph_code(atom, edges, feats):
    n = len(atom)
    labels = np.empty(n, np.int64)
    for i in range(n):
        labels[i] = Z[atom[i, 0]] | ((atom[i, 3] + 16) << 8) | (atom[i, 2] << 13)
    return law.code(labels, edges.astype(np.int64), feats[:, 0].astype(np.int64))


@njit(cache=True, nogil=True)
def _scan(identities, keys, offsets, order):
    sid = []
    graph = []
    for i, value in enumerate(identities):
        bucket = np.int64(value & np.uint64(len(offsets) - 2))
        for j in range(offsets[bucket], offsets[bucket + 1]):
            if keys[order[j]] == value:
                sid.append(i)
                graph.append(order[j])
                break
    return sid, graph


def contacts(identities, keys, bits=21):
    if not (
        0 < bits < 25
        and keys.dtype == identities.dtype == np.uint64
        and keys.ndim == identities.ndim == 1
        and keys.all()
        and len(keys) == len(np.unique(keys))
    ):
        raise ValueError("expected distinct complete proposal digests")
    bins = 1 << bits
    key = (keys & (bins - 1)).astype(np.int32)
    offsets = np.r_[0, np.cumsum(np.bincount(key, minlength=bins))]
    rows, slots = _scan(identities, keys, offsets, np.argsort(key, kind="stable"))
    return np.asarray(rows, np.int64), np.asarray(slots, np.int64)


@njit(cache=True, nogil=True)
def verify(raw, ptr, slots, ao, atom, bo, edges, state):
    ok = np.zeros(len(slots), np.bool_)
    for i, slot in enumerate(slots):
        atoms = atom[ao[i] : ao[i + 1]]
        bonds = slice(bo[i], bo[i + 1])
        candidate = graph_code(atoms, edges[bonds], state[bonds])
        if len(candidate) == ptr[slot + 1] - ptr[slot]:
            ok[i] = np.all(candidate == raw[ptr[slot] : ptr[slot + 1]])
    return ok


def regions(sids, slots, exclusions, physical, n):
    """Resolve presence independently on each role, before indexing per-owner slots."""
    if not (
        len(exclusions) == len(physical)
        and len(sids) == len(slots)
        and np.all((slots >= 0) & (slots < n))
        and np.all(sids >= 0)
    ):
        raise ValueError("invalid contact slots")
    result = []
    for banned, addresses in zip(exclusions, physical, strict=True):
        keep = np.zeros(n, bool)
        keep[slots[~np.isin(sids, banned)]] = True
        result.append(keep[addresses])
    return np.concatenate(result)


def support(cost, incidence, tier, request, evidence, rank, anchor, site, confidence):
    """Separate the precursor likelihood from edit opportunity and parent provenance."""
    size = len(cost)
    total = np.bincount(request, minlength=len(evidence))
    branch = np.zeros(size)
    field = np.zeros(size)
    source = np.zeros((size, 3), np.int32)
    np.add.at(branch, incidence, 1.0 / total[request])
    active = anchor[request] >= 0
    a = anchor[request][active]
    if len(a):
        normalized = np.divide(
            site[active], confidence[a], out=np.zeros(len(a)), where=confidence[a] > 1e-7
        )
        np.maximum.at(field, incidence[active], normalized)
    np.add.at(source, (incidence, tier), 1)
    precursor = np.full(size, -np.inf)
    smallest = np.full(size, np.inf)
    np.maximum.at(precursor, incidence, evidence[request])
    np.minimum.at(smallest, incidence, evidence[request])
    if not (
        (branch > 0).all()
        and np.isfinite(precursor).all()
        and np.allclose(precursor, smallest, rtol=1e-5, atol=1e-5)
        and np.all((field >= 0) & (field <= 1.0001))
        and np.array_equal(rank >= 0, anchor < 0)
    ):
        raise ValueError("one product has different precursor or source assignments")
    return dict(precursor=precursor, chance=branch, spectral=field, contacts=source)


def scores(cost, evidence, duplicate):
    base = cost.astype(np.float64)
    measured = base + evidence["precursor"]
    orbit = measured + np.log(evidence["chance"])
    score = np.stack([base, measured, orbit])
    score[:, duplicate] = -np.inf
    return score
