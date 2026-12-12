"""Parent contacts and density controls for fixed-width H exchanges.

The six-hop tag is an index. Only exact code equality contributes to the
parent count. The shared-opportunity estimate remains explicitly tag based.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from casmi.inverse.completion_omission import _certificate

WIDTH = 128
NAMES = (
    "parents",
    "skeletons",
    "opportunity",
    "small",
    "same_kind",
    "pairs",
    "distinct_pair",
    "common_pair",
    "remote_pair",
    "pair_mass",
    "effective",
    "other_multiplicity",
    "excess",
    "mean_siblings",
    "mean_degree",
    "mean_common",
    "density_adjusted",
    "routes",
)


@njit(nogil=True, cache=True)
def screen(keys, off, roots, target):
    """Return candidate address triples and shared tag counts per parent pair."""
    n = 0
    for j in roots:
        if j >= 0:
            n += off[j + 1] - off[j] - 1
    tags = np.empty(n, np.uint64)
    address = np.empty(n, np.int32)
    parent = np.empty(n, np.int32)
    m = 0
    for k, j in enumerate(roots):
        if j < 0:
            continue
        origin = off[j]
        for pos in range(origin + 1, off[j + 1]):
            if keys[pos] != keys[origin]:
                tags[m] = keys[pos]
                address[m] = pos
                parent[m] = k
                m += 1
    idx = np.argsort(tags[:m], kind="mergesort")
    shared = np.zeros((len(roots), len(roots)), np.int32)
    active = np.flatnonzero(target >= 0)
    short = keys[target[active]]
    order = np.argsort(short)
    children = active[order]
    short = short[order]
    total = 0
    h = 0
    for row in idx:
        tag = tags[row]
        while h < len(short) and short[h] < tag:
            h += 1
        z = h
        while z < len(short) and short[z] == tag:
            total += 1
            z += 1
    result = np.empty((total, 3), np.int32)
    used = np.empty(len(roots), np.int32)
    h = s = t = 0
    while t < m:
        tag = tags[idx[t]]
        while h < len(short) and short[h] < tag:
            h += 1
        width = 0
        while t < m and tags[idx[t]] == tag:
            pos = idx[t]
            k = parent[pos]
            if not width or used[width - 1] != k:
                shared[k, k] += 1
                for v in range(width):
                    j = used[v]
                    shared[k, j] += 1
                    shared[j, k] += 1
                used[width] = k
                width += 1
            z = h
            while z < len(short) and short[z] == tag:
                result[s, 0] = children[z]
                result[s, 1] = k
                result[s, 2] = address[pos]
                s += 1
                z += 1
            t += 1
    return shared, result


@njit(nogil=True, parallel=True, cache=True)
def extend(aoff, atoms, boff, bonds, features, sid, info, ptr):
    """Create the unseen canonical codes once, independent of receiver."""
    values = np.empty(ptr[-1], np.int32)
    for i in prange(len(sid)):
        code = _certificate(aoff, atoms, boff, bonds, features, sid[i], np.int64(info[i]))
        start = ptr[i]
        if len(code) == ptr[i + 1] - start:
            for j in range(len(code)):
                values[start + j] = code[j]
        else:
            for j in range(start, ptr[i + 1]):
                values[j] = 0
    return values


@njit(cache=True, inline="always")
def _code(ref, old, old_ptr, extra, extra_ptr, unseen, unseen_ptr):
    if ref >= 0:
        return old[old_ptr[ref] : old_ptr[ref + 1]]
    row = -1 - ref
    if row < len(extra_ptr) - 1:
        return extra[extra_ptr[row] : extra_ptr[row + 1]]
    i = row - (len(extra_ptr) - 1)
    return unseen[unseen_ptr[i] : unseen_ptr[i + 1]]


@njit(cache=True, nogil=True)
def matched(pairs, old, old_ptr, extra, extra_ptr, unseen, unseen_ptr):
    answer = np.zeros(len(pairs), np.bool_)
    for k in range(len(pairs)):
        a = _code(pairs[k, 0], old, old_ptr, extra, extra_ptr, unseen, unseen_ptr)
        b = _code(pairs[k, 1], old, old_ptr, extra, extra_ptr, unseen, unseen_ptr)
        if len(a) > 0 and a[0] > 0 and len(a) == len(b):
            answer[k] = np.all(a == b)
    return answer


@njit(cache=True, nogil=True)
def evidence(span, edges, unique, info, skeleton):
    """The target is removed from its own candidate context when it is listed.

    Each supporter contributes one opportunity per distinct sibling tag. A
    pair receives 1/J where J is the number of distinct shared sibling tags.
    A pair with no direct attachment move between its parents is remote.
    """
    size = len(skeleton)
    active = np.zeros((size * 2, size), np.bool_)
    small = np.zeros_like(active)
    same = np.zeros_like(active)
    values = np.zeros((2 * size, len(NAMES)), np.float64)
    for i in range(len(edges)):
        if not unique[i]:
            continue
        b, p, a = edges[i]
        if b == p:
            continue
        active[b, p] = True
        small[b, p] |= (info[a] >> 18) <= 2
        same[b, p] |= bool((info[a] >> 17) & 1)
        values[b, 17] += 1
    degree = np.zeros(size, np.int64)
    total = np.zeros(size, np.int64)
    for p in range(size):
        for j in range(size):
            if j != p:
                degree[p] += active[p, j] or active[j, p]
                total[p] += span[p, j]
    for b in range(2 * size):
        members = np.flatnonzero(active[b])
        k = len(members)
        if not k:
            continue
        row = values[b]
        row[0] = k
        seen = 0
        siblings = 0.0
        nested = 0.0
        for i in range(k):
            p = members[i]
            distinct = True
            for earlier in range(i):
                q = members[earlier]
                if skeleton[p] == skeleton[q]:
                    distinct = False
                shared = span[p, q]
                if shared < 1:
                    raise ValueError("absent shared opportunity")
                row[5] += 1
                row[6] += shared == 1
                row[7] += shared > 1
                row[8] += not (active[p, q] or active[q, p])
                row[9] += 1.0 / shared
                row[15] += shared
            seen += distinct
            opportunities = span[p, p]
            row[2] += 1.0 / opportunities
            row[3] += small[b, p]
            row[4] += same[b, p]
            row[13] += math.log(opportunities)
            siblings += opportunities - 1
            links = degree[p]
            alternatives = total[p] - (k - 1)
            if b < size:
                alternatives -= span[p, b]
                links -= active[p, b] or active[b, p]
            if alternatives < 0 or links < 0:
                raise ValueError("inconsistent deletion controls")
            nested += alternatives
            row[14] += links
        row[1] = seen
        row[10] = 0.5 * (1 + math.sqrt(1 + 8 * row[9]))
        row[11] = nested / max(1, siblings)
        row[12] = math.log(k) - math.log1p(row[11])
        row[13] /= k
        row[14] /= k
        row[15] /= max(1, row[5])
        row[16] = math.log(row[10]) - math.log1p(row[11])
    return values.astype(np.float32), active
