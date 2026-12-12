"""Exact source-disjoint joins, with search memory proportional to the retained prefix."""

from __future__ import annotations

import heapq

import numpy as np
from numba import njit

from casmi.inverse import completion_search

BASE = 1 << 24


@njit(cache=True)
def _hash(rows):
    # Additive so h(F-A) = h(F)-h(A), even when the coefficient overflows.
    out = np.zeros(len(rows), np.uint64)
    for i in range(len(rows)):
        for v in rows[i]:
            out[i] = out[i] * np.uint64(1000003) + np.uint64(v)
    return out


@njit(cache=True, nogil=True)
def table(inventory):
    n = 2
    while n < 4 * len(inventory):
        n *= 2
    head = np.full(n, -1, np.int32)
    back = np.empty(len(inventory), np.int32)
    code = _hash(inventory)
    sizes = np.empty(len(inventory), np.int32)
    for i in range(len(inventory)):
        ticket = np.int64(code[i] & np.uint64(n - 1))
        back[i] = head[ticket]
        head[ticket] = i
        sizes[i] = inventory[i].sum() - inventory[i, 1]
    return code, head, back, sizes


@njit(cache=True, nogil=True)
def _matches(inventory, index, targets):
    code, head, back, sizes = index
    need = _hash(targets)
    starts = np.zeros(len(targets) + 1, np.int64)
    # Very few addresses match. Grow by occupied cells rather than targets × vocabulary.
    out = np.empty((max(128, 64 * len(targets)), 2), np.int32)
    k = 0
    for r, vector in enumerate(targets):
        n = vector.sum() - vector[1]
        low, high = max(3, (n + 2) // 3), min(n - 3, 2 * n // 3)
        for i in range(len(inventory)):
            if not low <= sizes[i] <= high:
                continue
            other = need[r] - code[i]
            j = head[np.int64(other & np.uint64(len(head) - 1))]
            while j >= i:
                if other == code[j]:
                    same = True
                    for t in range(inventory.shape[1]):
                        if inventory[i, t] + inventory[j, t] != vector[t]:
                            same = False
                            break
                    if same:
                        if k == len(out):
                            extra = np.empty((k * 2, 2), np.int32)
                            extra[:k] = out
                            out = extra
                        out[k, 0] = i
                        out[k, 1] = j
                        k += 1
                        break
                j = back[j]
        starts[r + 1] = k
    return starts, out[:k].copy()


def pairs(inventory, targets):
    """Find exact complement shapes, retaining canonical order and multiplicity."""
    if inventory.ndim != 2 or targets.ndim != 2 or targets.shape[1] != inventory.shape[1]:
        raise ValueError("unmatched composition coordinates")
    return _matches(inventory, table(inventory), targets)


@njit(cache=True, nogil=True)
def active(n, owner, request, starts, matches, ptr, order):
    """Sorted participating rooted fragment IDs per query. Captures unsupported owners too."""
    epoch = np.full(len(ptr) - 1, -1, np.int64)
    off = np.zeros(n + 1, np.int64)
    for j, i in enumerate(owner):
        p = request[j]
        for r in range(starts[p], starts[p + 1]):
            for s in matches[r]:
                if epoch[s] != i:
                    off[i + 1] += ptr[s + 1] - ptr[s]
                    epoch[s] = i
    for j in range(n):
        off[j + 1] += off[j]
    values = np.empty(off[-1], np.int32)
    mark = np.zeros(len(order), np.bool_)
    epoch[:] = -1
    j = 0
    k = 0
    for i in range(n):
        while j < len(owner) and owner[j] == i:
            p = request[j]
            for r in range(starts[p], starts[p + 1]):
                for s in matches[r]:
                    if epoch[s] != i:
                        for u in range(ptr[s], ptr[s + 1]):
                            mark[order[u]] = True
                        epoch[s] = i
            j += 1
        for address in range(len(mark)):
            if mark[address]:
                values[k] = address
                k += 1
                mark[address] = False
    if j != len(owner) or k != off[-1]:
        raise ValueError("unsorted query or invalid route owner")
    return off, values


@njit(cache=True, nogil=True)
def collect(out, cursors, ptr, addresses, tile, begin):
    """Contract a dense tile once and store only chemically reachable addresses."""
    end = begin + tile.shape[1]
    for i in range(len(cursors)):
        r = cursors[i]
        while r < ptr[i + 1] and addresses[r] < end:
            if addresses[r] < begin:
                raise ValueError("missing fragment tile")
            out[r] = tile[i, addresses[r] - begin]
            r += 1
        cursors[i] = r


@njit(cache=True, nogil=True)
def best(options, ptr, order, source, freq, values, limit):
    """Prune a whole Cartesian row with its upper bound, never on a tied price."""
    if limit <= 0:
        raise ValueError("no proposal budget")
    heap = [(0.0, np.int64(0))]
    heap.pop()
    minimum = -np.inf
    for x, y in options:
        ri, stop = ptr[y], ptr[y + 1]
        highest = -np.inf
        for j in range(ri, stop):
            highest = max(highest, np.float64(values[order[j]]))
        for i in range(ptr[x], ptr[x + 1]):
            a = order[i]
            price = np.float64(values[a])
            if price + highest < minimum:
                continue
            for j in range(i if x == y else ri, stop):
                b = order[j]
                value = price + np.float64(values[b])
                if value < minimum or (source[a] == source[b] and freq[a] == freq[b] == 1):
                    continue
                candidate = (value, np.int64(-(min(a, b) * BASE + max(a, b))))
                if len(heap) < limit:
                    heapq.heappush(heap, candidate)
                    if len(heap) == limit:
                        minimum = heap[0][0]
                elif candidate > heap[0]:
                    heapq.heapreplace(heap, candidate)
                    minimum = heap[0][0]
    take = np.empty(len(heap), np.int64)
    for i in range(len(heap) - 1, -1, -1):
        take[i] = -heapq.heappop(heap)[1]
    return take


def prefix(lex, options, values, limit):
    args = options, lex.ptr, lex.order, lex.source, lex.freq, values
    edges = best(*args, limit)
    # The discarded tails still participate in the probability of each retained route.
    z, count = completion_search.partition(*args, lex.n_sources)
    if len(edges) != min(count, limit):
        raise ArithmeticError("inconsistent cross-witness partition")
    a, b = np.divmod(edges, BASE)
    prob = np.exp(values[a].astype(np.float64) + values[b]) / z if count else np.empty(0, np.float64)
    return edges, prob, count
