"""Sparse vertex elimination with branch-local, weighted postorder scheduling."""

import numpy as np
from numba import njit

N = 128
# A width-k separator can carry any partition of any subset of k atoms.
STATES = np.asarray(
    [1, 2, 5, 15, 52, 203, 877, 4140, 21147, 115975, 678570, 4213597, 27644437, 190899322], np.int64
)


@njit(cache=True)
def _edges(n, edges, base):
    base[:n, :n] = 0
    for w in edges:
        u = w & 255
        v = (w >> 8) & 255
        if u >= n or v >= n or u == v or base[u, v] or not 1 <= w >> 16 <= 16:
            raise ValueError("invalid native edge")
        base[u, v] = base[v, u] = 1


@njit(cache=True)
def _separated(n, base, comp, queue, neighbors, degree):
    # In the filled graph, paths through a removed vertex are shortcut.
    # Surviving neighbors of u are separated by u exactly when they fall
    # into different components of the *original* graph with u removed.
    for u in range(n):
        degree[u] = 0
        for v in range(n):
            if base[u, v]:
                neighbors[u, degree[u]] = v
                degree[u] += 1
    for cut in range(n):
        comp[cut, :n] = -1
        comp[cut, cut] = cut
        for start in range(n):
            if comp[cut, start] >= 0:
                continue
            queue[0] = start
            comp[cut, start] = start
            head, tail = 0, 1
            while head < tail:
                u = queue[head]
                head += 1
                for i in range(degree[u]):
                    v = neighbors[u, i]
                    if comp[cut, v] < 0:
                        comp[cut, v] = start
                        queue[tail] = v
                        tail += 1


@njit(cache=True, inline="always")
def _add(u, v, where, nbr, degree):
    nbr[u, degree[u]] = v
    degree[u] += 1
    where[u, v] = degree[u]


@njit(cache=True)
def _sequence(n, edges, mode, comp, where, nbr, degree, work):
    order, rank, width, exposure, parent = work[:5]
    degree[:n] = 0
    where[:n, :n] = 0
    exposure[:n] = 0
    for edge in edges:
        u = edge & 255
        v = (edge >> 8) & 255
        _add(u, v, where, nbr, degree)
        _add(v, u, where, nbr, degree)
    lower = maximum = total = volume = 0
    minor = True
    for t in range(n):
        best = 1 << 60
        chosen = -1
        minimum = n
        for u in range(n):
            d = degree[u]
            if d < 0:
                continue
            minimum = min(minimum, d)
            if mode == 0:
                key = d * N + u
            else:
                cut = fill = 0
                for i in range(1, d):
                    v = nbr[u, i]
                    if comp[u, v] != comp[u, nbr[u, 0]]:
                        cut = 1
                        break
                    for j in range(i):
                        fill += int(where[v, nbr[u, j]] == 0)
                if cut:
                    continue
                # Vary both the elimination criterion and stable tie order.
                if mode == 1:
                    key = (fill * 256 + d) * N + u
                elif mode == 2:
                    key = (fill * 256 + d) * N + n - 1 - u
                else:
                    key = ((d * 16384 + fill) * 256 + N - exposure[u]) * N + u
            if key < best:
                chosen = u
                best = key
        if chosen < 0:
            raise ValueError("no eligible vertex")
        u = chosen
        d = degree[u]
        if (t < n - 1 and d == 0) or d >= len(STATES):
            raise ValueError("disconnected or unexpectedly dense graph")
        if minor:
            lower = max(lower, minimum)
        order[t] = u
        rank[u] = t
        width[u] = d
        maximum = max(maximum, d)
        total += d
        volume += STATES[d]
        # A simplicial deletion is a minor. If every missing edge among
        # the neighbors shares one endpoint, contracting to it gives the
        # same filled graph. This includes all degree-two smoothings.
        a = b = -1
        for i in range(d):
            v = nbr[u, i]
            exposure[v] += 1
            degree[v] -= 1
            tail = nbr[v, degree[v]]
            j = where[v, u] - 1
            nbr[v, j] = tail
            where[v, tail] = j + 1
            where[v, u] = 0
            for k in range(i):
                w = nbr[u, k]
                if where[v, w] == 0:
                    if minor:
                        if a < 0 and b < 0:
                            a, b = v, w
                        else:
                            if a != v and a != w:
                                a = -1
                            if b != v and b != w:
                                b = -1
                            if a < 0 and b < 0:
                                minor = False
                    _add(v, w, where, nbr, degree)
                    _add(w, v, where, nbr, degree)
        degree[u] = -1
    for u in range(n):
        first = n
        for j in range(width[u]):
            first = min(first, rank[nbr[u, j]])
        parent[u] = order[first] if first < n else -1
    return maximum, volume, total, lower


@njit(cache=True)
def _arrange(n, children, count, work, out):
    # Child subtrees commute. Sort decreasing by (peak minus output), so
    # exchanging adjacent inverted jobs never increases peak live cost.
    order, rank, width, _, parent, peak, incoming, stack = work
    count[:n] = 0
    incoming[:n] = 0
    raw = live = 0
    for t in range(n):
        u = order[t]
        cost = STATES[width[u]]
        raw = max(raw, live + cost)
        live += cost - incoming[u]
        best = 0
        pending = 0
        for j in range(count[u]):
            v = children[u, j]
            best = max(best, pending + peak[v])
            pending += STATES[width[v]]
        peak[u] = max(best, pending + cost)
        rank[u] = peak[u] - cost
        p = parent[u]
        if p >= 0:
            incoming[p] += cost
            j = count[p]
            while j > 0 and rank[children[p, j - 1]] < rank[u]:
                children[p, j] = children[p, j - 1]
                j -= 1
            children[p, j] = u
            count[p] += 1
    if live != 1:
        raise ValueError("incomplete elimination")
    stack[0] = order[n - 1]
    top = 1
    for j in range(n - 1, -1, -1):
        top -= 1
        u = stack[top]
        out[j] = u
        for k in range(count[u]):
            stack[top] = children[u, k]
            top += 1
    return peak[order[n - 1]], raw


@njit(cache=True)
def _verify(n, base, seq, where, queue, seen):
    where[:n, :n] = base[:n, :n]
    seen[:n] = 0
    max_width = volume = total = 0
    for u in seq:
        if u >= n or seen[u]:
            raise ValueError("non-permutation")
        seen[u] = 1
        d = 0
        for v in range(n):
            if where[u, v] and not seen[v]:
                for k in range(d):
                    w = queue[k]
                    where[w, v] = where[v, w] = 1
                queue[d] = v
                d += 1
        max_width = max(max_width, d)
        total += d
        volume += STATES[d]
    return max_width, volume, total


@njit(cache=True, nogil=True)
def project(lo, hi, ids, ao, bo, bond, offset, out, stats):
    base, comp, where, nbr = np.empty((4, N, N), np.int32)
    degree = np.empty(N, np.int32)
    work = np.empty((8, N), np.int64)
    trial = np.empty(N, np.uint8)
    for i in range(lo, hi):
        g = ids[i]
        n = ao[g + 1] - ao[g]
        if not 1 <= n <= N:
            raise ValueError("invalid vertex count")
        edges = bond[bo[g] : bo[g + 1]]
        target = out[offset[i] : offset[i + 1]]
        if len(target) != n:
            raise ValueError("wrong order size")
        _edges(n, edges, base)
        _separated(n, base, comp, work[0], nbr, degree)
        best = (N, 1 << 55, 1 << 55, 1 << 55)
        lower = 0
        for mode in range(4):
            width, volume, total, bound = _sequence(n, edges, mode, comp, where, nbr, degree, work)
            lower = max(lower, bound)
            peak, raw = _arrange(n, nbr, degree, work, trial)
            if mode == 0:
                stats[i, 5] = width
                stats[i, 6] = volume
                stats[i, 7] = total
                stats[i, 8] = raw
            key = (width, volume, total, peak)
            if key < best:
                best = key
                target[:] = trial[:n]
                stats[i, 9] = raw
                stats[i, 10] = mode
        if lower > best[0] or _verify(n, base, target, where, degree, work[0]) != (best[0], best[1], best[2]):
            raise ValueError("postorder changed elimination width")
        for j in range(4):
            stats[i, j] = best[j]
        stats[i, 4] = lower
