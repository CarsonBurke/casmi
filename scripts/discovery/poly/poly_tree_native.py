"""Build deterministic spanning trees and optimal postorder message schedules.

Native bond bytes encode the two original local vertices and a 1..16 code.
Selection sees endpoints alone. For a directed branch with children of register
requirements r[0] >= ... >= r[k-1], its cost is max(1, max(j + r[j])).
Exchanging an inverted pair cannot increase this maximum. Two passes compute
both messages of every edge, so every root can be evaluated in linear time at
bounded molecular degree. Break equal-cost root ties by depth, then atom id.
"""

import numpy as np
from numba import njit

LIMIT = 128
DEGREE = 8
VARIANTS = 4


@njit(cache=True)
def _choose(n, edges, usage, selected, variant, priority, sets):
    m = len(edges)
    for trial in range(8):
        for j in range(m):
            a = edges[j] & 255
            b = (edges[j] >> 8) & 255
            # A graph-local permutation, independent of its roster and owner.
            t = min(a, b) * LIMIT + max(a, b) + 16384 * (variant + VARIANTS * trial + 1)
            t = ((t ^ (t >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
            t = ((t ^ (t >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
            priority[j] = (np.int64(usage[j]) << 40) | ((t ^ (t >> 16)) << 8) | j
        priority[:m].sort()
        for u in range(n):
            sets[u] = u
        selected[variant, :m] = 0
        count = 0
        for k in range(m):
            j = priority[k] & 255
            a = edges[j] & 255
            b = (edges[j] >> 8) & 255
            while sets[a] != a:
                a = sets[a]
            while sets[b] != b:
                b = sets[b]
            if a != b:
                sets[b] = a
                selected[variant, j] = 1
                count += 1
                if count == n - 1:
                    break
        if count != n - 1:
            raise ValueError("disconnected drawing")
        unique = True
        for prev in range(variant):
            same = True
            for j in range(m):
                if selected[variant, j] != selected[prev, j]:
                    same = False
                    break
            if same:
                unique = False
                break
        if unique:
            return 1
    return 0


@njit(cache=True)
def _message(u, omit, adj, degree, branch, scratch):
    size = 0
    depth = 0
    for i in range(degree[u]):
        v = adj[u, i]
        if v == omit:
            continue
        val = branch[v, u]
        depth = max(depth, 1 + (val & 255))
        j = size
        while j > 0 and scratch[j - 1] < val:
            scratch[j] = scratch[j - 1]
            j -= 1
        scratch[j] = val
        size += 1
    stack = 1
    for i in range(size):
        stack = max(stack, i + (scratch[i] >> 8))
    return (stack << 8) | depth


@njit(cache=True)
def _orient(n, adj, degree, code, branch, parent, order, place, scratch, out):
    order[0] = 0
    parent[0] = -1
    end = 1
    for i in range(n):
        u = order[i]
        for j in range(degree[u]):
            v = adj[u, j]
            if v != parent[u]:
                parent[v] = u
                order[end] = v
                end += 1
    for i in range(n - 1, 0, -1):
        u = order[i]
        branch[u, parent[u]] = _message(u, parent[u], adj, degree, branch, scratch)
    best = 1 << 20
    root = 0
    for i in range(n):
        u = order[i]
        val = _message(u, -1, adj, degree, branch, scratch)
        if val < best or (val == best and u < root):
            best = val
            root = u
        for j in range(degree[u]):
            v = adj[u, j]
            if v != parent[u]:
                branch[u, v] = _message(u, v, adj, degree, branch, scratch)
    # Emit reverse preorder. At every fork, visit the cheapest branch first
    # in this reverse traversal, leaving the costliest first in postorder.
    order[0] = root
    parent[root] = -1
    end = 1
    for i in range(n - 1, -1, -1):
        end -= 1
        u = order[end]
        p = parent[u]
        place[u] = i
        count = degree[u] - int(p >= 0)
        word = u | (count << 20)
        if p >= 0:
            word |= ((place[p] + 1) << 7) | (code[u, p] << 15)
        out[i] = word
        start = end
        for j in range(degree[u]):
            v = adj[u, j]
            if v == p:
                continue
            parent[v] = u
            z = end
            while z > start and branch[order[z - 1], u] < branch[v, u]:
                order[z] = order[z - 1]
                z -= 1
            order[z] = v
            end += 1
    return best


@njit(cache=True)
def _audit(words, code, pending, height, seen):
    n = len(words)
    seen[:n] = 0
    top = peak = 0
    for i in range(n):
        word = words[i]
        u = word & 127
        parent = ((word >> 7) & 255) - 1
        bond = (word >> 15) & 31
        children = word >> 20
        if u >= n or seen[u] or children > top:
            raise ValueError("invalid postorder")
        seen[u] = 1
        if i == n - 1:
            if parent != -1 or bond != 0:
                raise ValueError("invalid root")
        elif parent <= i or parent >= n or not bond or code[u, words[parent] & 127] != bond:
            raise ValueError("not a native tree edge")
        depth = 0
        for _ in range(children):
            top -= 1
            if pending[top] != i:
                raise ValueError("noncontiguous subtree")
            depth = max(depth, height[top] + 1)
        pending[top] = parent
        height[top] = depth
        top += 1
        peak = max(peak, top)
    if top != 1 or pending[0] != -1:
        raise ValueError("incomplete subtree")
    return (peak << 8) | height[0]


@njit(cache=True, nogil=True)
def project(lo, hi, ids, ao, bo, bonds, start, words, stats):
    code = np.zeros((LIMIT, LIMIT), np.int32)
    branch = np.empty_like(code)
    adj = np.empty((LIMIT, DEGREE), np.int32)
    degree, parent, order, place, sets, scratch = np.empty((6, LIMIT), np.int32)
    usage = np.zeros(2 * LIMIT, np.int32)
    selected = np.empty((VARIANTS, 2 * LIMIT), np.uint8)
    priority = np.empty(2 * LIMIT, np.int64)
    for row in range(lo, hi):
        g = ids[row]
        n = ao[g + 1] - ao[g]
        edges = bonds[bo[g] : bo[g + 1]]
        m = len(edges)
        if not 1 <= n <= LIMIT or m < n - 1 or m > 2 * n:
            raise ValueError("invalid graph size")
        degree[:n] = 0
        for word in edges:
            u = word & 255
            v = (word >> 8) & 255
            c = word >> 16
            if u >= n or v >= n or u == v or code[u, v] or not 1 <= c <= 16:
                raise ValueError("invalid native bond")
            code[u, v] = code[v, u] = c
            degree[u] += 1
            degree[v] += 1
            if max(degree[u], degree[v]) > DEGREE:
                raise ValueError("unsupported vertex degree")
        usage[:m] = 0
        unique = 0
        variants = 1 if m == n - 1 else VARIANTS
        for k in range(variants):
            unique += _choose(n, edges, usage, selected, k, priority, sets)
            degree[:n] = 0
            for j in range(m):
                if selected[k, j]:
                    usage[j] += 1
                    u = edges[j] & 255
                    v = (edges[j] >> 8) & 255
                    adj[u, degree[u]] = v
                    adj[v, degree[v]] = u
                    degree[u] += 1
                    degree[v] += 1
            left = start[row] + k * n
            out = words[left : left + n]
            score = _orient(n, adj, degree, code, branch, parent, order, place, scratch, out)
            if _audit(out, code, order, place, sets) != score:
                raise ValueError("incorrect stack prediction")
            stats[row, k] = score
        if variants == 1:
            stats[row, 1:VARIANTS] = stats[row, 0]
        stats[row, VARIANTS] = unique
        missed = 0
        for j in range(m):
            u = edges[j] & 255
            v = (edges[j] >> 8) & 255
            code[u, v] = code[v, u] = 0
            missed += int(usage[j] == 0)
        stats[row, VARIANTS + 1] = missed
