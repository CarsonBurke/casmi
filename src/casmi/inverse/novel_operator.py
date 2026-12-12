"""Owner-exact physical graph closure and evidence for competing edit choices."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def project(ptr, origin, width, parent, physical, n_global):
    """Assign dense owner-local product labels. Each parent votes once per product."""
    n = len(origin)
    if len(width) != n or len(parent) != n or ptr[0] != 0 or ptr[-1] != n:
        raise ValueError("wrong question axis")
    offsets = np.zeros(n + 1, np.int64)
    for i in range(n):
        if width[i] < 1 or origin[i] < 0 or origin[i] + width[i] > len(physical):
            raise ValueError("invalid product range")
        offsets[i + 1] = offsets[i] + width[i]
    code = np.empty(offsets[-1], np.int32)
    atoms = np.empty(offsets[-1], np.int32)
    degree = np.empty(offsets[-1], np.int16)
    boundary = np.zeros(len(ptr), np.int64)
    slot = np.full(n_global, -1, np.int32)
    observations = np.empty((n, 4), np.float32)
    used = 0
    for k in range(len(ptr) - 1):
        a = ptr[k]
        b = ptr[k + 1]
        if a > b:
            raise ValueError("unsorted owners")
        base = used
        size = offsets[b] - offsets[a]
        recent = np.full(size, -1, np.int32)
        for q in range(a, b):
            if q > a and parent[q] < parent[q - 1]:
                raise ValueError("parents must be in physical order")
            for j in range(width[q]):
                idx = physical[origin[q] + j]
                if idx < 0 or idx >= n_global:
                    raise ValueError("unrecognized graph")
                v = slot[idx]
                if v < base:
                    v = used
                    slot[idx] = used
                    used += 1
                    atoms[v] = idx
                    degree[v] = 0
                if recent[v - base] != parent[q]:
                    recent[v - base] = parent[q]
                    degree[v] += 1
                code[offsets[q] + j] = v
        boundary[k + 1] = used
        for q in range(a, b):
            hi = positive = total = 0
            union = 0.0
            for i in range(offsets[q], offsets[q + 1]):
                d = degree[code[i]] - 1
                total += d
                positive += d > 0
                hi = max(hi, d)
                union += d / (1.0 + d)
            observations[q, 0] = hi
            observations[q, 1] = positive / width[q]
            observations[q, 2] = total / width[q]
            observations[q, 3] = union / width[q]
    return offsets, code, boundary, atoms[:used], degree[:used], observations


@njit(cache=True, nogil=True)
def resolve(ptr, offsets, code, graph_index, digest, truth):
    """Identify final drawn graph positions independently of reverse action positions."""
    hit = np.full(len(offsets) - 1, -1, np.int16)
    assigned = np.full(len(ptr) - 1, -1, np.int32)
    for u in range(len(ptr) - 1):
        for i in range(ptr[u], ptr[u + 1]):
            for j in range(offsets[i], offsets[i + 1]):
                graph = code[j]
                if digest[graph_index[graph]] == truth[u]:
                    if hit[i] >= 0 or (assigned[u] >= 0 and assigned[u] != graph):
                        raise ValueError("multiple positions for one exact truth")
                    hit[i] = j - offsets[i]
                    assigned[u] = graph
    return hit, assigned


@njit(cache=True, nogil=True)
def uniform(ptr, offsets, code, by_graph, logits):
    """Marginalize all loaded parent assignments under an exchangeable site prior."""
    n = len(logits)
    if ptr[-1] != n or len(offsets) != n + 1 or len(by_graph) != len(ptr):
        raise ValueError("incompatible projections")
    result = np.zeros(by_graph[-1], np.float64)
    for u in range(len(ptr) - 1):
        a, b = ptr[u], ptr[u + 1]
        if a == b:
            continue
        high = np.max(logits[a:b])
        total = 0.0
        for i in range(a, b):
            total += np.exp(np.float64(logits[i] - high))
        for i in range(a, b):
            unit = np.exp(np.float64(logits[i] - high)) / (total * (offsets[i + 1] - offsets[i]))
            for pos in range(offsets[i], offsets[i + 1]):
                result[code[pos]] += unit
    return result
