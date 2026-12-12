"""Position counterfactuals on packed drawings, preserving all local atom types."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def signature(graph, n):
    """Unordered four-hop color refinement. A collision only drops a negative."""
    colors = np.empty(48, np.uint64)
    updated = np.empty_like(colors)
    prime = np.uint64(0x9E3779B185EBCA87)
    for i in range(n):
        word = np.uint64(0)
        for k in range(4):
            word = (word << np.uint64(8)) | np.uint64(graph[i, k])
        colors[i] = word * prime
    for _ in range(4):
        for i in range(n):
            z = colors[i] * prime
            for k in range(4, 8):
                tag = graph[i, k]
                if not tag:
                    break
                c = colors[(tag & 63) - 1] + np.uint64(tag >> 6) * prime
                z += (c ^ (c >> np.uint64(29))) * prime
            updated[i] = z ^ (z >> np.uint64(27))
        colors, updated = updated, colors
    total = np.uint64(0)
    for i in range(n):
        total += colors[i] * (colors[i] ^ prime)
    return total


@njit(cache=True)
def component(graph, start, cut, seen, queue):
    """Visit the side starting at start when (start, cut) is removed."""
    seen[:] = False
    queue[0] = start
    seen[start] = True
    left, stop = 0, 1
    while left < stop:
        i = queue[left]
        left += 1
        for k in range(4, 8):
            tag = graph[i, k]
            if not tag:
                break
            j = (tag & 63) - 1
            if (i == start and j == cut) or seen[j]:
                continue
            seen[j] = True
            queue[stop] = j
            stop += 1
    return stop


@njit(cache=True)
def reattach(graph, i, k, j, out):
    # Single bridge i -> b. Anchor i loses a bond and gains a hydrogen.
    b = graph[i, k] - 1
    out[:] = graph
    out[i, 1:3] = graph[j, 1:3]
    out[j, 1:3] = graph[i, 1:3]
    for at in range(k, 7):
        out[i, at] = out[i, at + 1]
    out[i, 7] = 0
    out[j, 4 + (graph[j, 2] & 7)] = b + 1
    for at in range(4, 8):
        if out[b, at] == i + 1:
            out[b, at] = j + 1
            return
    raise ValueError("missing reciprocal edge")


@njit(cache=True)
def generate(graphs, keys, count):
    """Random-order without replacement over bridge movements, then filter equivalent drawings."""
    result = np.zeros((len(graphs), count, 48, 8), np.uint8)
    sizes = np.zeros(len(graphs), np.int32)
    tests = np.zeros(len(graphs), np.int32)
    seen = np.empty(48, np.bool_)
    queue = np.empty(48, np.int32)
    options = np.empty((48 * 4 * 48, 3), np.int32)
    signatures = np.empty(count + 1, np.uint64)
    for r in range(len(graphs)):
        graph = graphs[r]
        n = 0
        while n < 48 and graph[n, 0]:
            n += 1
        if n < 3 or np.any(graph[:n, 2] >= 64) or component(graph, 0, -1, seen, queue) != n:
            continue
        used = 0
        for i in range(n):
            a = graph[i]
            if a[1] >> 3 != 8 or a[2] & 7 < 2:
                continue
            for k in range(4, 8):
                tag = a[k]
                if not tag or tag > 63:
                    continue
                b = tag - 1
                component(graph, b, i, seen, queue)
                if seen[i]:
                    continue
                for j in range(n):
                    other = graph[j]
                    if (
                        not seen[j]
                        and other[0] == a[0]
                        and other[3] == a[3]
                        and other[2] + 1 == a[2]
                        and other[1] == a[1] + 1
                        and other[1] >> 3 == 8
                    ):
                        options[used, 0] = i
                        options[used, 1] = k
                        options[used, 2] = j
                        used += 1
        if not used:
            continue
        signatures[0] = signature(graph, n)
        state = np.uint64(keys[r]) + np.uint64(1)
        actual = 0
        while used and actual < count:
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            choice = int((state >> np.uint64(32)) % np.uint64(used))
            i, k, j = options[choice]
            used -= 1
            options[choice, :] = options[used, :]
            tests[r] += 1
            scratch = result[r, actual]
            reattach(graph, i, k, j, scratch)
            key = signature(scratch, n)
            if np.any(signatures[: actual + 1] == key):
                scratch[:] = 0
                continue
            actual += 1
            signatures[actual] = key
        sizes[r] = actual
    return result, sizes, tests
