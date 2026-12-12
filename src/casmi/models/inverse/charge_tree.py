"""Exact atom mass carried by directed one- or two-bond products.

Use the original graph in trajectory_site_inputs order. The rooted tree is
an integration device. All choices of tree and root give the same answer.
A crossing arc directed out of the retained set adds its subtree's centered
occupancy if it leaves a child, subtracts if it leaves a parent, and is
zero outside the tree. Internal arcs cancel. Add the retained atom fraction
times the drawing total to recover the exact sum.

Each atom after the root in DFS preorder stores its child-to-parent edge,
subtree size, and depth. A parallel permutation gives the preorder index at
the corresponding postorder position, excluding the root. Vertex j has
j - depth[j] completed subtrees to its left. This gives the transpose by a
prefix sum in each order, without per-product atom membership or atomics.
"""

from __future__ import annotations

import numpy as np
from numba import njit

EMPTY = np.uint32(0xFFFFFFFF)


@njit(cache=True)
def _tree(topology, out, entry, first, stack, height, cursor, edge, size, post):
    n = len(topology)
    if n == 0:
        return 0
    if n > 768 or n % 2 or len(out) != n // 2:
        raise ValueError("invalid directed extent")
    entry[:n] = -1
    for j in range(n):
        pos = topology[j] & 1023
        count = (topology[j] >> 10) & 127
        if count < 1 or count > 6 or pos + count > n:
            raise ValueError("invalid directed star")
        k = topology[j] >> 17
        if k >= n or entry[k] != -1:
            raise ValueError("bad edge permutation")
        entry[k] = 0
        start = topology[k] & 1023
        if not start <= j < start + ((topology[k] >> 10) & 127):
            raise ValueError("edge outside its star")
    root = topology[0] & 1023
    entry[:n] = -1
    entry[root] = stack[0] = height[0] = 0
    first[0] = root
    cursor[0] = 0
    edge[0] = 0
    depth, alive, complete = 0, 1, 0
    while depth >= 0:
        i = stack[depth]
        src = first[i]
        k = cursor[i]
        limit = (topology[edge[i]] >> 10) & 127
        if k == limit:
            size[i] = alive - i
            post[complete] = i
            complete += 1
            depth -= 1
            continue
        cursor[i] += 1
        arm = topology[src + k] >> 17
        dst = topology[arm ^ 1] & 1023
        if dst == src:
            raise ValueError("self arc")
        if entry[dst] >= 0:
            continue
        if alive >= 128:
            raise ValueError("unrepresentable tree")
        depth += 1
        stack[depth] = entry[dst] = alive
        first[alive] = dst
        edge[alive] = arm ^ 1
        cursor[alive] = 0
        height[alive] = depth
        alive += 1
    out[:] = EMPTY
    for j in range(n):
        if entry[topology[j] & 1023] < 0:
            return -1
    if complete != alive or post[alive - 1] or alive - 1 > len(out):
        raise ValueError("incomplete tree")
    for j in range(1, alive):
        out[j - 1] = edge[j] | (size[j] << 10) | (height[j] << 17) | (post[j - 1] << 24)
    return alive


@njit(cache=True, nogil=True)
def project(words, starts, counts, dest, records):
    """Project disjoint intervals of the signed bond-aligned chemistry tape."""
    entry = np.empty(768, np.int32)
    first, stack, height, cursor, edge, size, post = np.empty((7, 128), np.int32)
    total = disjoint = maximum = 0
    for i in range(len(starts)):
        left = starts[i]
        m = counts[i]
        dst = dest[i]
        if not (m >= 0 and left >= 0 and 2 * (left + m) <= len(words) and 0 <= dst <= len(records) - m):
            raise ValueError("invalid graph interval")
        topo = words[2 * left : 2 * (left + m), 1]
        z = _tree(topo, records[dst : dst + m], entry, first, stack, height, cursor, edge, size, post)
        if z < 0:
            disjoint += 1
        else:
            total += z
            maximum = max(maximum, z)
    return total, disjoint, maximum


def drawing(words):
    if words.ndim != 2 or words.shape[1] != 2 or len(words) % 2 or words.dtype != np.uint32:
        raise ValueError("expected signed directional pairs")
    out = np.empty(len(words) // 2, np.uint32)
    zero = np.zeros(1, np.int32)
    total, disjoint, _ = project(words, zero, np.array([len(out)], np.int32), zero, out)
    return out, (-1 if disjoint else total)


def decode(tree, n):
    """Return a root representative and child arms, widths, depths and finish order."""
    if tree.dtype != np.uint32 or tree.ndim != 1 or not 2 <= n <= 128 or len(tree) < n - 1:
        raise ValueError("invalid tree dimensions")
    raw = tree[: n - 1].astype(np.int64)
    edge = np.r_[(raw[0] & 1023) ^ 1, raw & 1023]
    width = np.r_[n, raw >> 10 & 127]
    depth = np.r_[0, raw >> 17 & 127]
    post = np.r_[raw >> 24, 0]
    i = np.arange(n)
    if (
        edge.max() >= 2 * len(tree)
        or np.unique(edge[1:] >> 1).size != n - 1
        or not np.all((width >= 1) & (i + width <= n))
        or not np.all((depth[1:] >= 1) & (depth[1:] <= i[1:]))
        or not np.array_equal(np.sort(post), i)
        or not np.array_equal(post + width[post] - depth[post], i + 1)
    ):
        raise ValueError("invalid tree")
    return edge, width, depth, post


def flux_reference(tree, weight):
    """FP64 reference for independent, additive quantities on vertices in preorder."""
    v = np.asarray(weight, dtype=np.float64)
    e, width, _, _ = decode(tree, len(v))
    centered = v - v.mean(0)
    prefix = np.cumsum(centered, 0)
    part = prefix[np.arange(len(v)) + width - 1] - prefix + centered
    out = np.zeros((2 * len(tree), *v.shape[1:]), np.float64)
    out[e[1:]] = part[1:]
    out[e[1:] ^ 1] = -part[1:]
    return out


def transpose_reference(tree, n, grad):
    """Adjoint of flux_reference, using preorder and postorder prefixes."""
    e, _, depth, post = decode(tree, n)
    g = np.asarray(grad, dtype=np.float64)
    if len(g) != len(tree) * 2:
        raise ValueError("incorrect gradient axis")
    difference = g[e] - g[e ^ 1]
    difference[0] = 0
    finished = np.cumsum(difference[np.roll(post, 1)], 0)
    value = np.cumsum(difference, 0) - finished[np.arange(n) - depth]
    return value - value.mean(0)
