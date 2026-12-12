"""Stable physical prefixes and sparse parent displacements."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def merge_in_place(left, addr, native, right, b, c):
    """Union disjoint compact address ranges. Higher price and then earlier graph wins."""
    k = left.shape[2]
    score = np.empty(k, np.float32)
    idx = np.empty(k, np.int32)
    value = np.empty(k, np.float32)
    for arm in range(len(left)):
        for i in range(left.shape[1]):
            p = q = 0
            for j in range(k):
                a0 = left[arm, i, p]
                a1 = right[arm, i, q]
                if a0 > a1 or (a0 == a1 and addr[arm, i, p] <= b[arm, i, q]):
                    score[j] = a0
                    idx[j] = addr[arm, i, p]
                    value[j] = native[arm, i, p]
                    p += 1
                else:
                    score[j] = a1
                    idx[j] = b[arm, i, q]
                    value[j] = c[arm, i, q]
                    q += 1
            left[arm, i] = score
            addr[arm, i] = idx
            native[arm, i] = value


@njit(cache=True, nogil=True)
def locate(compact, physical, addresses, skel):
    """Map tiled positions back to SID and the heavy skeleton store."""
    shape = addresses.shape
    groups = np.full(shape, -1, np.int32)
    slots = np.full(shape, -1, np.int32)
    skeleton = np.zeros(shape, np.uint64)
    for u in range(shape[0]):
        for i in range(shape[1]):
            for j in range(shape[2]):
                ix = addresses[u, i, j]
                if ix < 0:
                    break
                if ix >= compact[-1]:
                    raise ValueError("foreign compact slot")
                g = np.searchsorted(compact, ix, side="right") - 1
                sid = physical[g] + ix - compact[g]
                if sid >= physical[g + 1] or skel[sid] == 0:
                    raise ValueError("missing skeleton or overdrawn group")
                groups[u, i, j] = g
                slots[u, i, j] = sid
                skeleton[u, i, j] = skel[sid]
    return groups, slots, skeleton


@njit(cache=True, nogil=True)
def ordered(scores, skeleton, deny, k):
    """Keep the first permitted representative for each independent parent skeleton."""
    shape = scores.shape
    if scores.shape != skeleton.shape or scores.shape != deny.shape or k < 1:
        raise ValueError("unmatched price axes")
    rank = np.full(shape, -1, np.int16)
    cutoff = np.full((shape[0], shape[1]), -np.inf, np.float32)
    short = np.zeros((shape[0], shape[1]), np.bool_)
    for arm in range(shape[0]):
        for i in range(shape[1]):
            taken = set()
            for j in range(shape[2]):
                key = skeleton[arm, i, j]
                if key == 0:
                    break
                if deny[arm, i, j] or key in taken:
                    continue
                rank[arm, i, j] = len(taken)
                taken.add(key)
                if len(taken) == k:
                    cutoff[arm, i] = scores[arm, i, j]
                    break
            if len(taken) < k and skeleton[arm, i, -1] != 0:
                short[arm, i] = True
    return rank, cutoff, short


@njit(cache=True, nogil=True)
def expand(ptr, parent, owners, groups):
    """Return all antecedent equations per selected composition. No side can add proposals."""
    start = np.empty(len(owners), np.int32)
    out = np.zeros(len(owners) + 1, np.int64)
    for i in range(len(owners)):
        u, g = owners[i], groups[i]
        a, b = ptr[u], ptr[u + 1]
        p = a + np.searchsorted(parent[a:b], g)
        if p >= b or parent[p] != g:
            raise ValueError("no matching measured equation")
        q = p + 1
        while q < b and parent[q] == g:
            q += 1
        out[i + 1] = out[i] + (q - p)
        start[i] = p
    rows = np.empty(out[-1], np.int32)
    sources = np.empty(out[-1], np.int32)
    for i in range(len(owners)):
        for j in range(out[i], out[i + 1]):
            rows[j] = start[i] + j - out[i]
            sources[j] = i
    return out, rows, sources
