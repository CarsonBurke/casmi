"""Evidence for a localized chemical edit supported by the same measured ion.

A direct alignment constrains the product side of an observed cleavage. A
neutral-loss alignment constrains its complement instead. Compare the whole
rooted fragment, and allocate a measured pair once even when symmetric cuts,
carrier hypotheses or hydrogen transfers offer repeated explanations.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from casmi.inverse.analog_memory import KEEP, PEAKS, ref
from casmi.inverse.analog_memory_support import _count

NAMES = (
    "memory_inventory",  # unchanged side's entire atom inventory
    "memory_rooted",  # unchanged attachment-rooted labelled graph
    "memory_root_direct",
    "memory_root_loss",
    "memory_root_fraction",  # power weighted by fraction of both parents conserved
    "memory_largest_root",  # largest unchanged fraction, even on a weak ion
    "memory_distinct_root",  # fraction weighted by inverse multiplicity
    "memory_two_sided",  # direct and shifted anchor on the same donor
    "memory_localized",  # assigned power times root union when a change can lie outside every retained side
)
CONTROLS = ("memory_shared_peak", "memory_unique_five")
CHANNELS = len(NAMES) + len(CONTROLS)
SITES = 48


class Graphs(NamedTuple):
    sites: np.ndarray
    whole: np.ndarray
    cut_off: np.ndarray
    cuts: np.ndarray
    mask: np.ndarray
    starts: np.ndarray
    hits: np.ndarray


@njit(cache=True, inline="always")
def _element(whole, cut, oriented, i):
    if oriented == 0:
        return np.int32(cut[i])
    return np.int32(whole[i]) - np.int32(cut[i]) + (128 if i == 6 else 0)


@njit(cache=True, inline="always")
def _inventory(a, b, x, y, u, v):
    # Side values use unsigned storage with a charge bias of 128. Never
    # subtract as bytes, especially for negative side charge.
    for i in range(5, 24):  # noqa: SIM110 -- Numba needs explicit early exit
        if i != 7 and _element(a, x, u, i) != _element(b, y, v, i):
            return False
    return True


@njit(cache=True, inline="always")
def _typed(a, b):
    # Same formal charge, H count, element, degree, aromaticity, ring
    # environment and hybridization. Reject lossy site contraction/overflow.
    return (
        a[0] == b[0]
        and a[1] == b[1]
        and a[2] == b[2]
        and a[3] == b[3]
        and a[0] > 0
        and a[2] < 64
        and (a[4] == 0) == (b[4] == 0)
        and (a[5] == 0) == (b[5] == 0)
        and (a[6] == 0) == (b[6] == 0)
        and (a[7] == 0) == (b[7] == 0)
    )


@njit(cache=True, inline="always")
def _bit(site):
    return np.uint64(1) << np.uint64(site)


@njit(cache=True, inline="always")
def _side(mask, n, direction):
    return ((_bit(n) - np.uint64(1)) ^ mask) if direction else mask


@njit(cache=True, inline="always")
def _back_edges(a, b, map_a):
    for e in range(4, 8):
        code = np.int32(a[e])
        if code == 0:
            break
        z = map_a[(code & 63) - 1]
        if z < 0:
            continue
        expected = (code & 192) + z + 1
        found = False
        for j in range(4, 8):
            if b[j] == expected:
                found = True
                break
        if not found:
            return False
    return True


@njit(cache=True)
def same_root(a, b, x, y, ax, by, temp):
    """Exact isomorphism of two connected fragments rooted at their cut ports.

    Traverse the first graph from the port. On the second graph try eligible
    children of each matched parent and backtrack on missing cycle edges.
    Both fragments are native sides of one cut, so each rooted component has
    one outgoing edge. The caller already checked identical atom counts.
    """
    if not _typed(a[x], b[y]) or not (ax & _bit(x) and by & _bit(y)):
        return False
    order, parent, kind, cursor, map_a = temp
    order[0] = x
    used = _bit(x)
    size = 1
    row = 0
    while row < size:
        u = order[row]
        for j in range(4, 8):
            code = np.int32(a[u, j])
            if code == 0:
                break
            v = (code & 63) - 1
            if not (ax & _bit(v)) or used & _bit(v):
                continue
            used |= _bit(v)
            order[size] = v
            parent[size] = u
            kind[size] = code & 192
            cursor[size] = 4
            size += 1
        row += 1
    if used != ax:
        return False
    # All atoms outside this side are unassigned. Clearing the whole mapping
    # here prevents a previous graph's port neighbor from closing a false ring.
    map_a[:] = -1
    map_a[x] = y
    used = _bit(y)
    i = 1
    while i > 0:
        if i == size:
            return used == by
        u = order[i]
        p = map_a[parent[i]]
        found = False
        while cursor[i] < 8:
            code = np.int32(b[p, cursor[i]])
            cursor[i] += 1
            if code == 0:
                break
            v = (code & 63) - 1
            if (code & 192) != kind[i] or used & _bit(v) or not (by & _bit(v)):
                continue
            if not _typed(a[u], b[v]) or not _back_edges(a[u], b[v], map_a):
                continue
            map_a[u] = v
            used |= _bit(v)
            i += 1
            found = True
            break
        if not found:
            cursor[i] = 4
            i -= 1
            used ^= _bit(map_a[order[i]])
            map_a[order[i]] = -1
    return False


@njit(cache=True, inline="always")
def _agreement(hit, loss, value):
    """Continuous weight from the residual on the aligned, unchanged side."""
    k = 6 if loss else 4
    z = np.int32(hit[k]) + 256 * np.int32(hit[k + 1])
    if z >= 32768:
        z -= 65536
    delta = z * 1e-5 / max(ref.TOL_DA, value * ref.TOL_PPM * 1e-6)
    return 1.0 / math.sqrt(1 + delta * delta)


@njit(cache=True, inline="always")
def _total(values):
    power = 0.0
    for i in range(len(values)):
        if values[i, 0] > 0 and values[i, 1] > ref.FRAG_MARGIN:
            power += values[i, 3]
    return power


@njit(cache=True)
def _pairs(q, library, donor, rows, aligned, options, ends, links, amounts):
    """Only donor peaks with a recorded cleavage need enter candidate loops."""
    qa = _total(q)
    if qa == 0:
        return
    for j in range(len(rows)):
        d = rows[j]
        if d < 0:
            continue
        db = _total(library[d])
        if db == 0:
            continue
        for p in range(PEAKS):
            signed = np.int32(aligned[j, p])
            if not signed:
                continue
            ip = abs(signed) - 1
            source = d * PEAKS + ip
            begin, end = donor.starts[source], donor.starts[source + 1]
            if begin == end:
                continue
            loss = np.int32(signed < 0)
            m = q[p, loss]
            delta = (m - library[d, ip, loss]) / max(ref.TOL_DA, ref.TOL_PPM * 1e-6 * m)
            amount = math.sqrt(q[p, 3] * library[d, ip, 3] / (qa * db)) * math.exp(-0.5 * delta * delta)
            options[p, ends[p]] = j
            ends[p] += 1
            links[p, j, 0] = begin
            links[p, j, 1] = end
            links[p, j, 2] = ip
            links[p, j, 3] = loss
            amounts[p, j] = amount


@njit(cache=True)
def _resolve(graph, donor, slot, d, hit, q, library, p, link, support, cover, temp):
    """Track the best witness and its multiplicity for one assigned pair."""
    ip, loss = link[2], link[3]
    a, b = graph.whole[slot], donor.whole[d]
    at = graph.cut_off[slot] + hit[1]
    x = graph.cuts[at]
    u = np.int32(hit[2]) ^ loss
    size = _element(a, x, u, 5)
    qa = _agreement(hit, loss, q[p, loss])
    for z in range(link[0], link[1]):
        ref_hit = donor.hits[z]
        bt = donor.cut_off[d] + ref_hit[1]
        y = donor.cuts[bt]
        v = np.int32(ref_hit[2]) ^ loss
        if not _inventory(a, b, x, y, u, v):
            continue
        w = qa * _agreement(ref_hit, loss, library[d, ip, loss])
        support[0] = max(support[0], w)
        if a[5] > SITES or b[5] > SITES or x[4] != y[4] or _element(a, x, u, 7) != _element(b, y, v, 7):
            continue
        left = _side(graph.mask[at, 0], a[5], u)
        right = _side(donor.mask[bt, 0], b[5], v)
        if not same_root(graph.sites[slot], donor.sites[d], x[u], y[v], left, right, temp):
            continue
        retained = size / math.sqrt(np.int32(a[5]) * np.int32(b[5]))
        support[1] = max(support[1], w)
        support[2] = max(support[2], w * retained)
        support[3] = max(support[3], retained)
        support[4] += 1
        # Only read the mask pair when this placement is unique.
        cover[0] = left
        cover[1] = right


@njit(cache=True)
def _owner(i, graph, index, donor, q, library, rows, aligned, out):
    opts = np.empty((PEAKS, KEEP), np.int32)
    ends = np.zeros(PEAKS, np.int32)
    links = np.empty((PEAKS, KEEP, 4), np.int32)
    amounts = np.empty((PEAKS, KEEP), np.float64)
    _pairs(q, library, donor, rows, aligned, opts, ends, links, amounts)
    scratch = np.empty((5, SITES), np.int32)
    ready = np.zeros((PEAKS, KEEP), np.bool_)
    used = np.empty((PEAKS * KEEP, 2), np.int32)
    support = np.empty((PEAKS, KEEP, 5), np.float64)
    cover = np.empty((PEAKS, KEEP, 2), np.uint64)
    joint = np.empty((KEEP, 2), np.uint64)
    sums = np.empty((KEEP, CHANNELS), np.float64)
    for k in range(index.shape[1]):
        flat = i * index.shape[1] + k
        count = 0
        slot = index[i, k]
        for at in range(graph.starts[flat], graph.starts[flat + 1]):
            hit = graph.hits[at]
            p = hit[0]
            for z in range(ends[p]):
                j = opts[p, z]
                if not ready[p, j]:
                    ready[p, j] = True
                    used[count, 0] = p
                    used[count, 1] = j
                    count += 1
                    support[p, j] = 0
                _resolve(
                    graph,
                    donor,
                    slot,
                    rows[j],
                    hit,
                    q,
                    library,
                    p,
                    links[p, j],
                    support[p, j],
                    cover[p, j],
                    scratch,
                )
        if count == 0:
            continue
        sums[:] = 0
        joint[:] = 0
        for h in range(count):
            p, j = used[h]
            ready[p, j] = False
            w = amounts[p, j]
            scores = support[p, j]
            vals = sums[j]
            vals[0] += w * scores[0]
            vals[1] += w * scores[1]
            vals[2 + links[p, j, 3]] += w * scores[1]
            vals[4] += w * scores[2]
            vals[5] = max(vals[5], scores[3])
            vals[6] += w * scores[2] / max(1.0, scores[4])
            if scores[4] == 1:
                joint[j, 0] |= cover[p, j, 0]
                joint[j, 1] |= cover[p, j, 1]
                vals[8] += w * scores[1]
                if _count(cover[p, j, 0]) >= 5:
                    vals[10] += w * scores[1]
            vals[9] += w
        for j in range(KEEP):
            sums[j, 7] = 2 * math.sqrt(sums[j, 2] * sums[j, 3])
            if sums[j, 8]:
                u, v = _count(joint[j, 0]), _count(joint[j, 1])
                a = np.int32(graph.whole[slot, 5])
                b = np.int32(donor.whole[rows[j], 5])
                if u == a or v == b:
                    sums[j, 8] = 0
                else:
                    sums[j, 8] *= math.sqrt((u * v) / (a * b))
            for c in range(CHANNELS):
                out[k, c] = max(out[k, c], sums[j, c])


@njit(parallel=True, cache=True, nogil=True)
def _batch(ids, graph, index, donor, query, library, rows, aligned):
    out = np.zeros((len(ids), index.shape[1], CHANNELS), np.float32)
    for i in prange(len(ids)):
        u = ids[i]
        _owner(u, graph, index, donor, query[u], library, rows[u], aligned[u], out[i])
    return out


def measure(ids, graph, sites, archive, library, neighbors):
    """Apply to a signed role or an inference-time collection of drawings."""
    n, k = graph.index.shape
    rows, aligned = neighbors.rows, neighbors.assignments
    if (
        ids.ndim != 1
        or ids.dtype.kind != "i"
        or np.any(ids < 0)
        or np.any(ids >= n)
        or graph.values.shape != (n, PEAKS, 16)
        or sites.shape != (len(graph.whole), SITES, 8)
        or graph.hit_off.shape != (n * k + 1,)
        or graph.hit_off[-1] != len(graph.hits)
        or library.shape != (len(archive.sites), PEAKS, 16)
        or archive.peak_off.shape != (len(library) * PEAKS + 1,)
        or archive.peak_off[-1] != len(archive.hits)
        or rows.shape != (n, KEEP)
        or aligned.shape != (n, KEEP, PEAKS)
        or np.any(rows < -1)
        or np.any(rows >= len(library))
        or aligned.min() < -PEAKS
        or aligned.max() > PEAKS
    ):
        raise ValueError("unaligned query or donor occurrence")
    support = Graphs(sites, graph.whole, graph.cut_off, graph.cuts, graph.mask, graph.hit_off, graph.hits)
    donor = Graphs(
        archive.sites,
        archive.whole,
        archive.cut_off,
        archive.cuts,
        archive.mask,
        archive.peak_off,
        archive.hits,
    )
    return _batch(ids, support, graph.index, donor, graph.values, library, rows, aligned)
