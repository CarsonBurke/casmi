"""Route the paired ladder likelihood from an arbitrary measured inventory.

A tile interleaves catalogue draws shared by many overlapping owner/formula
intervals. Each route resolves a precursor convention once per acquisition,
before looking at product evidence. Its active interval can have holes from
identity removal. The outputs preserve the original dense physical addresses.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from numba import njit

from scripts.discovery import (
    ion_bridge_match as match,
)
from scripts.discovery import (
    observed_bridge as bridge,
)
from scripts.discovery import (
    observed_bridge_channel as channel,
)
from scripts.discovery import (
    trajectory_ladder as op,
)
from scripts.discovery import (
    trajectory_ladder_marks as marks,
)
from scripts.discovery.refit_model_data import require


class Profiles(NamedTuple):
    values: np.ndarray
    heavy: np.ndarray
    shift: np.ndarray
    element: np.ndarray


class Evidence(NamedTuple):
    position: np.ndarray
    source: np.ndarray
    off: np.ndarray
    hits: np.ndarray
    isotope: np.ndarray


def profiles(values, formula, owners, groups):
    """Resolve carrier and isotope state on the active physical routes only."""
    counts = np.bincount(owners, minlength=len(values))
    end = counts.cumsum()
    first = end - counts
    require(
        len(owners) > 0
        and len(owners) == len(groups)
        and np.array_equal(owners, np.repeat(np.arange(len(values)), counts))
        and (groups >= 0).all()
        and (groups < len(formula)).all(),
        "unordered raw owners or unknown formula",
    )
    # Bucketing limits virtual padding even for an extremely ambiguous owner.
    order = np.floor(np.log2(np.maximum(1, counts))).astype(np.int32)
    result = []
    assignment = np.full(len(groups), -1, np.int32)
    start = 0
    for b in np.unique(order):
        same = np.flatnonzero((order == b) & (counts > 0))
        for chunk in range(0, len(same), 64):
            q = same[chunk : chunk + 64]
            offset = np.arange(counts[q].max())
            live = offset[None, :] < counts[q, None]
            loc = (first[q, None] + offset)[live]
            composition = formula[groups[loc]]
            require(np.all((composition >= 0) & (composition <= 255)), "formula overflow")
            whole = np.zeros((1 + len(loc), 24), np.uint8)
            whole[1:, 8:] = composition
            index = np.zeros(live.shape, np.int32)
            index[live] = np.arange(1, 1 + len(loc), dtype=np.int32)
            obj = SimpleNamespace(values=values[q], whole=whole, index=index)
            owner, pos, _, x, _, heavy, shift, element = channel._profile(obj)
            row = np.nonzero(pos >= 0)[0]
            target = index.ravel()[pos[pos >= 0]] - 1
            require(np.all(q[owner[row]] == owners[loc[target]]), "crossed profile")
            assignment[loc[target]] = start + row
            result.append(Profiles(x, heavy, shift, element))
            start += len(x)
    require((assignment >= 0).all(), "missing measured route")
    return assignment, Profiles(*(np.concatenate(p) for p in zip(*result, strict=True)))


@njit(cache=True, nogil=True)
def addresses(routes, rows, excluded, tile):
    """Split the union physical axis only at exclusions or native tile boundaries.

    routes = (virtual owner, first union row, exclusive end, output, visible count).
    Output intervals inherit physical order within each raw query and group.
    """
    count = 0
    result = np.empty((0, 5), np.int32)
    for iteration in range(2):
        count = 0
        for i in range(len(routes)):
            q, start, stop, out, size = routes[i]
            j = np.searchsorted(excluded, start)
            p = start
            done = 0
            while p < stop:
                if j < len(excluded) and excluded[j] == p:
                    p += 1
                    j += 1
                    continue
                block = rows[p] // tile
                limit = (block + 1) * tile
                b = min(excluded[j], stop) if j < len(excluded) else stop
                if rows[b - 1] >= limit:
                    b = np.searchsorted(rows, limit)
                if iteration:
                    result[count] = (block, q, p, b - p, out + done)
                count += 1
                done += b - p
                p = b
            if done != size:
                raise ValueError("a route missed or gained an excluded drawing")
        if not iteration:
            result = np.empty((count, 5), np.int32)
    return result


@njit(cache=True, nogil=True)
def _merge(slot, new_start, new_code, new_sig, old_start, old_code, old_sig):
    """Compact two prefix codebooks in first native appearance order.

    A negative input points at an immutable, previously signed drawing.
    The old receiver compressed complete formula intervals. Native order
    therefore makes each formula's signature interval contiguous.
    """
    start = np.zeros(len(slot) + 1, np.int32)
    left, right = len(old_code), 0
    for j, x in enumerate(slot):
        if x < 0:
            left = min(left, old_start[-1 - x])
            right = max(right, old_start[-x])
            n = old_start[-x] - old_start[-1 - x]
        else:
            n = new_start[x + 1] - new_start[x]
        start[j + 1] = start[j] + n
    lo, hi = 0, 0
    if right > left:
        lo, hi = old_code[left:right].min(), old_code[left:right].max() + 1
    if hi - lo > 128 * 65536:
        raise ValueError("nonlocal cached signature range")
    cache = np.full(hi - lo + len(new_sig), -1, np.int32)
    code = np.empty(start[-1], np.int32)
    signature = np.empty((min(len(cache), len(code)), 7), np.uint64)
    used = 0
    for j, x in enumerate(slot):
        for local in range(start[j + 1] - start[j]):
            if x < 0:
                raw = old_code[old_start[-1 - x] + local]
                k = raw - lo
            else:
                raw = new_code[new_start[x] + local]
                k = hi - lo + raw
            if cache[k] == -1:
                for t in range(7):
                    signature[used, t] = old_sig[raw, t] if x < 0 else new_sig[raw, t]
                cache[k] = used
                used += 1
            code[start[j] + local] = cache[k]
    return start, code, signature[:used].view(np.uint8)


def merge(slot, fresh, previous):
    if (slot >= 0).all():
        require(np.array_equal(slot, np.arange(len(slot))), "misaligned fresh drawing")
        return fresh
    require(
        int(slot.min()) >= 1 - len(previous.start) and int(slot.max()) < len(fresh.start) - 1,
        "misaligned cached drawing",
    )
    return op.Inventory(
        *_merge(
            slot,
            fresh.start,
            fresh.code,
            fresh.signature.view(np.uint64),
            previous.start,
            previous.code,
            previous.signature.view(np.uint64),
        )
    )


@njit(cache=True, nogil=True)
def _direct(x, heavy, shift, element, mass, table):
    """Equivalent to channel._events on the contiguous one-cut signatures."""
    n = len(mass)
    off = np.arange(n + 1, dtype=np.int32)
    ix = off[None, :-1]
    limit = int(heavy.max())
    if not limit:
        ptr, value = match._match(ix, x, off, mass[:, :24], mass[:, 24:48], table, max(16, 2 * n))
        return ptr, value, np.zeros(len(value), np.uint8)
    total = np.zeros(n + 1, np.int32)
    parts = []
    for retained in range(limit + 1):
        trial = x.copy()
        for j in range(x.shape[1]):
            atoms = heavy[0, j]
            if atoms >= max(1, retained):
                product = shift[0, j] * retained / atoms
                trial[0, j, 0] = max(0.0, x[0, j, 0] - product)
                trial[0, j, 1] = x[0, j, 1] - (shift[0, j] - product)
            elif retained:
                trial[0, j, 0] = 0
        ptr, value = match._match(ix, trial, off, mass[:, :24], mass[:, 24:48], table, max(16, 2 * n))
        ptr, value = channel._feasible(
            ix, ptr, value, mass[:, 24:48], off, mass[:, :24], x, table, heavy, element, retained
        )
        total += ptr
        parts.append((ptr, value))
    values = np.empty((total[-1], 8), np.uint8)
    isotope = np.empty(total[-1], np.uint8)
    cursor = total.copy()
    for retained in range(limit + 1):
        channel._scatter(parts[retained][0], parts[retained][1], cursor, values, isotope, retained)
    return total, values, isotope


@njit(cache=True, nogil=True)
def _check(a, n, out, idx, alias, lo, ptr, data, isotope, expected):
    """Compare retained-state-major old order with cut-major indexed order."""
    start, code = idx.start, idx.code
    j = np.searchsorted(expected.position, out)
    count = events = 0
    while j < len(expected.position) and expected.position[j] < out + n:
        draw = a + expected.position[j] - out
        source = expected.source[j]
        k, end = expected.off[source], expected.off[source + 1]
        count += 1
        for h in range(3):
            for t in range(start[draw], start[draw + 1]):
                m = alias[code[t]] - lo
                for z in range(ptr[m], ptr[m + 1]):
                    if isotope[z] != h:
                        continue
                    if k >= end or expected.isotope[k] != h:
                        raise ValueError("different retained heavy state")
                    for p in range(8):
                        v = (t - start[draw]) if p == 1 else data[z, p]
                        if v != expected.hits[k, p]:
                            raise ValueError("different raw transition")
                    k += 1
                    events += 1
        if k != end:
            raise ValueError("missing raw transition")
        j += 1
    return count, events


class Prefix(NamedTuple):
    start: np.ndarray
    code: np.ndarray


@njit(cache=True, nogil=True)
def _compute(routes, idx, alias, mass, virtual, expected, table):
    """Assign every live interval without materializing a slot × peak array."""
    nm = 0
    size = 0
    bounds = np.empty((len(routes), 2), np.int32)
    for i, row in enumerate(routes):
        a, n = row[1], row[2]
        lo, hi = len(mass), -1
        for j in range(idx.start[a], idx.start[a + n]):
            key = alias[idx.code[j]]
            lo = min(lo, key)
            hi = max(hi, key)
        if hi == -1:
            lo = 0
        bounds[i] = (lo, hi + 1)
        nm += hi + 1 - lo
        size += n
    memory = np.empty((nm, 2, marks.DIM), np.uint8)
    off = np.zeros(nm + 1, np.int32)
    hits = np.empty((max(2 * nm, 16), 8), np.uint8)
    entry = np.empty((len(routes), 5), np.int32)
    counts = np.zeros(size, np.uint16)
    slots = written = keybase = ladders = physical = expanded = verified = original = 0
    for i, row in enumerate(routes):
        owner, a, n, out = row
        lo, hi = bounds[i]
        entry[i] = (owner, a, n, out, np.int32(keybase - lo))
        x = virtual.values[owner : owner + 1]
        subset = mass[lo:hi]
        ptr, data, isotope = _direct(
            x,
            virtual.heavy[owner : owner + 1],
            virtual.shift[owner : owner + 1],
            virtual.element[owner : owner + 1],
            subset,
            table,
        )
        if len(subset):
            pair_off, pairs = op._pairs(subset, x[0])
            memory[keybase : keybase + len(subset)] = marks._moments(pair_off, pairs, x[0])
            ladders += len(pairs)
        for t in range(n):
            h = 0
            for j in range(idx.start[a + t], idx.start[a + t + 1]):
                k = alias[idx.code[j]] - lo
                h += ptr[k + 1] - ptr[k]
            if h > 65535:
                raise ValueError("candidate hit overflow")
            counts[slots + t] = h
            expanded += h
        checked, events = _check(a, n, out, idx, alias, lo, ptr, data, isotope, expected)
        verified += checked
        original += events
        while written + len(data) > len(hits):
            hits = match._grow(hits)
        hits[written : written + len(data)] = data
        off[keybase : keybase + len(ptr)] = written + ptr
        written += len(data)
        keybase += len(subset)
        slots += n
        physical += idx.start[a + n] - idx.start[a]
    return entry, counts, off, hits[:written], memory, (ladders, physical, expanded, verified, original)


def project(index, routes, virtual, expected):
    require(
        len(routes) > 0
        and routes.dtype == np.int32
        and routes.shape == (len(routes), 4)
        and np.all(routes >= 0)
        and np.all(routes[:, 0] < len(virtual.values))
        and np.all(routes[:, 2] > 0)
        and np.all(routes[:, 1] + routes[:, 2] < len(index.start)),
        "unsupported raw addresses",
    )
    alias, mass = marks.mass_groups(index.signature)
    idx = Prefix(index.start, index.code)
    e, n, off, hits, moments, counts = _compute(
        routes, idx, alias, mass, virtual, expected, bridge.carriers()
    )
    arrays = dict(
        cut_off=index.start[1:],
        code=index.code,
        signature=index.signature,
        mass=alias,
        entry=e,
        hit_count=n,
        hit_off=off[1:],
        hits=hits,
        moments=moments,
    )
    stats = dict(zip(("ladder", "physical", "marks", "verified", "direct"), counts, strict=True))
    return arrays, stats


@njit(cache=True, nogil=True)
def _ring_flags(ao, bo, bond, feature):
    """Deleting one undirected bond is a cut iff its endpoints become disconnected."""
    corrected = feature.copy()
    for i in range(len(ao) - 1):
        n = ao[i + 1] - ao[i]
        a, b = bo[i], bo[i + 1]
        edges = bond[a:b]
        adj = op.bridge.fragments._adjacency(n, edges[:, 0], edges[:, 1])
        for j in range(a, b):
            u, v = bond[j]
            x = np.uint64(1) << np.uint64(v & 63)
            y = np.uint64(1) << np.uint64(u & 63)
            adj[u, v >> 6] ^= x
            adj[v, u >> 6] ^= y
            lo, hi = op.bridge.fragments._flood(adj, u)
            corrected[j, 2] = op.bridge._inside(lo, hi, v)
            adj[u, v >> 6] ^= x
            adj[v, u >> 6] ^= y
    return corrected


def inventory(columns):
    """Keep native atom features. Recheck flags only on a certified endpoint failure."""
    try:
        return *op.inventory(columns), np.empty((0, 5), np.int32)
    except ValueError as exc:
        if str(exc) not in ("K1 membership and physical endpoints disagree", "inconsistent bridge count"):
            raise
    bo = columns["bond_off"]
    bond, feat = columns["bond"], columns["bond_feat"]
    corrected = _ring_flags(columns["atom_off"], bo, bond, feat)
    corrected.setflags(write=False)
    bad = np.flatnonzero(corrected[:, 2] != feat[:, 2])
    require(len(bad) > 0 and (feat[bad, 2] == 0).all(), "unexplained bridge discrepancy")
    row = np.searchsorted(bo[1:], bad, side="right")
    witnesses = np.column_stack((row, bad - bo[row], bond[bad], feat[bad, 0])).astype(np.int32)
    # Preserve native site features; only the topological cut set changes.
    seq = np.arange(len(bo) - 1, dtype=np.int32)
    sites = np.empty((len(seq), op.rel_sites.SITES, op.rel_sites.WIDTH), np.uint8)
    op.rel_sites._gather(
        seq, seq, columns["status"], columns["atom_off"], columns["atom"], bo, bond, feat, sites
    )
    inv, _ = op.bridge._part(
        seq, np.full(len(seq), -1, np.int32), dict(columns, bond_feat=corrected), None, False
    )
    return inv, sites, witnesses
