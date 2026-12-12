"""Project new physical FIT molecules once for K1, K2 and local site features.

Rows already represented on the original FIT menu never enter the graph
reader. For the others, gather short ordered MolStore prefixes just once
for both event types. Atom and edge columns come from signed native tiles.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numba import njit

from casmi.compile_cache import grant
from casmi.molstore import mol_cache
from scripts.discovery import ion_bridge_graph as graph
from scripts.discovery import ion_bridge_source as source
from scripts.discovery import ion_two_cut_build, ion_two_cut_cache, observed_sites, rel_sites
from scripts.discovery.refit_model_data import require


@dataclass(frozen=True, slots=True)
class Masks:
    row: np.ndarray
    cuts: np.ndarray
    fragment: dict


@njit(cache=True, nogil=True)
def _degrees(mol, starts, features):
    counts = np.empty(len(mol), np.int32)
    for i, s in enumerate(mol):
        n = 0
        for p in range(starts[s], starts[s + 1]):
            n += features[p, 2] == 0
        counts[i] = n
    return counts


def bounds(rows, frag):
    """Sort by physical mask offset, retaining at most the K1+K2 prefix."""
    cached = np.flatnonzero(rows >= 0)
    sorted_rows = cached[rows[cached].argsort(kind="stable")]
    ids = rows[sorted_rows]
    local = np.full(len(rows), -1, np.int32)
    local[sorted_rows] = np.arange(len(ids), dtype=np.int32)
    links = frag["bond_off"]
    bridges = _degrees(ids, links, frag["bond_feat"]).astype(np.int64)
    ring = links[ids + 1] - links[ids] - bridges
    atoms = frag["atom_off"][ids + 1] - frag["atom_off"][ids]
    first = frag["frag_off"][ids]
    length = frag["frag_off"][ids + 1] - first
    # No K2 coordinates are needed for acyclic graphs.
    k1 = 1 + 2 * bridges
    k2 = np.where(ring < 2, 0, bridges * (bridges - 1) // 2 + ring * (ring - 1))
    used = np.minimum(length, k1 + k2)
    require((used > 0).all() and (ring >= 0).all() and (atoms <= 128).all(), "invalid physical cache span")
    return local, k1, first, np.r_[np.int64(0), np.cumsum(used, dtype=np.int64)], atoms > 64


def masks(stage, sid, stats):
    begin = perf_counter()
    store = mol_cache()
    frag = store.columns()
    labels = source._locations(sid, store, frag)
    local, k1, first, off, wide = bounds(labels, frag)
    found = perf_counter()
    out = dict(frag_off=off)
    issued = 0
    if len(first):
        issued = source._staged(stage, first, off, wide, frag)
    for field in ("frag_lo", "frag_hi"):
        out[field] = (
            np.asarray(np.memmap(stage / field, np.uint64, "r")) if issued else np.empty(0, np.uint64)
        )
    stats.update(
        cached=len(first),
        wide=int(wide.sum()),
        words=int(off[-1]),
        source_bytes=issued,
        locate_s=found - begin,
        stage_s=perf_counter() - found,
    )
    return Masks(local, k1, out)


def companion(local, cache, inventory):
    frag = cache.fragment
    row = np.full(len(local), -1, np.int32)
    ids = np.flatnonzero((local >= 0) & (inventory.whole[:, 0] == 0))
    p = local[ids]
    if not len(p):
        return ion_two_cut_cache.Prefix.empty(len(local))
    require(np.array_equal(1 + 2 * np.diff(inventory.cut_off)[ids], cache.cuts[p]), "cache K1 span disagrees")
    bound = np.empty(2 * len(p), np.int64)
    bound[::2] = frag["frag_off"][p] + cache.cuts[p]
    bound[1::2] = frag["frag_off"][p + 1]
    require((bound[::2] <= bound[1::2]).all(), "truncated physical mask prefix")
    row[ids] = 2 * np.arange(len(ids), dtype=np.int32)
    return ion_two_cut_cache.Prefix(row, bound, frag["frag_lo"], frag["frag_hi"])


def inventory(cols, local, fragment):
    """Recover false bridge flags only after a verified geometry discrepancy."""
    seq = np.arange(len(local), dtype=np.int32)
    try:
        first, _ = graph._part(seq, local, cols, fragment, False)
    except ValueError as exc:
        if str(exc) not in (
            "K1 membership and physical endpoints disagree",
            "inconsistent bridge count",
            "short K1 prefix",
            "bad MolStore K1 complement pair",
        ):
            raise
        from scripts.discovery.trajectory_ladder_raw import _ring_flags

        bo = cols["bond_off"]
        bond = cols["bond"]
        feat = cols["bond_feat"]
        corrected = _ring_flags(cols["atom_off"], bo, bond, feat)
        invalid = np.flatnonzero(corrected[:, 2] != feat[:, 2])
        require(
            len(invalid) > 0 and (feat[invalid, 2] == 0).all() and (corrected[invalid, 2] == 1).all(),
            "cached bridge failure unexplained by native connectivity",
        )
        row = np.searchsorted(bo[1:], invalid, side="right")
        witness = np.column_stack([row, invalid - bo[row], bond[invalid], feat[invalid, 0]]).astype(np.int32)
        # An invalid bridge shifts all following K1 and K2 mask offsets.
        local = local.copy()
        local[row] = -1
        corrected.flags.writeable = False
        cols = dict(cols, bond_feat=corrected)
        first, _ = graph._part(seq, local, cols, fragment, False)
        return first, cols, local, witness
    return first, cols, local, np.empty((0, 5), np.int32)


def native(cols, cache, span):
    from scripts.discovery import fit_routes_two_graph

    first, fixed, local, witness = inventory(cols, cache.row[span], cache.fragment)
    prefix = companion(local, cache, first)
    second = fit_routes_two_graph.native(fixed, first.whole, first.cut_off, prefix=prefix)
    seq = np.arange(len(local), dtype=np.int32)
    sites = np.empty((len(local), rel_sites.SITES, rel_sites.WIDTH), np.uint8)
    rel_sites._gather(seq, seq, fixed["status"], *(fixed[k] for k in ion_two_cut_build.ARGS), sites)
    return span, first, sites, second, witness


def parallel(fn, items):
    """Submit in bounded native chunks. Deliver in physical order."""
    workers = min(grant(), 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for item in items:
            pending.append(pool.submit(fn, item))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def portions(sid, cache):
    def part(item):
        span, cols = item
        return native(cols, cache, span)

    yield from parallel(part, observed_sites.ordered(ion_two_cut_build.ROOT, sid, ion_two_cut_build.PIN))


def addresses(old, sid):
    slots = np.minimum(np.searchsorted(old, sid), len(old) - 1).astype(np.int32)
    slots[old[slots] != sid] = -1
    return slots


@njit(cache=True, nogil=True)
def _copy(order, offsets, cuts, mask, slots, outside, features, words):
    for i, r in enumerate(order):
        target = outside[slots[i]]
        for j in range(offsets[r], offsets[r + 1]):
            for k in range(24):
                features[target, k] = cuts[j, k]
            words[target, 0] = mask[j, 0]
            words[target, 1] = mask[j, 1]
            target += 1


def interleave(old, sites, existing, part, new_sites):
    """Interleave canonical addresses, preserving raw atom order in both sources."""
    reused = np.flatnonzero(existing >= 0)
    fresh = np.flatnonzero(existing < 0)
    order = existing[reused]
    require(len(fresh) == len(part.whole), "novel physical axis length changed")
    whole = np.empty((len(existing), 24), np.uint8)
    combined = np.empty((len(existing), 48, 8), np.uint8)
    lengths = np.empty(len(existing), np.int32)
    whole[reused], whole[fresh] = old.whole[order], part.whole
    combined[reused], combined[fresh] = sites[order], new_sites
    lengths[reused] = old.cut_off[order + 1] - old.cut_off[order]
    lengths[fresh] = np.diff(part.cut_off)
    off = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
    cuts = np.empty((off[-1], 24), np.uint8)
    mask = np.empty((off[-1], 2), np.uint64)
    _copy(order, old.cut_off, old.cuts, old.mask, reused, off, cuts, mask)
    _copy(np.arange(len(fresh), dtype=np.int32), part.cut_off, part.cuts, part.mask, fresh, off, cuts, mask)
    return graph.Inventory(whole, off, cuts, mask), combined


def empty():
    return graph.Inventory(
        np.empty((0, 24), np.uint8),
        np.zeros(1, np.int32),
        np.empty((0, 24), np.uint8),
        np.empty((0, 2), np.uint64),
    ), np.empty((0, 48, 8), np.uint8)
