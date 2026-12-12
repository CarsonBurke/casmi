"""Physical K2 incidence on the same carrier profiles as the raw K1 branch.

Call assign(virtual, inventory) for a precomputed catalogue or generated
drawings, or build(virtual, root=..., pin=...) for portable catalogue tiles.
A candidate lives on exactly the same virtual owner and slot as K1. For
each event isotope counts the parent heavy atoms retained by the product.
The complement receives the remainder. Measured peak tuples never move.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_match as match
from scripts.discovery import ion_two_cut_raw as raw
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as modal
from scripts.discovery.observed_sites import require


@dataclass(frozen=True, slots=True, eq=False)
class Inputs(k2.Inputs):
    isotope: np.ndarray | None = None


def _carrier(virtual):
    """Decode the chosen K1 assignment. No independent parent refitting."""
    offset, table, ids = modal.channels()
    source = virtual.source
    owner, choice = virtual.owner, virtual.channel
    require(
        owner.shape == (len(virtual.index),)
        and np.all((owner >= 0) & (owner < len(source.values)))
        and choice.shape == virtual.heavy.shape == virtual.values.shape[:2],
        "misaligned K1 channel",
    )
    initial = source.values[owner]
    declared = initial[:, :, 6].astype(np.int32)
    local = (choice & 15).astype(np.int32)
    require(
        np.all(declared == initial[:, :, 6])
        and np.all((declared >= 0) & (declared < len(offset) - 1))
        and np.all(local <= offset[declared + 1] - offset[declared]),
        "unknown precursor branch",
    )
    number = offset[declared] + np.maximum(local - 1, 0)
    initial[:, :, 6] = ids[number]
    expected = table[number, 5]
    require(
        np.array_equal(initial, virtual.values)
        and np.array_equal(expected, virtual.heavy)
        and np.all(expected <= 2),
        "wrong isotope or acquisition",
    )
    return table[number, 2], table[number, 4].astype(np.int16)


@njit(cache=True, nogil=True)
def _filter(index, off, hits, whole, cut_off, cuts, ring_off, ring, values, table, heavy, elements, retained):
    """In-place filter. Ordinary valence and atom availability already hold.

    C/Cl/Br/S labels must have their own atom on each side after adduction.
    Positive isotope counts never describe hydrogen.
    """
    final = np.zeros_like(off)
    n = 0
    for slot, draw in enumerate(index.ravel()):
        owner = slot // index.shape[1]
        for pos in range(off[slot], off[slot + 1]):
            peak = hits[pos, 0]
            labels = heavy[owner, peak]
            if labels:
                element = elements[owner, peak]
                if element < 0 or element == 1 or element >= 16:
                    raise ValueError("unsupported isotope")
                k = 8 + element
                total = np.int32(whole[draw, k])
                code = hits[pos, 1]
                mode = code >> 5
                i, j = hits[pos, 2], hits[pos, 3]
                if mode < 2:
                    a = np.int32(cuts[cut_off[draw] + i, k])
                    b = np.int32(cuts[cut_off[draw] + j, k])
                else:
                    a = np.int32(ring[ring_off[draw] + i, k])
                    b = np.int32(ring[ring_off[draw] + j, k])
                product = total - a - b if mode == 1 else total - a + b if mode == 3 else a - b
                added = table[int(values[owner, peak, 6]), element]
                if code & 16:
                    product += added
                if product < retained or total + added - product < labels - retained:
                    continue
            if n != pos:
                for w in range(8):
                    hits[n, w] = hits[pos, w]
            n += 1
        final[slot + 1] = n
    return final, hits[:n]


@njit(cache=True, inline="always")
def _pair(x):
    # The matcher visits the larger local id first in the outer loop. An
    # internally nested bridge can then orient that pair either way.
    i, j = np.int32(x[2]), np.int32(x[3])
    mode = x[1] >> 5
    return ((mode >= 2) << 17) | (max(i, j) << 9) | (min(i, j) << 1) | (mode == 3)


@njit(cache=True, nogil=True)
def _merge(offsets, hits):
    """Stable three-way merge within each physical offer, including ring reversals."""
    length = 0
    for k in range(3):
        length += len(hits[k])
    if length >= 2**31:
        raise ValueError("isotope span overflow")
    final = np.zeros_like(offsets[0])
    out = np.empty((length, 8), np.uint8)
    counts = np.empty(length, np.uint8)
    cursor = np.zeros(3, np.int32)
    n = 0
    for slot in range(len(final) - 1):
        if cursor[1] == offsets[1][slot + 1] and cursor[2] == offsets[2][slot + 1]:
            for pos in range(cursor[0], offsets[0][slot + 1]):
                for d in range(8):
                    out[n, d] = hits[0][pos, d]
                counts[n] = 0
                n += 1
            cursor[0] = offsets[0][slot + 1]
        else:
            while True:
                chosen = -1
                best = 1 << 22
                for k in range(3):
                    if cursor[k] < offsets[k][slot + 1]:
                        value = _pair(hits[k][cursor[k]])
                        if value < best:
                            best = value
                            chosen = k
                if chosen < 0:
                    break
                for d in range(8):
                    out[n, d] = hits[chosen][cursor[chosen], d]
                counts[n] = chosen
                cursor[chosen] += 1
                n += 1
        final[slot + 1] = n
    if n != length:
        raise ValueError("incomplete isotope merge")
    return final, out, counts


def _events(virtual, inventory, index):
    raw._validate(virtual, inventory)
    require(
        virtual.index.shape == index.shape and np.all((index == 0) | (index == virtual.index)),
        "crossed virtual positions",
    )
    shifts, elements = _carrier(virtual)
    table = bridge.carriers()
    active = np.any(index > 0, axis=1)
    offsets = []
    hits = []
    heavy = virtual.heavy
    for retained in range(3):
        # Compact across virtual rows on sparse delta and isotope passes.
        take = np.flatnonzero(active & (np.max(heavy, axis=1) >= retained))
        if not len(take):
            offsets.append(np.zeros(index.size + 1, np.int32))
            hits.append(np.empty((0, 8), np.uint8))
            continue
        trial = virtual.values[take]
        labels = heavy[take]
        adjust = labels >= max(1, retained)
        if retained:
            trial[:, :, 0][~adjust] = 0
        if adjust.any():
            total = shifts[take][adjust]
            product = total * retained / labels[adjust]
            trial[:, :, 0][adjust] -= product
            trial[:, :, 1][adjust] -= total - product
            np.maximum(trial[:, :, 0], 0.0, out=trial[:, :, 0])
        reduced = index[take]
        hint = max(1, (8 if retained else 96) * np.count_nonzero(reduced) // reduced.size)
        off, records = match.block(reduced, trial, virtual, inventory, table, hint=hint)
        if adjust.any():
            off, records = _filter(
                reduced,
                off,
                records,
                virtual.whole,
                virtual.cut_off,
                virtual.cuts,
                inventory.ring_off,
                inventory.ring,
                trial,
                table,
                labels,
                elements[take],
                retained,
            )
        expanded = np.zeros(index.size + 1, np.int32)
        expanded[1:].reshape(index.shape)[take] = np.diff(off).reshape(reduced.shape)
        expanded.cumsum(dtype=np.int32, out=expanded)
        require(expanded[-1] == len(records), "incomplete channel span")
        offsets.append(expanded)
        hits.append(records)
    if not len(hits[1]) and not len(hits[2]):
        return offsets[0], hits[0], np.zeros(len(hits[0]), np.uint8)
    return _merge(tuple(offsets), tuple(hits))


def _wrap(virtual, inventory, off, hits, isotope, pin=""):
    require(
        off.shape == (virtual.index.size + 1,)
        and off[0] == 0
        and off[-1] == len(hits) == len(isotope)
        and np.all(off[:-1] <= off[1:])
        and not np.any(np.diff(off)[virtual.index.ravel() == 0]),
        "wrong K2 observation order",
    )
    return Inputs(
        inventory.ring_off,
        inventory.ring,
        inventory.group,
        inventory.exposure,
        off,
        hits,
        role=getattr(virtual, "role", "observed"),
        menu=getattr(virtual, "menu", ""),
        bridge=getattr(virtual, "sha256", ""),
        sha256=pin,
        isotope=isotope,
    )


def assign(virtual, inventory):
    """K1 virtual owner table and cached physical K2 inventory → K2 model inputs."""
    return _wrap(virtual, inventory, *_events(virtual, inventory, virtual.index))


def build(virtual, *, root=raw.ROOT, pin=raw.PIN, stats=None):
    """Portable catalogue inference using native graph tiles."""
    return assign(virtual, raw.inventory(virtual, cached=False, root=root, pin=pin, stats=stats))


def load(role, policy, bridge=None):
    """Authenticated raw evidence for historical and prospective development panels."""
    from scripts.discovery import observed_two_channel_issue

    return observed_two_channel_issue.load(role, policy, bridge)
