"""Condition every ion of a raw offer on one coherent precursor channel.

The virtual reader sees one row per distinct parent-channel profile on an
owner's menu. Every retained slot maps to exactly one virtual position. Only
the interpretation of the adduct changes in .values. The measured m/z, loss,
precursor m/z, acquisition and power stay as measured.

channel[v,p] holds search.channels(original_adduct) ordinal + 1, or zero
when no parent channel fits. Bit 4 marks ambiguous assignments, bit 5 marks
distinct admitted carriers. For unsupported peaks keep the observed tuple
and its original matching convention. isotope[h] is the number of selected
parent heavy atoms retained on the product by that event. Restore individual
corrections to their original menus before any cross-candidate normalization.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from casmi import chem
from casmi.inverse import observed_search as search
from casmi.inverse import observed_search_lattice as lattice
from scripts.discovery import observed_bridge as bridge
from scripts.discovery.observed_sites import require


@dataclass(frozen=True, slots=True, eq=False)
class Conditional:
    source: object
    owner: np.ndarray
    position: np.ndarray
    index: np.ndarray
    values: np.ndarray
    channel: np.ndarray
    heavy: np.ndarray
    isotope: np.ndarray
    hit_off: np.ndarray
    hits: np.ndarray

    def __getattr__(self, name):
        if name in ("sites", "whole", "sid", "cuts", "cut_off", "mask", "menu", "role", "policy", "sha256"):
            return getattr(self.source, name)
        raise AttributeError(name)

    def restore(self, delta):
        """Scatter scalar corrections on the trailing virtual axes. Original padding is zero."""
        require(tuple(delta.shape[-2:]) == self.position.shape, "wrong virtual score axis")
        live = self.position >= 0
        original = self.position[live]
        require(
            np.array_equal(np.sort(original), np.flatnonzero(self.source.index)),
            "incomplete or duplicated virtual projection",
        )
        shape = (*delta.shape[:-2], *self.source.index.shape)
        if not isinstance(delta, np.ndarray):
            import torch

            require(torch.is_tensor(delta), "expected array or tensor scores")
            keep = torch.as_tensor(live, device=delta.device)
            src = delta[..., keep]
            require(bool(torch.isfinite(src).all()), "nonfinite live correction")
            out = delta.new_zeros(shape)
            out.flatten(-2)[..., torch.as_tensor(original, device=delta.device, dtype=torch.long)] = src
            return out
        src = delta[..., live]
        require(np.isfinite(src).all(), "nonfinite live correction")
        out = np.zeros(shape, dtype=delta.dtype)
        out.reshape(*delta.shape[:-2], -1)[..., original] = src
        return out


@lru_cache(maxsize=1)
def channels():
    offset, table = lattice.assignments(bridge.ADDUCTS)
    names = bridge.ADDUCTS
    ids = np.array([names.index(c.adduct) for key in names for c in search.channels(key)], np.int16)
    require(
        len(ids) == len(table)
        and np.diff(offset).max() < 16
        and np.all(table[:, 0] == 1)
        and np.all(np.abs(table[:, 1]) == 1)
        and np.all(table[:, 5] <= 2)
        and np.all(table[:, 7:] == bridge.carriers()[ids, :16]),
        "incompatible raw precursor convention",
    )
    return offset, table, ids


@njit(cache=True)
def _axis(values):
    # The retrieval rule shares a carrier variable for repeated observations
    # of the same (pmz,adduct), even across energies.
    columns = np.zeros(values.shape[:2], np.int16)
    start = np.zeros_like(columns)
    count = np.zeros(len(values), np.int16)
    for q, row in enumerate(values):
        for p, peak in enumerate(row):
            if peak[0] == 0:
                continue
            a = int(peak[6])
            if not 0 <= a < 22 or a != peak[6]:
                raise ValueError("invalid declared carrier")
            used = count[q]
            j = 0
            while j < used:
                other = row[start[q, j]]
                if peak[2] == other[2] and peak[6] == other[6]:
                    break
                j += 1
            if j == used:
                start[q, j] = p
                count[q] += 1
            columns[q, p] = j
    return columns, start, count


@njit(cache=True, nogil=True)
def _resolve(index, whole, values, start, count, off, table, ids):
    choice = np.zeros((len(index), index.shape[1], max(1, int(count.max()))), np.uint8)
    for i in range(len(index)):
        for j, mol in enumerate(index[i]):
            if not mol:
                continue
            inventory = whole[mol, 8:]
            mass = bridge.match._mass(whole[mol], 8)
            for c in range(count[i]):
                p = start[i, c]
                pmz = np.float64(values[i, p, 2])
                ad = int(values[i, p, 6])
                best = -np.inf
                best_choice = 0
                eligible = 0
                shared = -1
                distinct = False
                for k in range(off[ad], off[ad + 1]):
                    row = table[k]
                    shift, delta = row[2], row[3] - row[1] * chem.ELECTRON
                    center = pmz - delta - shift
                    if abs(center - mass) > max(0.004, 20e-6 * center):
                        continue
                    if row[5] > 0 and inventory[int(row[4])] + row[7 + int(row[4])] < row[5]:
                        continue
                    valid = True
                    for e in range(16):
                        valid = valid and inventory[e] + row[7 + e] >= 0
                    if not valid:
                        continue
                    eligible += 1
                    if shared >= 0 and shared != ids[k]:
                        distinct = True
                    shared = ids[k]
                    # Same Student-t (df 4, scale 2ppm) and channel prior
                    # as the search. No product information in this choice.
                    z = (center - mass) / max(1e-9, 4e-6 * (mass + delta + shift))
                    logp = row[6] - 2.5 * np.log1p(z * z)
                    if logp > best:
                        best = logp
                        best_choice = k - off[ad] + 1
                choice[i, j, c] = best_choice + 16 * (eligible > 1) + 32 * distinct
    return choice


def _pack(index, choice):
    owners = []
    positions = []
    assignments = []
    width = index.shape[1]
    for i, row in enumerate(index):
        live = np.flatnonzero(row)
        if not len(live):
            owners.append(i)
            assignments.append(choice[i, 0])
            positions.append(np.full(width, -1, np.int32))
            continue
        group, back = np.unique(choice[i, live], axis=0, return_inverse=True)
        back = back.ravel()
        slots = np.full((len(group), width), -1, np.int32)
        order = np.argsort(back, kind="stable")
        lengths = np.bincount(back, minlength=len(group))
        col = np.arange(len(live)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        slots[back[order], col] = i * width + live[order]
        owners.extend([i] * len(group))
        positions.extend(slots)
        assignments.extend(group)
    owner = np.asarray(owners, np.int32)
    position = np.asarray(positions, np.int32)
    live = position >= 0
    require(
        np.array_equal(np.sort(position[live]), np.flatnonzero(index))
        and np.array_equal((position[live] // width), np.broadcast_to(owner[:, None], position.shape)[live]),
        "crossed virtual owner or position",
    )
    out = np.zeros_like(position)
    out[live] = index.ravel()[position[live]]
    return owner, position, out, np.asarray(assignments, np.uint8)


def _profile(raw):
    values = raw.values
    columns, start, count = _axis(values)
    offset, table, ids = channels()
    choice = _resolve(raw.index, raw.whole, values, start, count, offset, table, ids)
    owner, position, index, selected = _pack(raw.index, choice)
    row = np.arange(len(owner))[:, None]
    channel = selected[row, columns[owner]]
    adjusted = values[owner].copy()
    valid = adjusted[:, :, 0] > 0
    channel[~valid] = 0
    local = np.int32(channel & 15)
    parent = adjusted[:, :, 6].astype(np.int32)
    number = offset[parent] + np.maximum(local - 1, 0)
    adjusted[:, :, 6] = ids[number]
    # Unresolved active tuples and padding retain the declared code.
    heavy = table[number, 5].astype(np.uint8)
    shift = table[number, 2]
    element = table[number, 4].astype(np.int16)
    require(
        np.all(adjusted[:, :, 7] == values[owner, :, 7]) and not heavy[~valid].any(),
        "inconsistent virtual precursor",
    )
    return owner, position, index, adjusted, channel, heavy, shift, element


@njit(cache=True, nogil=True)
def _feasible(index, off, hits, whole, cut_off, cuts, values, carriers, heavy, element, retained):
    # The base matcher already checks ordinary neutral counts, including
    # H transfer. Heavy C/Cl/Br/S must also be present on the assigned side.
    dst = np.zeros_like(off)
    used = 0
    width = index.shape[1]
    for slot, mol in enumerate(index.ravel()):
        owner = slot // width
        for j in range(off[slot], off[slot + 1]):
            p = hits[j, 0]
            n = heavy[owner, p]
            if n:
                e = element[owner, p]
                code = int(values[owner, p, 6])
                part = np.int32(cuts[cut_off[mol] + hits[j, 1], 8 + e])
                total = np.int32(whole[mol, 8 + e])
                product = total - part if hits[j, 2] else part
                if hits[j, 3] & 8:
                    product += carriers[code, e]
                if product < retained or total + carriers[code, e] - product < n - retained:
                    continue
            if used != j:
                for k in range(8):
                    hits[used, k] = hits[j, k]
            used += 1
        dst[slot + 1] = used
    return dst, hits[:used]


@njit(cache=True, nogil=True)
def _scatter(src_off, events, dst_off, dst, counts, retained):
    for i in range(len(src_off) - 1):
        first = src_off[i]
        for j in range(first, src_off[i + 1]):
            at = dst_off[i] + (j - first)
            for k in range(8):
                dst[at, k] = events[j, k]
            counts[at] = retained
        dst_off[i] += src_off[i + 1] - first


def _events(index, values, raw, heavy, shift, element):
    limit = int(heavy.max())
    if not limit:
        off, hits = bridge.incidence(index, values, raw)
        return off, hits, np.zeros(len(hits), np.uint8)
    parts = []
    size = np.zeros(index.size, np.int64)
    for retained in range(limit + 1):
        trial = values.copy()
        active = heavy >= max(1, retained)
        if retained:
            trial[:, :, 0][~active] = 0
        total = shift[active]
        product = total * retained / heavy[active]
        trial[:, :, 0][active] -= product
        trial[:, :, 1][active] -= total - product
        trial[:, :, 0][trial[:, :, 0] < 0] = 0
        # Keep original precursor m/z for the same observed tolerance.
        off, hits = bridge.incidence(index, trial, raw)
        off, hits = _feasible(
            index,
            off,
            hits,
            raw.whole,
            raw.cut_off,
            raw.cuts,
            values,
            bridge.carriers(),
            heavy,
            element,
            retained,
        )
        parts.append((off, hits))
        size += np.diff(off)
    require(size.sum() < 2**31, "too many isotope events")
    final = np.r_[np.int32(0), size.cumsum(dtype=np.int32)]
    out = np.empty((final[-1], 8), np.uint8)
    counts = np.empty(final[-1], np.uint8)
    cursor = final.copy()
    for retained, (off, hits) in enumerate(parts):
        _scatter(off, hits, cursor, out, counts, retained)
    require(np.array_equal(cursor[:-1], final[1:]), "incomplete isotope assembly")
    return final, out, counts


def condition(raw, *, isotopes=True):
    """Return a virtual-owner bridge object. .restore(delta) returns physical slot order."""
    bridge.match.validate(raw.index, raw.values, raw)
    owner, position, index, values, channel, heavy, shift, element = _profile(raw)
    active = heavy if isotopes else np.zeros_like(heavy)
    off, hits, isotope = _events(index, values, raw, active, shift, element)
    require(np.all(np.diff(off)[index.ravel() == 0] == 0), "padded candidate emits events")
    return Conditional(raw, owner, position, index, values, channel, heavy, isotope, off, hits)
