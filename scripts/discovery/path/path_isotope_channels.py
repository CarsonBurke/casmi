"""Audit all nonmodal precursor explanations admitted by the raw FIT rule.

A whole measured (m/z, declared adduct) group shares one precursor
hypothesis across all energies. Independent best-per-ion coverage is
reported solely as an optimistic comparison.
"""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import chem
from scripts.discovery import fit_routes_two_match
from scripts.discovery import ion_bridge_match as single
from scripts.discovery import observed_bridge_channel as first
from scripts.discovery import observed_two_channel as second
from scripts.discovery.refit_model_data import require


@njit(cache=True, nogil=True)
def eligible(index, whole, precursor, declared, selection, offsets, table, ids):
    """Recover branch weights with exactly the signed proposal's engineering prior."""
    posterior = np.zeros((*index.shape, 15), np.float64)
    for r in range(len(index)):
        a = declared[r]
        for c, draw in enumerate(index[r]):
            if not draw:
                continue
            mass = single._mass(whole[draw], 8)
            first_id = -1
            differs = False
            total = 0.0
            best = -np.inf
            chosen = -1
            for j in range(offsets[a], offsets[a + 1]):
                row = table[j]
                shift = row[2]
                delta = row[3] - row[1] * chem.ELECTRON
                center = precursor[r] - delta - shift
                if abs(mass - center) > max(0.004, 20.0e-6 * center):
                    continue
                e = int(row[4])
                if row[5] > 0 and whole[draw, e + 8] + row[e + 7] < row[5]:
                    continue
                valid = True
                for k in range(16):
                    valid &= whole[draw, 8 + k] + row[7 + k] >= 0
                if not valid:
                    continue
                if first_id < 0:
                    first_id = ids[j]
                differs |= first_id != ids[j]
                z = (center - mass) / max(1e-9, 4e-6 * (mass + delta + shift))
                logp = row[6] - 2.5 * np.log1p(z * z)
                local = j - offsets[a]
                if logp > best:
                    best = logp
                    chosen = local
                posterior[r, c, local] = np.exp(logp)
                total += posterior[r, c, local]
            if chosen < 0 or chosen + 1 != (selection[r] & 15) or differs != bool(selection[r] & 32):
                raise ValueError("different modal precursor")
            for j in range(15):
                posterior[r, c, j] /= total
    return posterior


@njit(cache=True, nogil=True)
def _support(rows, index, active, mz, one, two):
    """Two nested scopes, official witness and both-equation 2-sigma core."""
    out = np.zeros((2, *index.shape, 96), np.bool_)
    for r, q in enumerate(rows):
        for j, draw in enumerate(index[r]):
            if not draw:
                continue
            slot = q * index.shape[1] + j
            for off, hits in (one, two):
                for i in range(off[slot], off[slot + 1]):
                    h = hits[i]
                    p = h[0]
                    if active[r, p]:
                        out[0, r, j, p] = True
                        a = np.int16(h[4] + 256 * h[5]) * 1e-5
                        b = np.int16(h[6] + 256 * h[7]) * 1e-5
                        var = 1e-6 + (mz[r, p, 0] * 5e-6) ** 2
                        pvar = 1e-6 + (mz[r, p, 2] * 5e-6) ** 2
                        if a * a <= 4 * var and b * b <= 4 * (var + pvar):
                            out[1, r, j, p] = True
    return out


def actual(v, inv, values, active, molecules, alt, number):
    """Sparse direct replacement of only one group, with identical measured tuples."""
    _, table, ids = first.channels()
    selected = values.copy()
    selected[:, :, 0][~active] = 0.0
    source = SimpleNamespace(values=selected)
    adjusted = selected.copy()
    adjusted[:, :, 6] = np.where(active, ids[number, None], selected[:, :, 6])
    synthetic = SimpleNamespace(
        source=source,
        owner=np.arange(len(number), dtype=np.int32),
        values=adjusted,
        index=molecules,
        channel=np.where(active, alt[:, None] + 1, 0).astype(np.uint8),
        heavy=np.where(active, table[number, 5, None], 0).astype(np.uint8),
        whole=v.whole,
        mask=v.mask,
        cuts=v.cuts,
        cut_off=v.cut_off,
    )
    local, inventory = fit_routes_two_match.local(synthetic, inv, slice(None), molecules)
    shift, element = second._carrier(local)
    k1 = first._events(local.index, adjusted, local, local.heavy, shift, element)
    k2 = second._events(local, inventory, local.index)
    return _support(synthetic.owner, molecules, active, values, k1[:2], k2[:2])


def envelope(v, paths, columns, rows, key, point):
    """All admitted alternatives on a bounded tile of ambiguous precursors."""
    offsets, table, ids = first.channels()
    source = v.source.values[v.owner[rows]]
    active = (columns[v.owner[rows]] == key[:, None]) & (source[:, :, 0] > 0)
    index = v.index[rows]
    query = source[np.arange(len(point)), point]
    declared = query[:, 6].astype(np.int32)
    selected = v.channel[rows, point]
    chosen = (selected.astype(np.int32) & 15) - 1
    posterior = eligible(
        index, v.whole, query[:, 2].astype(np.float64), declared, selected, offsets, table, ids
    )
    live = index > 0
    require(np.all((posterior > 0).sum(2)[live] >= 2), "missing admitted alternative")
    first_prob = posterior[np.arange(len(rows)), :, chosen]
    priority = (posterior > 0) & (np.arange(15)[None, None, :] != chosen[:, None, None])
    parent, branch = np.nonzero(priority.any(1))
    members = np.where(priority[parent, :, branch], index[parent], 0)
    number = offsets[declared[parent]] + branch
    was = offsets[declared[parent]] + chosen[parent]
    selected_support = _support(rows, index, active, source, (v.hit_off, v.hits), (paths.off, paths.hits))
    candidate_support = actual(v, paths, source[parent], active[parent], members, branch, number)
    slots = np.count_nonzero(members, axis=1)
    selected_carrier = ids[was]
    result = Counter(
        ambiguous_pairs=int(live.sum()),
        distinct_carriers=int(live[(selected & 32) != 0].sum()),
        excluded_mass=float((1.0 - first_prob[live]).sum()),
        alternatives=int(slots.sum()),
        changed_carriers=int(slots[ids[number] != selected_carrier].sum()),
        changed_heavy_count=int(slots[table[was, 5] != table[number, 5]].sum()),
        changed_heavy_type=int(
            slots[(table[was, 5] == table[number, 5]) & (table[was, 4] != table[number, 4])].sum()
        ),
    )
    for label, modal, trial in zip(("official", "core"), selected_support, candidate_support, strict=True):
        count = modal.sum(2)
        best = count.copy()
        any_channel = modal.copy()
        np.maximum.at(best, parent, trial.sum(2))
        np.logical_or.at(any_channel, parent, trial)
        changed = np.zeros_like(live)
        np.logical_or.at(changed, parent, (members > 0) & (trial != modal[parent]).any(2))
        alt_mass = posterior[parent, :, branch]
        expected = (first_prob * count).sum() + (alt_mass * trial.sum(2)).sum()
        result.update(
            {
                label + "_modal": int(count.sum()),
                label + "_displaced": int(changed.sum()),
                label + "_coherent": int(best.sum()),
                label + "_per_peak": int(any_channel.sum()),
                label + "_posterior": float(expected),
            }
        )
    return result


def audit(v, paths, block=64):
    columns, start, count = first._axis(v.source.values)
    index = np.flatnonzero((v.channel & 16).any(1))
    own = v.owner[index]
    lookup = v.channel[index[:, None], start[own]]
    places, groups = np.nonzero((np.arange(96) < count[own, None]) & ((lookup & 16) > 0))
    rows = index[places]
    point = start[own[places], groups]
    occupied = (v.index > 0).sum(1)
    total = Counter(
        offers=int(occupied.sum()),
        distinct_parents=int(count.sum()),
        candidate_parents=int(occupied @ count[v.owner].astype(np.int64)),
        ambiguous_offers=int(occupied[index].sum()),
        ambiguous_owners=int(len(np.unique(own))),
    )
    for i in range(0, len(rows), block):
        sel = slice(i, i + block)
        total.update(envelope(v, paths, columns, rows[sel], groups[sel], point[sel]))
    return dict(total)
