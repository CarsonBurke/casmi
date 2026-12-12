"""Exact mass-equivalence groups and neutral transition statistics.

The signed H count, carrier and both sides determine which assignments are
legal. Atom environments can change the probability of that assignment,
not the mass equation. Share only the mass calculations over these groups.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from scripts.discovery import trajectory_ladder as operator
from scripts.discovery.refit_model_data import require

DIM = 32


@njit(cache=True, nogil=True)
def _group(off, cut, whole, slots, paired):
    """Build collision-checked classes, retaining instance-to-class incidence.

    With paired=True, cut and parent occupy the same 56 byte record,
    independent of native drawing addresses. Otherwise slots select the
    original FIT drawing, and CSR gives its bridge interval.
    """
    count = 0
    if paired:
        n = len(cut)
    else:
        n = 0
        for draw in slots:
            n += off[draw + 1] - off[draw]
    capacity = 8
    while capacity < n * 2:
        capacity *= 2
    table = np.full(capacity, -1, np.int32)
    code = np.empty(n, np.int32)
    records = np.empty((n, 7), np.uint64)
    row = np.zeros(operator.BYTES, np.uint8)
    key = row.view(np.uint64)
    pos = 0
    for slot in range(n if paired else len(slots)):
        draw = slot if paired else slots[slot]
        lo = draw if paired else off[draw]
        hi = draw + 1 if paired else off[draw + 1]
        for j in range(16):
            row[32 + j] = whole[draw, 8 + j]
        for i in range(lo, hi):
            row[4] = cut[i, 4]
            for j in range(16):
                row[8 + j] = cut[i, 8 + j]
            addr = operator._address(key, capacity - 1)
            while True:
                k = table[addr]
                if k == -1:
                    k = count
                    table[addr] = count
                    for j in range(7):
                        records[k, j] = key[j]
                    count += 1
                    break
                equal = True
                for j in range(7):
                    if records[k, j] != key[j]:
                        equal = False
                        break
                if equal:
                    break
                addr = (addr + 1) & (capacity - 1)
            code[pos] = k
            pos += 1
    return code, records[:count].view(np.uint8)


def mass_groups(signature):
    require(
        signature.shape == (len(signature), operator.BYTES) and signature.dtype == np.uint8,
        "invalid bridge signature",
    )
    pad = np.empty(0, np.int32)
    return _group(pad, signature[:, :24], signature[:, 24:48], pad, True)


def fit_groups(bridge, owner):
    return _group(bridge.cut_off, bridge.cuts, bridge.whole, bridge.index[owner], False)


@njit(cache=True, nogil=True)
def _moments(off, pairs, x):
    out = np.zeros((len(off) - 1, 2, DIM), np.uint8)
    acc = np.zeros((2, DIM), np.float64)
    for k in range(len(out)):
        if off[k] == off[k + 1]:
            continue
        acc.fill(0)
        for j in range(off[k], off[k + 1]):
            pair = pairs[j]
            a = x[pair[0]]
            b = x[pair[1]]
            d = pair[2]
            # Code 1..7 corresponds to signed transfer -3..+3.
            base = (np.int32(pair[3]) - 1) * 4
            code = np.int32(pair[4]) + np.int32(pair[5]) * 256
            residual = code if code < 32768 else code - 65536
            # Same error model as the direct reader. Independent terms
            # at both observed endpoints, expressed in 1e-5 Da ticks.
            var = 20000.0 + 0.25 * (a[0] * a[0] + b[0] * b[0])
            close = var / (var + residual * residual)
            ratio = np.sqrt(np.sqrt(a[3] * b[3]))
            parent = 100000.0 * a[1]
            parent_var = 20000.0 + 0.25 * (a[0] * a[0] + a[2] * a[2])
            secondary = parent * parent / (parent * parent + parent_var)
            primary = close * ratio
            path = primary * secondary
            acc[d, base] += 1.0
            acc[d, base + 1] += close
            acc[d, base + 2] += primary
            acc[d, base + 3] += path
            acc[d, 28] = max(acc[d, 28], path)
            acc[d, 29] += path * (a[7] > 0)
            count = np.int32(a[8])
            energy = 0.0
            for e in range(count):
                energy += max(0.0, a[10 + e])
            acc[d, 30] += path * energy / (50 * max(1, count))
            acc[d, 31] += path * a[0] / a[2]
        # Smooth companding keeps zero exact. Each possible hydrogen state
        # has its own 4-vector even for higher-order unsaturated links.
        for d in range(2):
            for t in range(DIM):
                x0 = acc[d, t]
                half = 4.0 if t < 28 and (t % 4) < 2 else 0.25
                out[k, d, t] = int(np.rint(255.0 * x0 / (x0 + half)))
    return out


def moments(groups, values):
    pairs = operator.ladder(groups, values)
    return _moments(pairs.start, pairs.data, values), len(pairs.data)


@njit(cache=True, nogil=True)
def _check(
    slots, source, orig_cut, orig_off, orig_hit, actual_slot, indexed, start, code, alias, direct_off, direct
):
    """Strict equality on native order, both orientations and every residual."""
    count = events = 0
    for i in range(len(slots)):
        src = source[i]
        draw = slots[i]
        k = orig_off[src]
        c = actual_slot[i]
        offset = start[c] if indexed else start[i]
        n = orig_cut[draw + 1] - orig_cut[draw]
        if (start[c + 1] - offset if indexed else start[i + 1] - offset) != n:
            raise ValueError("different bridge count")
        for local in range(n):
            key = alias[code[offset + local]] if indexed else code[offset + local]
            for z in range(direct_off[key], direct_off[key + 1]):
                if k >= orig_off[src + 1]:
                    raise ValueError("extra transition")
                for j in range(8):
                    value = local if j == 1 else direct[z, j]
                    if orig_hit[k, j] != value:
                        raise ValueError("different physical transition")
                k += 1
                events += 1
            count += 1
        if k != orig_off[src + 1]:
            raise ValueError("missing transition")
    return count, events


def verify_fit(bridge, q, code, direct):
    slots = bridge.index[q]
    off = np.zeros(len(slots) + 1, np.int32)
    np.cumsum(bridge.cut_off[slots + 1] - bridge.cut_off[slots], out=off[1:])
    source = np.arange(len(slots), dtype=np.int32) + np.int32(q * len(slots))
    return _check(
        slots,
        source,
        bridge.cut_off,
        bridge.hit_off,
        bridge.hits,
        slots,
        False,
        off,
        code,
        slots,
        direct.start,
        direct.data,
    )


def verify_receiver(bridge, q, low, idx, alias, direct):
    # Original menu is sorted by ranking. One physical interval can meet
    # several distinct owners and one owner's formula can straddle two tiles.
    draw = bridge.index[q]
    sid = bridge.sid[draw]
    where = np.flatnonzero((sid >= low) & (sid < low + len(idx.start) - 1)).astype(np.int32)
    source = where + np.int32(q * len(draw))
    c, e = _check(
        draw[where],
        source,
        bridge.cut_off,
        bridge.hit_off,
        bridge.hits,
        sid[where] - low,
        True,
        idx.start,
        idx.code,
        alias,
        direct.start,
        direct.data,
    )
    return np.array((len(where), c, e), np.int64)
