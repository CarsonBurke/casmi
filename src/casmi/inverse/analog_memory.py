"""Query-selected measured analogs with paired direct/neutral-loss alignments.

Postings select owners without consulting candidate structures. A second pass
assigns individual ions across both channels. A positive signed correspondence
is a conserved fragment, a negative one is a conserved complement mass. Both
use 1-based peak positions, so zero can denote absence.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from casmi.retrieval import reflib_v2 as ref

PRE = 32
KEEP = 8
MATCH = ("direct", "shifted", "same_carrier", "matched", "coarse")
PEAKS = 96


class Projection(NamedTuple):
    cells: np.ndarray
    weight: np.ndarray
    order: np.ndarray
    power: np.ndarray


class Index(NamedTuple):
    rows: np.ndarray
    offsets: np.ndarray
    owner: np.ndarray
    weight: np.ndarray
    rarity: np.ndarray


class Neighbors(NamedTuple):
    rows: np.ndarray
    features: np.ndarray
    assignments: np.ndarray
    copies: np.ndarray


@njit(parallel=True, cache=True)
def _project(values):
    n, m = values.shape[:2]
    cells = np.full((n, m * 2), -1, np.int32)
    weights = np.zeros((n, m * 2), np.float32)
    order = np.full((n, 2, m), -1, np.int16)
    power = np.zeros((n, m), np.float32)
    for i in prange(n):
        total = 0.0
        for j in range(m):
            x = values[i, j]
            if x[0] > 0 and x[1] > ref.FRAG_MARGIN:
                total += float(x[3])
        if total <= 0:
            continue
        k = 0
        for channel in range(2):
            by_mass = np.argsort(values[i, :, channel], kind="mergesort")
            a = 0
            for j in by_mass:
                x = values[i, j]
                if x[0] <= 0 or x[1] <= ref.FRAG_MARGIN:
                    continue
                power[i, j] = math.sqrt(x[3] / total)
                order[i, channel, a] = j
                a += 1
                cell = int(np.rint(x[channel] * ref.BIN)) * 4 + 2 * channel + int(x[7] < 0)
                cells[i, k] = cell
                weights[i, k] = x[3]
                k += 1
        # Merge repeated occurrences only during search. All individual peaks
        # keep their acquisition assignment for the precise alignment.
        indices = np.argsort(cells[i, :k])
        old = cells[i, :k].copy()
        old_weight = weights[i, :k].copy()
        p = -1
        for j in indices:
            if p < 0 or old[j] != cells[i, p]:
                p += 1
                cells[i, p] = old[j]
                weights[i, p] = 0
            weights[i, p] += old_weight[j]
        for j in range(p + 1):
            weights[i, j] = math.sqrt(weights[i, j] / (2 * total))
        cells[i, p + 1 : k] = -1
        weights[i, p + 1 : k] = 0
    return cells, weights, order, power


def project(values):
    if values.ndim != 3 or values.shape[1:] != (PEAKS, 16) or values.dtype != np.float32:
        raise ValueError("expected measured float32 [owner,96,16] tuples")
    return Projection(*_project(values))


def make_index(projection, rows):
    """Compute posting norms and cell rarity on this choice of eligible donors only."""
    if (
        rows.ndim != 1
        or not len(rows)
        or rows.dtype.kind not in "iu"
        or int(rows[0]) < 0
        or int(rows[-1]) >= len(projection.cells)
        or not (rows[1:] > rows[:-1]).all()
    ):
        raise ValueError("invalid donor physical order")
    cells = projection.cells[rows]
    live = cells >= 0
    active = cells[live]
    if not len(active):
        raise ValueError("reference role has no usable fragments")
    frequency = np.bincount(active)
    rarity = np.sqrt(np.log1p(len(rows) / (frequency + 1))).astype(np.float32)
    uid = np.repeat(np.arange(len(rows), dtype=np.int32), live.sum(axis=1))
    weight = projection.weight[rows][live] * rarity[active]
    norm = np.sqrt(np.bincount(uid, weights=weight**2, minlength=len(rows)))
    weight /= norm[uid]
    order = np.argsort(active, kind="stable")
    return Index(rows.astype(np.int32), np.r_[0, frequency.cumsum()], uid[order], weight[order], rarity)


@njit(parallel=True, cache=True)
def _lookup(index, cells, weight, query, depth):
    n = len(index.rows)
    ids = np.full((len(query), depth), -1, np.int32)
    affinity = np.zeros((len(query), depth), np.float32)
    for i in prange(len(query)):
        scores = np.zeros(n, np.float32)
        q = query[i]
        norm = 0.0
        for j in range(cells.shape[1]):
            t = cells[q, j]
            if t < 0:
                break
            rarity = index.rarity[t] if t < len(index.rarity) else math.sqrt(math.log1p(n))
            w = weight[q, j] * rarity
            norm += w * w
            for z in range(-1, 2):
                u = t + 4 * z
                if u < 0 or u >= len(index.rarity):
                    continue
                v = w if z == 0 else w * 0.5
                for h in range(index.offsets[u], index.offsets[u + 1]):
                    scores[index.owner[h]] += v * index.weight[h]
        if not norm > 0:
            continue
        # Strict comparison retains lower signed owner ordinal on exact ties.
        for j in range(n):
            s = scores[j]
            if s <= affinity[i, depth - 1]:
                continue
            p = depth - 1
            while p > 0 and s > affinity[i, p - 1]:
                affinity[i, p] = affinity[i, p - 1]
                ids[i, p] = ids[i, p - 1]
                p -= 1
            affinity[i, p] = s
            ids[i, p] = index.rows[j]
        affinity[i] /= math.sqrt(norm)
    return ids, affinity


def lookup(index, projection, query, depth=PRE):
    if (
        not 1 <= depth <= len(index.rows)
        or query.ndim != 1
        or query.dtype.kind not in "iu"
        or (query < 0).any()
        or (query >= len(projection.cells)).any()
    ):
        raise ValueError("bad query addresses or depth")
    return _lookup(index, projection.cells, projection.weight, query, depth)


@njit(cache=True)
def align(q, d, qo, do, qp, dp, assigned):
    """Competing explanations share the same one-to-one allocation."""
    edge = np.empty(2 * PEAKS, np.int32)
    merit = np.empty(2 * PEAKS, np.float64)
    e = 0
    for channel in range(2):
        j = 0
        for x in qo[channel]:
            if x < 0:
                break
            a = q[x, channel]
            tol = max(ref.TOL_DA, ref.TOL_PPM * 1e-6 * a)
            while j < len(do[channel]) and do[channel, j] >= 0 and d[do[channel, j], channel] < a - tol:
                j += 1
            for k in range(j, len(do[channel])):
                y = do[channel, k]
                if y < 0 or d[y, channel] > a + tol:
                    break
                if q[x, 7] != d[y, 7]:
                    continue
                if e == len(merit):
                    edge = np.concatenate((edge, np.empty_like(edge)))
                    merit = np.concatenate((merit, np.empty_like(merit)))
                error = (a - d[y, channel]) / tol
                merit[e] = qp[x] * dp[y] * math.exp(-0.5 * error * error)
                edge[e] = (x * PEAKS + y) * 2 + channel
                e += 1
    used = np.zeros(PEAKS, np.bool_)
    assigned[:] = 0
    direct, shifted, same, count = 0.0, 0.0, 0.0, 0
    if e:
        for h in np.argsort(-merit[:e], kind="mergesort"):
            channel = edge[h] % 2
            x = (edge[h] // 2) // PEAKS
            y = (edge[h] // 2) % PEAKS
            if assigned[x] or used[y]:
                continue
            used[y] = True
            assigned[x] = y + 1 if channel == 0 else -(y + 1)
            if channel == 0:
                direct += merit[h]
            else:
                shifted += merit[h]
            if q[x, 6] == d[y, 6]:
                same += merit[h]
            count += 1
    return direct, shifted, same, float(count)


@njit(cache=True)
def compatible(delta, negative):
    if delta <= ref.COPY_PREC:
        return True
    shifts = ref.COPY_ADDUCT_DELTAS_NEG if negative else ref.COPY_ADDUCT_DELTAS_POS
    k = np.searchsorted(shifts, delta)
    return (k < len(shifts) and shifts[k] - delta <= ref.COPY_ADDUCT_TOL) or (
        k and delta - shifts[k - 1] <= ref.COPY_ADDUCT_TOL
    )


@njit(cache=True)
def _raw_pair(raw, slot):
    _, pmz, _, scan, offsets, mz, power = raw
    i = scan[slot]
    mass = mz[offsets[i] : offsets[i + 1]]
    signal = power[offsets[i] : offsets[i + 1]]
    if np.any(mass[:-1] > mass[1:]):
        order = np.argsort(mass)
        mass, signal = mass[order], signal[order]
    m, p = ref._prep(mass, signal, np.inf)
    g, w = ref._prep(mass, signal, pmz[slot] - ref.FRAG_MARGIN)
    return m, p, g, w


@njit(cache=True)
def copy_pair(x, y, q, d):
    """Exact shared reflib_v2 predicate, comparing every acquisition in both owners."""
    for a in range(x[0][q], x[0][q + 1]):
        prepared = False
        full_m, full_p, frag_m, frag_p = (np.empty(0), np.empty(0), np.empty(0), np.empty(0))
        for b in range(y[0][d], y[0][d + 1]):
            if x[2][a] != y[2][b] or not compatible(abs(x[1][a] - y[1][b]), x[2][a]):
                continue
            if not prepared:
                full_m, full_p, frag_m, frag_p = _raw_pair(x, a)
                prepared = True
            raw = y[3][b]
            ref_m = y[5][y[4][raw] : y[4][raw + 1]]
            limit = 2 * (1 - ref.COPY_SIM) + 1e-10
            if not (
                ref._can_match_entropy(full_m, full_p, np.argsort(-full_p), ref_m, limit)
                or ref._can_match_entropy(frag_m, frag_p, np.argsort(-frag_p), ref_m, limit)
            ):
                continue
            m, p, g, w = _raw_pair(y, b)
            full, nm = ref._match(full_m, full_p, m, p)
            frag, _ = ref._match(frag_m, frag_p, g, w)
            need = min(ref.COPY_MIN_PEAKS, max(1, min(len(frag_m), len(g))))
            if max(full, frag) >= ref.COPY_SIM and nm >= need:
                return True
    return False


@njit(cache=True, parallel=True)
def _select(queries, refs, qv, dv, qp, dp, raw_q, raw_d, coarse, keep):
    found = np.full((len(queries), keep), -1, np.int32)
    features = np.zeros((len(queries), keep, len(MATCH)), np.float32)
    assignments = np.zeros((len(queries), keep, PEAKS), np.int8)
    copies = np.zeros(len(queries), np.int32)
    for i in prange(len(queries)):
        q = queries[i]
        slot = np.zeros((refs.shape[1], PEAKS), np.int8)
        results = np.zeros((refs.shape[1], 4), np.float64)
        for j in range(refs.shape[1]):
            r = refs[i, j]
            if r < 0:
                break
            results[j] = align(qv[q], dv[r], qp.order[q], dp.order[r], qp.power[q], dp.power[r], slot[j])
        scores = results[:, 0] + results[:, 1]
        used = 0
        for j in np.argsort(-scores, kind="mergesort"):
            if used >= keep or scores[j] <= 0:
                break
            r = refs[i, j]
            if copy_pair(raw_q, raw_d, q, r):
                copies[i] += 1
                continue
            found[i, used] = r
            features[i, used, :4] = results[j]
            features[i, used, 4] = coarse[i, j]
            assignments[i, used] = slot[j]
            used += 1
    return found, features, assignments, copies


def _tuple(raw):
    return (raw.starts, raw.pmz, raw.negative, raw.scans, raw.offsets, raw.mz, raw.power)


def select(queries, refs, qv, dv, qp, dp, raw_q, raw_d, coarse, keep=KEEP):
    if (
        refs.shape != coarse.shape
        or len(refs) != len(queries)
        or not 1 <= keep <= refs.shape[1]
        or len(qv) != len(raw_q.starts) - 1
        or len(dv) != len(raw_d.starts) - 1
        or len(qv) != len(qp.cells)
        or len(dv) != len(dp.cells)
        or np.any((queries < 0) | (queries >= len(qv)))
        or np.any((refs < -1) | (refs >= len(dv)))
    ):
        raise ValueError("invalid memory axes")
    return Neighbors(*_select(queries, refs, qv, dv, qp, dp, _tuple(raw_q), _tuple(raw_d), coarse, keep))
