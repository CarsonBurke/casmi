"""Information limits for identifying a physical path from one measured mass.

The hypotheses are the existing candidate / measured-peak assignments.
The noise experiment is conditional on this list, with equal probability
per directed path. It is not a fragmentation model or an identification
score. All sums retain physical path multiplicity.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from casmi import chem

STRATA = (
    "all",
    "ambiguous",
    "heavy",
    "retained_ambiguity",
    "hydrogen_alias",
    "carbon_alias",
    "only_first",
    "only_second",
    "both",
    "unresolved",
)
FIELDS = (
    "pairs",
    "paths",
    "outcomes",
    "mixed_modes",
    "multiple",
    "multiple_outcomes",
    "multiple_labels",
    "exchange",
    "ambiguous_tick",
    "perfect_formula",
    "uniform_classes",
    "finite",
    "known_label",
    "half_noise",
    "half_noise_label",
    "signed_ticks",
    "ticks_label",
    "class_finite",
    "class_label",
    "no_observation",
)
# A nine-bit limb accommodates the full uint8 inventory plus any
# carrier. Seven limbs fit an int64, including a signed intermediate.
BITS = 9
LABEL = 18
MASSES = chem.ELEMENT_MASSES


@njit(cache=True, inline="always")
def packed(x, i):
    a = b = c = 0
    for j in range(7):
        a += np.int64(x[i + j]) << (BITS * j)
        b += np.int64(x[i + 7 + j]) << (BITS * j)
    c = np.int64(x[i + 14]) + (np.int64(x[i + 15]) << BITS)
    return a, b, c


@njit(cache=True, inline="always")
def _mass(a, b, c, step):
    value = 0.0
    for j in range(7):
        value += ((a >> (BITS * j)) & 511) * MASSES[j]
        value += ((b >> (BITS * j)) & 511) * MASSES[j + 7]
    return value + (c & 511) * MASSES[14] + ((c >> 9) & 511) * MASSES[15] + (c >> LABEL) * step


@njit(cache=True, inline="always")
def _key(primary, h, held, unit, adduct, full, first, ring):
    # Endpoints name the retained neutral segment BEFORE carrier and
    # H allocation. Preserve orientation even on symmetric drawings.
    if primary:
        i, j = np.int64(h[1]), 0
        mode = 4 + np.int64(h[2])
        carrier = np.int64(h[3] >> 3)
        shift = np.int64(h[3] & 7) - 4
        a, b, c = packed(first[i], 8)
        if mode == 5:
            a, b, c = full[0] - a, full[1] - b, full[2] - c
    else:
        i, j = np.int64(h[2]), np.int64(h[3])
        mode = np.int64(h[1] >> 5)
        carrier = np.int64((h[1] >> 4) & 1)
        shift = np.int64(h[1] & 15) - 6
        if mode < 2:
            u, v = packed(first[i], 8), packed(first[j], 8)
        else:
            u, v = packed(ring[i], 8), packed(ring[j], 8)
        if mode == 1:
            a, b, c = full[0] - u[0] - v[0], full[1] - u[1] - v[1], full[2] - u[2] - v[2]
        elif mode == 3:
            a, b, c = full[0] - u[0] + v[0], full[1] - u[1] + v[1], full[2] - u[2] + v[2]
        else:
            a, b, c = u[0] - v[0], u[1] - v[1], u[2] - v[2]
    if carrier:
        x, y, z = packed(adduct, 0)
        a, b, c = a + x, b + y, c + z
    else:
        a += np.int64(adduct[16]) << BITS
    a += shift << BITS
    # A single isotope type is selected for the parent of a given
    # acquisition. Within this peak the retained count suffices.
    c += np.int64(held) << LABEL
    # Same cleavage, carrier and nominal shift after exchanging H
    # against heavy atoms. Each exchange has a distinct exact mass.
    tag = (((mode << 16) + (i << 8) + j) * 2 + carrier) * 32 + shift + np.int64(held) * unit + 8
    ticks = np.int64(h[4]) | np.int64(h[5]) << 8 | np.int64(h[6]) << 16 | np.int64(h[7]) << 24
    return a, b, c, tag, ticks


@njit(cache=True)
def integral(keys, count, sigma, step, mass, label):
    """Numerators of the correct probabilities under equal path priors.

    Sort by unrounded mass. Exact duplicates are one support point, with
    one unresolved choice among their associated physical paths. A known
    retained count creates disjoint one-dimensional experiments.
    """
    for t in range(count):
        x, y, z = keys[t, 0], keys[t, 1], keys[t, 2]
        mz = _mass(x, y, z, step)
        i = t
        while i > 0 and mass[i - 1] > mz:
            mass[i] = mass[i - 1]
            label[i] = label[i - 1]
            i -= 1
        mass[i] = mz
        label[i] = z >> LABEL
    scale = 1.0 / (2 * math.sqrt(2.0) * sigma)
    blind = half = 1.0
    known = known_half = 0.0
    last0 = last1 = last2 = -1
    for i in range(count):
        if i:
            x = (mass[i] - mass[i - 1]) * scale
            blind += math.erf(x)
            half += math.erf(2 * x)
        if label[i] == 0:
            last = last0
            last0 = i
        elif label[i] == 1:
            last = last1
            last1 = i
        else:
            last = last2
            last2 = i
        if last < 0:
            known += 1.0
            known_half += 1.0
        else:
            x = (mass[i] - mass[last]) * scale
            known += math.erf(x)
            known_half += math.erf(2 * x)
    return blind, known, half, known_half


@njit(cache=True, inline="always")
def _tally(
    out, n, d, types, mixed_label, exchange, clash, sensitivity, blind, known, half, half_label, nt, nl
):
    out[0] += 1
    out[1] += n
    out[2] += d
    out[3] += types == 3
    out[4] += n > 1
    out[5] += d > 1
    out[6] += mixed_label
    out[7] += exchange
    out[8] += clash
    out[9] += d / n
    out[10] += sensitivity
    out[11] += blind / n
    out[12] += known / n
    out[13] += half / n
    out[14] += half_label / n
    out[15] += nt / n
    out[16] += nl / n
    out[17] += blind / d
    out[18] += known / d
    out[19] += 1.0 / n


@njit(cache=True, nogil=True)
def census(lo, hi, owner, index, values, channel, code, params, adducts, graph, one, two, maximum):
    """A linked per-peak list avoids sorting the whole sparse event stream."""
    whole, co, cuts, ro, ring = graph
    off1, hits1, iso1 = one
    off2, hits2, iso2 = two
    dest = np.zeros((int(owner[hi - 1] - owner[lo]) + 1, len(STRATA), len(FIELDS)), np.float64)
    head = np.full(96, -1, np.int32)
    ions = np.empty(96, np.int32)
    link = np.empty(maximum, np.int32)
    keys = np.empty((maximum, 4), np.int64)
    masses = np.empty(maximum, np.float64)
    labels = np.empty(maximum, np.int32)
    tags = np.empty(maximum, np.int64)
    tick = np.empty(maximum, np.int64)
    tick_label = np.empty(maximum, np.int64)
    for q in range(lo, hi):
        metrics = dest[owner[q] - owner[lo]]
        for j, draw in enumerate(index[q]):
            if not draw:
                continue
            slot = q * index.shape[1] + j
            start1, start2 = off1[slot], off2[slot]
            n1 = off1[slot + 1] - start1
            size = n1 + off2[slot + 1] - start2
            if not size:
                continue
            if size > maximum:
                raise ValueError("unbounded K1/K2 marker stream")
            full = packed(whole[draw], 8)
            primary = cuts[co[draw] : co[draw + 1]]
            arcs = ring[ro[draw] : ro[draw + 1]]
            used = 0
            for t in range(size):
                p = hits1[start1 + t, 0] if t < n1 else hits2[start2 + t - n1, 0]
                if head[p] < 0:
                    ions[used] = p
                    used += 1
                link[t] = head[p]
                head[p] = t
            for k in range(used):
                p = ions[k]
                t = head[p]
                head[p] = -1
                params_row = params[code[q, p]]
                heavy = int(params_row[3])
                step = params_row[0] / max(1, heavy)
                unit = int(round(step))
                n = d = nt = nl = types = 0
                first_label = -1
                mixed_label = exchange = False
                if link[t] < 0:
                    types = 1 if t < n1 else 2
                    n = d = nt = nl = 1
                    sensitivity = 1.0
                else:
                    adduct = adducts[int(values[q, p, 6])]
                    while t >= 0:
                        if t < n1:
                            h, held = hits1[start1 + t], iso1[start1 + t]
                            types |= 1
                        else:
                            h, held = hits2[start2 + t - n1], iso2[start2 + t - n1]
                            types |= 2
                        if held > heavy:
                            raise ValueError("impossible isotope allocation")
                        a, b, c, tag, error = _key(t < n1, h, held, unit, adduct, full, primary, arcs)
                        if first_label < 0:
                            first_label = held
                        mixed_label |= held != first_label
                        if heavy:
                            entry = (tag << 2) + held
                            for m in range(n):
                                if (tags[m] >> 2) == tag and tags[m] != entry:
                                    exchange = True
                                    break
                            tags[n] = entry
                        u = 0
                        while u < d and (keys[u, 0] != a or keys[u, 1] != b or keys[u, 2] != c):
                            u += 1
                        if u == d:
                            keys[d, 0] = a
                            keys[d, 1] = b
                            keys[d, 2] = c
                            keys[d, 3] = 0
                            d += 1
                        keys[u, 3] += 1
                        u = 0
                        while u < nt and tick[u] != error:
                            u += 1
                        if u == nt:
                            tick[u] = error
                            nt += 1
                        tagged = (error << 2) + held
                        u = 0
                        while u < nl and tick_label[u] != tagged:
                            u += 1
                        if u == nl:
                            tick_label[u] = tagged
                            nl += 1
                        n += 1
                        t = link[t]
                    sensitivity = 0.0
                    for m in range(d):
                        sensitivity += 1.0 / keys[m, 3]
                    sensitivity /= d
                blind = known = half = half_label = 1.0
                if d > 1:
                    sigma = math.sqrt(1e-6 + (values[q, p, 0] * 5e-6) ** 2)
                    blind, known, half, half_label = integral(keys, d, sigma, step, masses, labels)
                groups = (
                    True,
                    n > 1,
                    heavy > 0,
                    mixed_label,
                    exchange,
                    exchange and params_row[2] == 0,
                    types == 1,
                    types == 2,
                    types == 3,
                    (channel[q, p] & 15) == 0,
                )
                for g in range(len(groups)):
                    if groups[g]:
                        _tally(
                            metrics[g],
                            n,
                            d,
                            types,
                            mixed_label,
                            exchange,
                            nl < d,
                            sensitivity,
                            blind,
                            known,
                            half,
                            half_label,
                            nt,
                            nl,
                        )
    return dest
