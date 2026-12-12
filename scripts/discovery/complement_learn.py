"""Compatibility corrections for connector classes before expansion into distinct isomers."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from scripts.discovery.complement_search import signal
from scripts.discovery.cross_source_search import AMMONIA, CO, CO2, WATER, H
from scripts.discovery.far_proposer_grammar import require

CHEMISTRY = 19
FEATURES = 43


class Terms(NamedTuple):
    mass: np.ndarray
    code: np.ndarray
    cost: np.ndarray
    first: np.ndarray
    last: np.ndarray
    lm: np.ndarray
    offset: np.ndarray
    internal: np.ndarray
    gpenalty: np.ndarray
    family: np.ndarray


def terms(ends, tables):
    b = ends.links
    labels = [*tables[0]["kind"], *tables[1]["kind"]]
    _, kind = np.unique(labels, return_inverse=True)
    base = np.r_[tables[0]["cost"].to_numpy(), tables[1]["cost"].to_numpy()]
    # Use cheapest generated isomer to name its chemical class. This mapping is query independent.
    names = []
    for a, c in zip(ends.gen.offset[:-1], ends.gen.offset[1:], strict=True):
        choices = ends.gen.order[a:c]
        names.append(choices[base[choices].argmin()])
    return Terms(
        ends.gen.mass,
        ends.gen.code,
        b["cost"].to_numpy(),
        b["first"].to_numpy(),
        b["last"].to_numpy(),
        b["mass"].to_numpy(),
        ends.meta[-2],
        ends.meta[-1],
        base[names],
        kind[names],
    )


@njit(cache=True)
def vector(u, t, g, k, m, z, total, x, y, bins):
    """Return the fixed route score excluding terminal isomer terms, analog, 2.2 and precursor error."""
    acid = t.code[g] >= 16
    oxygen = (t.first[k] == 3) if acid else (t.code[g] == 3)
    gm, lm = t.mass[g], t.lm[k]
    u[0] = gm / 100
    u[1] = lm / 100
    u[2] = gm / total
    u[3] = lm / total
    u[4] = abs(gm - m) / total
    u[5] = acid
    u[6] = oxygen
    u[7] = t.cost[k]
    u[8] = t.gpenalty[g]
    u[9] = t.first[k] == 2
    u[10] = t.first[k] == 3
    u[11] = t.last[k] == 2
    u[12] = t.last[k] == 3
    u[13] = t.last[k] == 0 and z == 0
    u[14] = t.last[k] == 0 and z == 2
    u[15] = t.last[k] == 0 and z == 3
    u[16] = t.offset[k + 1] - t.offset[k]
    u[17] = acid and z == 2
    u[18] = acid and z == 3

    a = gm + (-H if acid else H)
    b = total - a
    acid_mass, nuc_mass = (a, b) if acid else (b, a)
    ia = signal(x, y, bins, acid_mass)
    ib = signal(x, y, bins, nuc_mass)
    sa = max(
        signal(x, y, bins, acid_mass - WATER),
        signal(x, y, bins, acid_mass + WATER),
        signal(x, y, bins, acid_mass - CO),
        signal(x, y, bins, acid_mass - 2 * WATER),
    )
    sb = max(
        signal(x, y, bins, nuc_mass - WATER),
        signal(x, y, bins, nuc_mass - AMMONIA),
        signal(x, y, bins, nuc_mass - CO2),
        signal(x, y, bins, nuc_mass - CO - WATER),
    )
    pp = signal(x, y, bins, gm + lm + H)
    pm = signal(x, y, bins, gm + lm - H)
    mp = signal(x, y, bins, m + H)
    mm = signal(x, y, bins, m - H)
    first = max(ia, ib)
    last = max(pp, pm, mp, mm)
    inside, opposite, n = 0.0, 0.0, 0.0
    for i in range(t.offset[k], t.offset[k + 1]):
        prefix = gm + t.internal[i]
        other = total - prefix
        v = max(signal(x, y, bins, prefix - H), signal(x, y, bins, prefix + H))
        w = max(signal(x, y, bins, other - H), signal(x, y, bins, other + H))
        inside = max(inside, v)
        opposite = max(opposite, w)
        n += max(v, w) > 0.05
    u[19] = ia
    u[20] = ib
    u[21] = sa
    u[22] = sb
    u[23] = min(ia, ib)
    u[24] = pp
    u[25] = pm
    u[26] = mp
    u[27] = mm
    u[28] = min(max(pp, pm), max(mp, mm))
    u[29] = min(first, last)
    u[30] = inside
    u[31] = opposite
    u[32] = n
    u[33] = ia > 0.05
    u[34] = ib > 0.05
    u[35] = last > 0.05
    u[36] = ia * acid
    u[37] = ib * acid
    u[38] = ia * oxygen
    u[39] = ib * oxygen
    u[40] = last * (t.last[k] == 0 and z == 0)
    u[41] = last * (z == 3)
    u[42] = last * (z == 2)
    return 4.0 * ia + 1.6 * sa + 4.5 * ib + 1.85 * sb + 0.8 * last + 0.8 * inside - 0.55 * oxygen - t.cost[k]


def width(t):
    return FEATURES + len(t.mass) + len(t.lm) + int(t.family.max()) + 1


def encode(t, g, k):
    return np.column_stack(
        (FEATURES + g, FEATURES + len(t.mass) + k, FEATURES + len(t.mass) + len(t.lm) + t.family[g])
    )


def offsets(t, weights):
    """Separate projected chemical intercepts for each generated role and each connector."""
    require(weights.shape == (2, width(t)), "incompatible model axes")
    a = FEATURES + len(t.mass)
    b = a + len(t.lm)
    return (
        weights[:, :FEATURES].copy(),
        (weights[:, FEATURES:a] + weights[:, b:][:, t.family]),
        weights[:, a:b].copy(),
    )


@njit(cache=True)
def feature_rows(t, g, k, z, total, x, y, bins, best):
    a = np.empty((len(g), FEATURES), np.float64)
    score = np.empty(len(g), np.float64)
    for i in range(len(g)):
        front = t.mass[g[i]] + t.lm[k[i]]
        score[i] = best[g[i]] + vector(a[i], t, g[i], k[i], total - front, z, total, x, y, bins)
    return a, score
