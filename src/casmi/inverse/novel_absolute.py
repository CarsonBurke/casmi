"""Absolute graph evidence with sparse statistics for shared products."""

import numpy as np
from numba import njit

SUPPORT = (
    "log_origins",
    "log_shifts",
    "log_opportunity",
    "log_price",
    "mean_parent",
    "max_parent",
    "min_log_sites",
    "log_sources",
)


@njit(cache=True, nogil=True)
def project(
    start, offsets, code, degree, site, normalizer, prior, sources, shift, composition, parent, operations
):
    """Restore the native score and a representative source without reading targets.

    The conditional distribution at a one-choice operator is always one. Its
    normalizer is essential for recovering that individual raw cost. A graph
    reached through two distinct origins must receive the same spectral cost.
    Only repeated graphs need a separate support payload.
    """
    n = len(start)
    if (
        n != len(normalizer)
        or n != len(prior)
        or n != len(parent)
        or n != len(sources)
        or len(offsets) != n + 1
        or offsets[-1] != len(code)
        or len(composition) != n
        or len(operations) != n
        or len(shift) != n
    ):
        raise ValueError("incomplete activation")
    m = len(degree)
    native = np.empty(m, np.float32)
    chosen = np.full(m, -1, np.int32)
    repeats = np.full(m, -1, np.int32)
    price = np.empty(n, np.float64)
    largest = 0.0
    duplicate = 0
    for i in range(n):
        width = offsets[i + 1] - offsets[i]
        if width <= 0 or start[i] < 0 or start[i] + width > len(site) or not np.isfinite(normalizer[i]):
            raise ValueError("unpriced exposure")
        price[i] = prior[i] - np.log(width)
        for j in range(width):
            g = code[offsets[i] + j]
            if not 0 <= g < m:
                raise ValueError("missing physical graph")
            z = np.float64(site[start[i] + j]) + normalizer[i]
            if not np.isfinite(z):
                raise ValueError("invalid child score")
            previous = chosen[g]
            if previous < 0:
                native[g] = z
                chosen[g] = i
                continue
            if composition[i] != composition[previous]:
                raise ValueError("conflicting target composition")
            residual = abs(z - native[g])
            if residual > 1e-4:
                raise ValueError("cross-parent score conflict")
            largest = max(largest, residual)
            if price[i] > price[previous]:
                chosen[g] = i
            if repeats[g] < 0:
                repeats[g] = duplicate
                duplicate += 1
    if np.min(chosen) < 0:
        raise ValueError("missing placement")
    extra = np.zeros((duplicate, 8), np.float64)
    previous = np.full(duplicate, -1, np.int32)
    covered = np.zeros((duplicate, 2), np.uint64)
    address = np.empty(duplicate, np.int32)
    for i in range(n):
        shift_id = shift[i]
        if shift_id < 0 or shift_id >= 128:
            raise ValueError("invalid displacement")
        word = shift_id // 64
        mask = np.uint64(1) << np.uint64(shift_id % 64)
        width = offsets[i + 1] - offsets[i]
        w = 1.0 / (width * operations[i])
        for k in range(offsets[i], offsets[i + 1]):
            g = code[k]
            ix = repeats[g]
            if ix < 0:
                if degree[g] != 1:
                    raise ValueError("missing corroboration")
                continue
            row = extra[ix]
            address[ix] = g
            if row[0] == 0:
                row[5] = parent[i]
                row[6] = width
            row[0] += 1.0
            if (covered[ix, word] & mask) == 0:
                row[1] += 1.0
                covered[ix, word] |= mask
            row[2] += w
            row[3] += np.exp(price[i] - price[chosen[g]])
            row[4] += parent[i] * w
            row[5] = max(row[5], parent[i])
            row[6] = min(row[6], width)
            if sources[i] != previous[ix]:
                if sources[i] < previous[ix]:
                    raise ValueError("unordered chemical sources")
                previous[ix] = sources[i]
                row[7] += 1.0
    for i in range(duplicate):
        g = address[i]
        row = extra[i]
        if row[7] != degree[g] or row[0] < 2 or not (1 <= row[1] <= row[7]):
            raise ValueError("inconsistent corroboration")
        row[4] /= row[2]
        for j in (0, 1, 2, 3, 6, 7):
            row[j] = np.log(row[j])
        row[3] += price[chosen[g]]
    return native, chosen, address, extra.astype(np.float32), largest


DIRECT = ("measured", "calibrated", "independent", "opportunity", "parent")


def direct(absolute, features, degree, reference, start, end):
    """Raw native child scores and exposure controls, on a graph segment."""
    select = slice(start, end)
    child = absolute["native"][select]
    operation = absolute["chosen"][select]
    measured, correction, sites, count = (features[operation, j].astype(float) for j in (1, 2, 5, 6))
    adjusted = child + measured + correction
    exposure = -sites - count
    parent = reference[operation] - sites
    loc = absolute["address"]
    a, b = np.searchsorted(loc, (start, end))
    local = loc[a:b] - start
    exposure[local] = absolute["support"][a:b, 2]
    parent[local] = absolute["support"][a:b, 3]
    return np.column_stack(
        (
            child + measured,
            adjusted,
            adjusted + np.log(degree[select].astype(float)),
            adjusted + exposure,
            parent,
        )
    )
