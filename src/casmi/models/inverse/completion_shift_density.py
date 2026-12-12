"""Opportunity-corrected proposal evidence for formula-preserving edits.

Rows are coarse graph witnesses. Distinct refinements are a pruning device.
Whole-graph equality is established later from structural certificates.
"""

import numpy as np
from numba import njit

FIELDS = (
    "log_donors",
    "log_volume_mass",
    "same_kind",
    "size",
    "mean_size",
    "small",
    "morgan",
    "morgan_delta",
    "mean_gain",
    "physical_mass",
    "best_parent",
    "inverse_mass",
    "best_inverse",
    "volume",
    "degree_heterogeneity",
)
POLICIES = ("learned", "morgan", "count", "volume", "physical")


def lookup(index):
    """Recover (distinct parent, receiver offset) without repeating per-action values."""
    start = index["start"]
    seq = index["position"]
    row = np.full(index["sid"].size, -1, np.int64)
    user = np.zeros_like(row)
    row[seq] = np.repeat(np.arange(len(start) - 1), np.diff(start))
    user[seq] = np.arange(len(seq)) - start[row[seq]]
    if not np.array_equal(index["sid"].ravel()[seq], index["physical"][row[seq]]):
        raise ValueError("receiver order changed")
    return row.reshape(index["sid"].shape), user.reshape(index["sid"].shape)


@njit(nogil=True, cache=True)
def summarize(keys, info, price, offset, start, ptr, donor, user, groups, physical, prior):
    n = 0
    for j in donor:
        if j >= 0:
            n += offset[j + 1] - offset[j] - 1
    # The input order selects one representative per root witness, avoiding
    # a second opportunity for a duplicate precursor.
    root = np.zeros(len(donor), np.uint64)
    tags = np.empty(n, np.uint64)
    src = np.empty(n, np.int32)
    address = np.empty(n, np.int64)
    strength = np.empty(n, np.float32)
    base = np.zeros(len(donor), np.float32)
    m = 0
    for k in range(len(donor)):
        j = donor[k]
        if j < 0:
            continue
        a, b = offset[j], offset[j + 1]
        root[k] = keys[a]
        if np.any((root[:k] == root[k]) & (donor[:k] >= 0)):
            continue
        span = start[j + 1] - start[j]
        u = ptr[j] + user[k]
        base[k] = price[u]
        for pos in range(a + 1, b):
            if keys[pos] == keys[a]:
                continue
            tags[m] = keys[pos]
            src[m] = k
            address[m] = pos
            strength[m] = price[u + (pos - a) * span]
            m += 1
    # Stable within a witness so every parent's repeated symmetric actions
    # become a single contribution. Volume counts only distinct products.
    idx = np.argsort(tags[:m], kind="mergesort")
    volume = np.zeros(len(donor), np.int32)
    for t in range(m):
        i = idx[t]
        if not t or tags[i] != tags[idx[t - 1]] or src[i] != src[idx[t - 1]]:
            volume[src[i]] += 1
    code = np.empty(m, np.uint64)
    position = np.empty(m, np.int64)
    group = np.empty(m, np.int32)
    x = np.empty((m, 15), np.float32)
    q = 0
    t = 0
    while t < m:
        i = idx[t]
        tag = tags[i]
        g = groups[src[i]]
        count = same = small = 0
        size = 999
        total = meanvol = meanmove = weight = aweight = bweight = 0.0
        best = -np.inf
        parent = inv = -np.inf
        while t < m and tags[idx[t]] == tag:
            i = idx[t]
            k = src[i]
            if groups[k] != g:
                raise ValueError("cross-formula witness collision")
            pos = address[i]
            how = int(info[pos])
            delta = strength[i] - base[k]
            vol = volume[k]
            count += 1
            total += delta
            best = max(best, delta)
            parent = max(parent, physical[k])
            inv = max(inv, prior[k])
            move = how >> 18
            size = min(size, move)
            meanmove += move
            same += (how >> 17) & 1
            small += move <= 2
            weight += 1.0 / vol
            aweight += np.exp(physical[k]) / vol
            bweight += np.exp(prior[k]) / vol
            meanvol += np.log(vol)
            t += 1
            while t < m and tags[idx[t]] == tag and src[idx[t]] == k:
                t += 1
        first = idx[t - 1]
        code[q] = tag
        group[q] = g
        position[q] = address[first]
        x[q, 0] = np.log(count)
        x[q, 1] = np.log(weight)
        x[q, 2] = same / count
        x[q, 3] = np.log(size)
        x[q, 4] = np.log(meanmove / count)
        x[q, 5] = small / count
        x[q, 6] = strength[first]
        x[q, 7] = best
        x[q, 8] = total / count
        x[q, 9] = np.log(max(aweight, 1e-300))
        x[q, 10] = parent
        x[q, 11] = np.log(max(bweight, 1e-300))
        x[q, 12] = inv
        x[q, 13] = meanvol / count
        x[q, 14] = np.log(weight / count) + meanvol / count
        q += 1
    return code[:q], position[:q], group[:q], x[:q], root[donor >= 0]


def recipient(index, row, user, groups, physical, prior, k):
    args = (index[f] for f in ("keys", "info", "price", "offset", "start", "ptr"))
    code, pos, group, x, roots = summarize(*args, row[k], user[k], groups[k], physical[k], prior[k])
    matched = np.isin(code, roots, assume_unique=False, kind="sort")
    return code, pos, group, x, matched


def select(x, density, known, width):
    """Union the fixed support of each proposal test without refilling discarded contacts."""
    n = len(x)
    if density.shape != (n,) or known.shape != (n,) or width < 1 or not np.isfinite(density).all():
        raise ValueError("invalid screen")
    live = np.flatnonzero(~known)
    rank = np.zeros((n, len(POLICIES)), np.int16)
    scales = (density, x[:, 6], x[:, 0], x[:, 1], x[:, 9])
    for i, scores in enumerate(scales):
        room = width * (4 if i == 0 else 1)
        if len(live) > room:
            values = scores[live]
            threshold = np.partition(values, -room)[-room]
            stricter = live[values > threshold]
            tied = live[values == threshold]
            # Keep the most compatible products when count and volume tie.
            if len(tied) > room - len(stricter):
                tied = tied[np.argsort(-x[tied, 6], kind="stable")[: room - len(stricter)]]
            pick = np.r_[stricter, tied]
        else:
            pick = live
        picked = pick[np.lexsort((pick, -x[pick, 6], -scores[pick]))]
        rank[picked, i] = np.arange(len(picked)) + 1
    chosen = np.flatnonzero(rank.any(1))
    return chosen, rank[chosen]
