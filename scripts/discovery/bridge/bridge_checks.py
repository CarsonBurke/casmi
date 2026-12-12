"""Independent accounting for the locked bridge responses. Zero is a miss in every population."""

from __future__ import annotations

import math

import numpy as np

from scripts.discovery.far_proposer_grammar import require

UNIT = math.lcm(*range(1, 26))
UNITS = np.array([0, *(UNIT // r for r in range(1, 26))], dtype=np.int64)


def first_rank(routes, winning):
    """Read in issue order, never compress a miss, never let another owner's route count here."""
    require(routes.shape == (len(winning), 25), "wrong rank shape")
    require(routes.dtype == np.int64 and routes.min() >= -1, "invalid route")
    require(not (np.diff((routes == -1).astype(np.int8), axis=1) < 0).any(), "gapped list")
    ranks = np.zeros(len(routes), np.int64)
    for q, (row, winners) in enumerate(zip(routes, winning, strict=True)):
        active = row[row >= 0].tolist()
        require(len(set(active)) == len(active), "duplicate route")
        ranks[q] = next((r for r, route in enumerate(active, 1) if route in winners), 0)
    return ranks


def merged_groups(family, repeated):
    """Transitive union of the original groups and every repeated structural token."""
    parent = list(range(len(family)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, (member, tokens) in enumerate(zip(family, repeated, strict=True)):
        # Distinguish existing group IDs and extra tokens even when both are integers.
        for token in [(0, member), *((1, t) for t in tokens)]:
            a, b = root(i), root(first.setdefault(token, i))
            parent[max(a, b)] = min(a, b)
    return np.array([root(i) for i in range(len(parent))])


def exact_sign(contrasts):
    """Exact two-sided sign-flip probability for integer family Hit@25 differences."""
    threshold = abs(int(sum(contrasts)))
    counts = {0: 1}
    for value in map(int, contrasts):
        if not value:
            continue
        updated = {}
        for current, count in counts.items():
            for change in (-value, value):
                new = current + change
                updated[new] = updated.get(new, 0) + count
        counts = updated
    return sum(n for s, n in counts.items() if abs(s) >= threshold) / sum(counts.values())


def rr_sign(contrasts):
    """Use exact rational arithmetic for RR ties even for sampled sign patterns."""
    weight = contrasts[contrasts != 0]
    threshold = abs(weight.sum())
    if len(weight) <= 16:
        values = np.zeros(1, np.int64)
        for w in weight:
            values = np.concatenate((values + w, values - w))
        return float(np.mean(np.abs(values) >= threshold)), True
    rng = np.random.default_rng(71312)
    draws, count = 131_071, 1
    for i in range(0, draws, 4096):
        signs = rng.integers(0, 2, size=(min(draws - i, 4096), len(weight)), dtype=np.int8)
        count += int(np.count_nonzero(np.abs((2 * signs - 1) @ weight) >= threshold))
    return count / (draws + 1), False


def paired(left, right, families):
    """Sum within connected families, including zero-difference owners in all denominators."""
    _, group, counts = np.unique(families, return_inverse=True, return_counts=True)
    delta = np.stack(((left > 0).astype(np.int64) - (right > 0), UNITS[left] - UNITS[right]), axis=1)
    totals = np.zeros((len(counts), 2), dtype=np.int64)
    np.add.at(totals, group, delta)
    result = {
        "groups": len(counts),
        "largest": int(counts.max()),
        "both_hit": int(np.sum((left > 0) & (right > 0))),
        "query_only": int(np.sum(delta[:, 0] == 1)),
        "placebo_only": int(np.sum(delta[:, 0] == -1)),
    }
    for i, (key, unit) in enumerate((("hit", 1), ("rr", UNIT))):
        x = totals[:, i]
        p, exact = (exact_sign(x), True) if i == 0 else rr_sign(x)
        drop = (x.sum() - x) / ((len(group) - counts) * unit) if len(counts) > 1 else None
        result[key] = {
            "positive": int((x > 0).sum()),
            "negative": int((x < 0).sum()),
            "delta": float(x.sum() / (len(group) * unit)),
            "equal_group": float(np.mean(x / counts) / unit),
            "drop_one": [float(drop.min()), float(drop.max())] if drop is not None else None,
            "p": p,
            "exact": exact,
        }
    return result


def summaries(ranks, mask):
    if not mask.any():
        return {"n": 0}
    out = {"n": int(mask.sum())}
    for key, values in ranks.items():
        out[key] = {"hits": int((values[mask] > 0).sum()), "rr": float(UNITS[values[mask]].mean() / UNIT)}
    return out


def structural_distance(query, train, block=24):
    """Independent all-pairs nearest check, integer threshold including .65 ties."""
    require(query.dtype == train.dtype == np.uint64 and len(train) > 0, "wrong fingerprint bank")
    a, b = (np.bitwise_count(bits).sum(axis=1, dtype=np.int32) for bits in (query, train))
    require(a.min() > 0 and b.min() > 0, "empty fingerprint")
    peaks = np.empty(len(a))
    for first in range(0, len(a), block):
        loc = slice(first, first + block)
        shared = np.bitwise_count(query[loc, None, :] & train[None, :, :]).sum(axis=2, dtype=np.int32)
        union = a[loc, None] + b[None, :] - shared
        require(np.all(20 * shared < 13 * union), "admitted near neighbour")
        peaks[loc] = (shared / union).max(axis=1)
    return peaks
