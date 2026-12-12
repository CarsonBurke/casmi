"""Candidate-local evidence from independent edit paths in an observed parent inventory.

For k independent parents, there are k(k-1)/2 unordered pairs. A pair
whose two members also share J−1 other children contributes 1/J, split by
provenance and transition. Background agreement is measured on other
products each donor admits, counting singletons without materializing them.
"""

from __future__ import annotations

import numpy as np

from casmi.inverse import analog_memory_odds as odds
from casmi.inverse import convergent_rank as rank
from casmi.inverse import local_parent, local_transduction

NAMES = (
    "unique_pairs",
    "cross_shift",
    "cross_rule",
    "cross_operation",
    "both_natural",
    "either_natural",
    "natural_cross_shift",
    "both_primary",
    "effective",
    "other_multiplicity",
    "poisson",
    "geometric",
    "natural_parents",
    "primary_parents",
)


def endpoints(groups, req, moves, left, right, shift):
    """Resolve emitted representative directions in native motion order."""
    stride = len(shift)
    if len(req) != len(moves) or np.any(req < 0) or np.any(req >= stride):
        raise ValueError("invalid action address")
    rule = (moves & np.uint64(65535)).astype(np.int32) - 1
    if (
        np.any(rule < 0)
        or np.any(rule >= len(local_parent.INDEX))
        or not np.array_equal(local_parent.INDEX.ravel()[rule], shift[req])
    ):
        raise ValueError("action changes a different formula")
    position = groups * np.int64(stride) + req
    order = np.argsort(position)
    address = position[order]
    if np.any(address[1:] == address[:-1]):
        raise ValueError("duplicate parent per child")

    def find(keys):
        i = np.searchsorted(address, keys)
        if np.any(i >= len(address)) or not np.array_equal(address[i], keys):
            raise ValueError("missing representative action")
        return rule[order[i]]

    return find(left), find(right)


def decompose(counts, ptr, key, pairs, natural, tier, width, shift, groups, req, moves):
    """Read pair keys from convergent_rank.representatives in its native product order.

    The concentration covariates apply to multi-parent proposals only.
    Zero means no independent agreement comparison was observed.
    """
    n, stride = len(counts), len(width)
    owner = np.repeat(np.arange(n), np.diff(ptr))
    if (
        np.any(counts < 0)
        or np.any(np.diff(ptr) != counts * (counts - 1) // 2)
        or len(key) != len(owner)
        or not all(len(x) == stride for x in (natural, tier, shift))
    ):
        raise ValueError("invalid independent class axis")
    first, second = np.divmod(key, stride)
    if np.any(first >= second) or np.any(first < 0):
        raise ValueError("parent pair must be strictly ordered")
    left, right = owner * stride + first, owner * stride + second
    a, b = endpoints(groups, req, moves, left, right, shift)
    op = local_transduction.RULES[:, 0]
    _, ix, freq = np.unique(key, return_counts=True, return_inverse=True)
    discount = 1.0 / freq[ix.ravel()]
    if not np.allclose(np.bincount(owner, weights=discount, minlength=n), pairs, atol=1e-10, rtol=1e-10):
        raise ValueError("shared sibling evidence drift")
    result = np.zeros((n, len(NAMES)), np.float32)

    def masked(name, condition):
        result[:, NAMES.index(name)] = np.bincount(owner, weights=condition * discount, minlength=n)

    cross = shift[first] != shift[second]
    both = natural[first] & natural[second]
    masked("unique_pairs", discount == 1)
    masked("cross_shift", cross)
    masked("cross_rule", a != b)
    masked("cross_operation", op[a] != op[b])
    masked("both_natural", both)
    masked("either_natural", natural[first] | natural[second])
    masked("natural_cross_shift", both & cross)
    masked("both_primary", ~(tier[first] | tier[second]))

    # One incidence per retained representative. Products discarded because
    # fewer than two classes meet contribute zero additional parents.
    address = np.unique(np.concatenate((left, right)))
    row, donor = np.divmod(address, stride)
    k = np.bincount(row, minlength=n)
    active = k > 0
    if not np.array_equal(k, np.where(counts >= 2, counts, 0)):
        raise ValueError("incomplete independent pair coverage")
    if not len(row):
        return result
    volume = width[donor]
    if np.any(volume <= 0):
        raise ValueError("zero-volume representative")
    t = 0.5 * (np.sqrt(1 + 8 * pairs) - 1)
    total = np.bincount(donor, weights=t[row], minlength=stride)
    other = np.maximum(0.0, total[donor] - t[row])
    if np.any((volume == 1) & (other > 1e-8)):
        raise ValueError("donor has more contacts than legal positions")
    # Equal weight per donor guards against one chemically expansive
    # transition inflating the expected multiplicity of all other parents.
    mean = np.bincount(row, weights=other / np.maximum(1, volume - 1), minlength=n)
    mean[active] /= k[active]
    power = np.bincount(row, weights=1.0 / volume, minlength=n)
    mu = mean[active] + 0.5 * power[active] / np.square(k[active].astype(np.float64))
    result[active, NAMES.index("effective")] = 1 + t[active]
    result[:, NAMES.index("other_multiplicity")] = mean
    result[active, NAMES.index("poisson")] = odds.poisson(t[active], mu)
    result[active, NAMES.index("geometric")] = odds.geometric(t[active], mu)
    for name, flags in (("natural_parents", natural), ("primary_parents", ~tier)):
        result[:, NAMES.index(name)] = np.bincount(row, weights=flags[donor], minlength=n)
    if not np.isfinite(result).all():
        raise ValueError("undefined support statistics")
    return result


def features(candidates, source, in_natural, rows):
    """Return columns in NAMES, indexed by private price position before alias removal."""
    counts = candidates["counts"][:, -1]
    req = candidates["request"]
    eq = source["eq"]
    ptr, key, mass, _ = rank.representatives(
        candidates["path"],
        req,
        eq,
        source["skeleton"],
        source["score"],
        source["sid"],
        candidates["legal"],
        counts,
    )
    order = rows["order"]
    if (
        not np.array_equal(np.maximum(1, counts[order]), rows["support"])
        or not np.allclose(mass, candidates["opportunity"][:, -1], atol=1e-8, rtol=1e-6)
        or not np.array_equal(candidates["ptr"], rows["ptr"])
    ):
        raise ValueError("independent class order drift")
    parent_groups = np.repeat(np.arange(len(counts)), np.diff(candidates["path"]))
    pair = np.empty_like(rows["pair"])
    pair[order] = rows["pair"]
    out = decompose(
        counts,
        ptr,
        key,
        pair,
        in_natural[eq],
        source["tier"],
        candidates["legal"][eq],
        source["shift"][eq],
        parent_groups,
        req,
        candidates["move"],
    )
    return out[order]
