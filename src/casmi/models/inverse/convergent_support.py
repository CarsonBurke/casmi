"""Support for one proposal from genuinely different parent equations within one query."""

import numpy as np
from numba import njit

from casmi.metric import TIE_RTOL


@njit(cache=True)
def merge(classes, i, j):
    """Transitive closure is conservative when one equivalence bridges two others."""
    source = classes[j]
    dest = classes[i]
    if source != dest:
        for h in range(len(classes)):
            if classes[h] == source:
                classes[h] = dest


@njit(cache=True)
def effective(classes, width):
    votes = np.zeros(len(classes), np.float64)
    for i, c in enumerate(classes):
        votes[c] = max(votes[c], 1.0 / width[i])
    return np.count_nonzero(votes), votes.sum()


@njit(cache=True, nogil=True)
def count(skeleton, price, width):
    """One support unit per independent class. Cap its weight at its strongest path.

    Equality of the drawn heavy skeleton conservatively contains metric aliases.
    Separately collapse parents the retrieval model cannot distinguish on this query.
    """
    n = len(width)
    physical = np.arange(n)
    latent = np.arange(n)
    joint = np.arange(n)
    opportunity = 0.0
    for i in range(n):
        if skeleton[i] == 0 or width[i] < 1 or not np.isfinite(price[i]):
            raise ValueError("invalid parent evidence")
        opportunity += 1.0 / width[i]
        for j in range(i):
            same = skeleton[i] == skeleton[j]
            close = abs(price[i] - price[j]) <= TIE_RTOL * max(1.0, abs(price[i]), abs(price[j]))
            if same:
                merge(physical, i, j)
            if close:
                merge(latent, i, j)
            if same or close:
                merge(joint, i, j)
    s, sw = effective(physical, width)
    nt, lw = effective(latent, width)
    k, kw = effective(joint, width)
    return (n, s, nt, k), (opportunity, sw, lw, kw)


@njit(cache=True, nogil=True)
def join(start, stop, equation, score, skeleton, source, first, width, control, profile, screen, base, prior):
    """Per-query merge. Digests are a prefilter and must be verified before pricing.

    One private slot of the old writer marks a known product, even when none
    of the new parents are eligible. Every novel product needs two witnesses.
    """
    full = len(prior)
    for r in range(start, stop):
        full += width[equation[r]]
    digest = np.empty(full, np.uint64)
    request = np.empty(full, np.int32)
    move = np.empty(full, np.uint64)
    pos = 0
    for r in range(start, stop):
        eq = equation[r]
        h = first[eq]
        n = width[eq]
        if source[eq] == 0:
            tape = control[h : h + n]
        elif source[eq] == 1:
            tape = profile[h : h + n]
        elif source[eq] == 2:
            tape = screen[h : h + n]
        else:
            raise ValueError("unpriced source")
        for j in range(n):
            request[pos] = r
            digest[pos] = tape[j, 0]
            move[pos] = tape[j, 1]
            pos += 1
    for h in range(len(prior)):
        request[pos] = -1 - base - h
        digest[pos] = prior[h]
        pos += 1

    rank = np.argsort(digest)
    proposed = np.empty(full, np.uint64)
    old = np.empty(full, np.int32)
    counts = np.empty((full, 4), np.int32)
    powers = np.empty((full, 4), np.float32)
    parent = np.empty(full, np.int32)
    handle = np.empty(full, np.uint64)
    endpoints = paths = left = physical = structural = priced = 0
    while left < full:
        key = digest[rank[left]]
        right = left + 1
        while right < full and digest[rank[right]] == key:
            right += 1
        if right - left == 1 and request[rank[left]] >= 0:
            left = right
            continue
        slot = -1
        previous = paths
        for j in range(left, right):
            q = rank[j]
            if request[q] < 0:
                if slot >= 0:
                    raise ValueError("repeated control drawing")
                slot = -1 - request[q]
            else:
                parent[paths] = request[q]
                handle[paths] = move[q]
                paths += 1
        req = parent[previous:paths]
        if len(req) > 1:
            eq = equation[req]
            votes, support = count(skeleton[eq], score[req], width[eq])
            physical += 1
            structural += int(votes[1] >= 2)
            priced += int(votes[2] >= 2)
        elif len(req) == 1:
            votes = (1, 1, 1, 1)
            v = 1.0 / width[equation[req[0]]]
            support = (v, v, v, v)
        else:
            votes = (0, 0, 0, 0)
            support = (0.0, 0.0, 0.0, 0.0)
        if slot >= 0 or votes[-1] >= 2:
            proposed[endpoints] = key
            old[endpoints] = slot
            for k in range(4):
                counts[endpoints, k] = votes[k]
                powers[endpoints, k] = support[k]
            endpoints += 1
        else:
            paths = previous
        left = right
    return (
        proposed[:endpoints].copy(),
        old[:endpoints].copy(),
        counts[:endpoints].copy(),
        powers[:endpoints].copy(),
        parent[:paths].copy(),
        handle[:paths].copy(),
        (full - len(prior), physical, structural, priced),
    )
