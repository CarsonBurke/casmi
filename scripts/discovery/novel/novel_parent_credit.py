"""Batch adjudication on fixed ragged submission prefixes, including ties at slot 25."""

import numpy as np

from casmi import metric
from scripts.discovery import unified_grade
from scripts.discovery.frontier_real import require


def partial(off, scores, correct):
    """Each issued prefix has at most one copy of the answer's equivalence class."""
    n = len(off) - 1
    row = np.repeat(np.arange(n), np.diff(off))
    require(
        len(row) == len(correct) == len(scores)
        and np.isfinite(scores).all()
        and np.bincount(row[correct], minlength=n).max() <= 1,
        "invalid price or duplicate correct key in prefix",
    )
    answer = np.full(n, -np.inf)
    answer[row[correct]] = scores[correct]
    above, tied = metric.place(scores, answer[row])
    counts = np.column_stack(
        (np.bincount(row[above], minlength=n), np.bincount(row[tied & ~correct], minlength=n))
    )
    counts[~np.isfinite(answer), 0] = metric.MAX_RANK
    return unified_grade.credit(counts)


def catalogue(indexed, targets):
    rows, cols = np.nonzero(np.isfinite(indexed))
    off = np.r_[0, np.bincount(rows, minlength=len(indexed)).cumsum()]
    return partial(off, indexed[rows, cols], targets[rows] == cols)


def outputs(issued, scores, links, indexed, targets, hits, *, mixed):
    """Map local candidate addresses to signed graph slots without sampling nonwinners."""
    n, width = indexed.shape
    k = len(scores)
    p = issued["shift"].shape[-1] if mixed else 1
    name = "mixed_" if mixed else ""
    off, pos = issued[name + "off"], issued[name + "position"]
    groups = n * k * p
    require(len(off) == groups + 1 and off[-1] == len(pos) and (pos >= 0).all(), "unknown position")
    group = np.repeat(np.arange(groups), np.diff(off))
    owner = group // (k * p)
    fresh = pos >= width if mixed else np.ones(len(pos), bool)
    catalog = ~fresh
    q, arm = owner[fresh], (group[fresh] // p) % k
    slot = links["ptr"][q] + pos[fresh] - (width if mixed else 0)
    require((slot < links["ptr"][q + 1]).all(), "owner overflow")
    physical = np.unique(links["slots"][slot])
    saved = np.searchsorted(issued["physical"], physical)
    require(
        np.array_equal(issued["physical"][saved], physical) and (issued["smiles"][saved] != b"").all(),
        "unemitted drawing",
    )
    correct = np.empty(len(pos), bool)
    correct[catalog] = pos[catalog] == targets[owner[catalog]]
    correct[fresh] = hits[slot]
    prices = np.empty(len(pos), np.float64)
    prices[catalog] = indexed[owner[catalog], pos[catalog]]
    prices[fresh] = scores[arm, slot]
    if mixed:
        prices[fresh] += issued["shift"][q, arm, group[fresh] % p]
    rank = np.arange(len(pos)) - off[group]
    require((np.diff(prices)[rank[1:] != 0] <= 0).all(), "sealed prefix not ordered")
    credit = partial(off, prices, correct).reshape(n, k, p, 3)
    written = np.column_stack(
        [np.bincount(group[fresh & (rank < limit)], minlength=groups) for limit in (1, metric.MAX_RANK)]
    ).reshape(n, k, p, 2)
    return credit, written
