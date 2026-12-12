from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.special import expit

TOL = 1e-10


def unpack(n, margins):
    if n < 1 or margins.shape != (n * (n - 1) // 2,) or not np.isfinite(margins).all():
        raise ValueError("invalid signed edge tape")
    d = np.zeros((n, n))
    d[np.triu_indices(n, 1)] = margins
    return d - d.T


def _bt(d):
    if len(d) == 1:
        return np.zeros(1)
    log_win = -np.logaddexp(0.0, -d)
    np.fill_diagonal(log_win, -np.inf)

    def total(x):
        return np.logaddexp.reduce(np.sort(x), axis=1)

    return total(log_win) - total(log_win.T)


def strict_order(d):
    n = len(d)
    doubled = (d > 0).sum(axis=1) + (d >= 0).sum(axis=1) - 1
    order = np.argsort(-doubled)
    k = np.arange(1, n + 1)
    ends = k[doubled[order].cumsum() == k * (2 * n - k - 1)]
    prefix = np.empty(n, np.int64)
    rank = np.empty(n)
    lo = 0
    for hi in ends:
        block = order[lo:hi]
        prefix[block] = hi
        rank[block] = n - hi
        if hi - lo > 1:
            inside = _bt(d[np.ix_(block, block)])
            rank[block] += np.searchsorted(np.sort(inside), inside)
        lo = hi
    return rank, prefix


def rank(d):
    if (
        d.ndim != 2
        or d.shape != (len(d), len(d))
        or len(d) == 0
        or not np.isfinite(d).all()
        or not np.array_equal(d, -d.T)
    ):
        raise ValueError("require a nonempty complete antisymmetric matrix")
    strict, prefix = strict_order(d)
    return dict(ls=d.mean(1), bt=_bt(d), strict_bt=strict), prefix


def reversal(delta, removable):
    gap = delta.sum()
    take = np.flatnonzero(removable)
    if abs(gap) <= TOL or not len(take):
        return take[:0]
    cost = delta[take] * np.sign(gap)
    order = np.argsort(-cost)
    flip = np.flatnonzero(cost[order].cumsum() > abs(gap) + TOL)
    return take[order[: flip[0] + 1]] if len(flip) else take[:0]


def _compare(d, scores, prefix, a, b):
    result = Counter(pairs=1, direct_conflict=int(d[a, b] < 0), direct_tie=int(d[a, b] == 0))
    tail = prefix > max(prefix[a], prefix[b])
    beaten = (d[a] > 0) & (d[b] > 0)
    if np.any(tail & ~beaten):
        raise ValueError("invalid strict cut")
    for name, terms in (("ls", d[a] - d[b]), ("bt", expit(d[a]) - expit(d[b]))):
        for kind, available in (("tail", tail), ("beaten", beaten)):
            result[kind + "_eligible"] = int(available.any())
            remove = reversal(terms, available)
            if not len(remove):
                continue
            key = name + "_" + kind
            result[key + "_flip"] += 1
            result[key + "_single"] += int(len(remove) == 1)
            result[key + "_removed"] += len(remove)
            keep = np.ones(len(d), bool)
            keep[remove] = False
            smaller, _ = rank(d[np.ix_(keep, keep)])
            i, j = (keep.cumsum() - 1)[[a, b]]
            delta = scores[name][a] - scores[name][b]
            if np.sign(delta) == 0 or np.sign(delta) != -np.sign(smaller[name][i] - smaller[name][j]):
                raise ValueError("deletion did not reverse the comparison")
            if kind == "tail":
                core = ~tail
                after = smaller["strict_bt"][core[keep]]
                if not np.array_equal(after + len(remove), scores["strict_bt"][core]):
                    raise ValueError("strict order depends on defeated outsiders")
    return result


def _leader(v):
    top = np.flatnonzero(v == v.max())
    return top[0] if len(top) == 1 else None


def diagnose(d, scores, prefix, formula=None):
    n = len(d)
    report = Counter(
        slates=1,
        candidates=n,
        edges=n * (n - 1) // 2,
        dominant_winner=int(prefix.min() == 1),
        leading_block_size=int(prefix.min()),
        strict_cut=int(prefix.min() < n),
    )
    ls = scores["ls"]
    full = _leader(ls)
    shortlist = ls >= np.partition(ls, -min(n, 8))[-min(n, 8)]
    report["late_eligible"] = int(not shortlist.all())
    if not shortlist.all():
        local, _ = rank(d[np.ix_(shortlist, shortlist)])
    for name, v in scores.items():
        winner = _leader(v)
        report[name + "_inverted_edges"] = int(((d > 0) & (v[:, None] < v[None, :])).sum())
        report[name + "_tied_leaders"] = int(winner is None)
        if winner is None:
            continue
        report[name + "_leader_defeated"] = int((d[winner] < 0).any())
        report[name + "_different_leader"] = int(full is not None and winner != full)
        if shortlist.all():
            continue
        if not shortlist[winner]:
            report[name + "_leader_dropped"] = 1
            continue
        other = _leader(local[name])
        report[name + "_late_tied"] = int(other is None)
        if other is not None:
            report[name + "_late_flip"] = int(winner != np.flatnonzero(shortlist)[other])

    if full is not None and n >= 2:
        a, b = np.argsort(-ls)[:2]
        if np.sum(ls == ls[b]) == 1:
            pair = _compare(d, scores, prefix, a, b)
            report.update(pair)
            if formula is not None and formula[a] == formula[b]:
                report.update({"same_" + key: value for key, value in pair.items()})
    return report
