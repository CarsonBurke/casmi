"""Interleave weighted owner exposures while balancing both physical incidence orders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.discovery.refit_model_data import require


@dataclass(frozen=True, slots=True, eq=False)
class Plan:
    order: np.ndarray
    valid: np.ndarray
    cap: tuple[int, ...]
    sentinel: tuple[int, ...]
    counts: tuple[int, int]
    useful: tuple[float, ...]


def select(index, targets, scale, weights, include_inactive):
    n, width = index.shape
    require(
        index.dtype == np.int32
        and targets.dtype == np.int64
        and targets.shape == (n,)
        and (targets >= 0).all()
        and (targets <= width).all(),
        "invalid mixed ownership",
    )
    reached = targets < width
    live = (index > 0).sum(1)
    require(np.all(targets[reached] < live[reached]), "answer on padding")
    multiplier = np.ones(n, np.float64) if weights is None else np.asarray(weights, np.float64)
    require(
        multiplier.shape == (n,)
        and (multiplier >= 0).all()
        and np.isfinite(multiplier).all()
        and np.isfinite(scale)
        and scale >= 0,
        "invalid exposure frequencies",
    )
    rate = multiplier * scale
    use = (rate > 0) & (include_inactive | (reached & (live > 1)))
    return np.flatnonzero(use), rate[use]


def _draw(rng, weights):
    # Each owner appears floor(w) or ceil(w) times. The expected fractional
    # excess is proportional to the remainder, up to rounding per-role volume.
    fixed = weights.astype(np.int64)
    rows = np.repeat(np.arange(len(weights)), fixed)
    rest = weights - fixed
    count = int(np.rint(rest.sum()))
    if count:
        seq = rng.permutation(len(weights))
        cumulative = rest[seq].cumsum()
        # Condition on the rounded volume without allowing any fractional
        # draw to occupy two ranks of the unit-spaced systematic grid.
        edge = cumulative[-1] - count
        shift = rng.uniform(max(0.0, edge), min(1.0, 1.0 + edge))
        pos = np.searchsorted(cumulative, np.arange(count) + shift, side="right")
        rows = np.r_[rows, seq[pos]]
    return rows


def _one(rng, cost, split, rates, batch):
    first = _draw(rng, rates[:split])
    second = _draw(rng, rates[split:]) + split
    counts = (len(first), len(second))
    require(sum(counts) > 0, "no scheduled owner")
    groups = (sum(counts) + batch - 1) // batch
    pad = groups * batch - sum(counts)
    sample = np.r_[first, second]
    cheap = int(sample[cost[sample].sum(1).argmin()])
    metric = cost / np.maximum(cost[sample].mean(0), 1.0)
    bands = []
    ends = []
    for chosen in (first, second):
        if not len(chosen):
            continue
        deviation = np.linalg.norm(metric[chosen] - metric[chosen].mean(0), axis=1)
        ids = chosen[np.argsort(-deviation * rng.uniform(0.85, 1.15, len(chosen)))]
        amount = (len(ids) // groups) * groups
        bands.extend(ids[:amount].reshape(-1, groups))
        ends.append(ids[amount:])
    # Full homogeneous stripes give identical per-role count to every
    # batch. The remainder claims at most one additional slot per role.
    suffix = np.concatenate(ends)
    if len(suffix) > groups:
        for tail in ends:
            bands.append(np.r_[tail, np.full(groups - len(tail), -1, np.int64)])
        pad -= 2 * groups - len(suffix)
        suffix = suffix[:0]
    if pad or len(suffix):
        bands.extend(np.r_[suffix, np.full(pad, -1, np.int64)].reshape(-1, groups))
    require(len(bands) == batch, "invalid occupancy")
    candidates = np.stack(bands)
    masked = np.where(candidates < 0, cheap, candidates)
    distance = np.linalg.norm(metric[masked].std(axis=1), axis=1)
    dirs = np.c_[np.eye(4), [1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 1]]
    order = np.empty((groups, batch), np.int32)
    load = np.zeros((groups, 4))
    for col, j in enumerate(np.argsort(-distance)):
        values = metric[masked[j]]
        choices = np.argsort(values @ dirs, axis=0)
        places = np.argsort(-(load @ dirs), axis=0)
        mapping = np.empty_like(choices)
        np.put_along_axis(mapping, places, choices, axis=0)
        scores = values[mapping] + load[:, None, :]
        best = np.square(scores - scores.mean(0)).sum(axis=(0, 2)).argmin()
        load = scores[:, best]
        order[:, col] = candidates[j, mapping[:, best]]
    rng.shuffle(order, axis=0)
    valid = order >= 0
    order[~valid] = cheap
    for lo, hi, count in ((0, split, counts[0]), (split, len(cost), counts[1])):
        per_batch = (valid & (order >= lo) & (order < hi)).sum(1)
        require(per_batch.sum() == count and np.ptp(per_batch) <= 1, "unbalanced population")
    return order, valid, counts


def schedule(cost, split, rates, epochs=4, batch=128):
    require(
        cost.ndim == 2
        and cost.shape == (len(rates), 4)
        and len(cost) > 0
        and (cost >= 0).all()
        and rates.ndim == 1
        and (rates >= 0).all()
        and np.isfinite(rates).all()
        and rates.sum() < 2**31
        and 0 <= split <= len(cost)
        and type(epochs) is int
        and epochs > 0
        and type(batch) is int
        and batch > 0,
        "invalid mixed training schedule",
    )
    rng = np.random.default_rng(37883)
    ids, valid, amount = zip(*(_one(rng, cost, split, rates, batch) for _ in range(epochs)), strict=True)
    order = np.stack(ids)
    live = np.stack(valid)
    sizes = cost[order].sum(2)

    def bound(v):
        return tuple(max(256, ((int(n) + 255) // 256) * 256) for n in v.max((0, 1)))

    cap = bound(sizes)
    sentinel = bound(sizes[..., :2] + sizes[..., 2:])
    useful = cost[order[live]].sum(0) / np.array(cap) / (epochs * order.shape[1])
    return Plan(order, live, cap, sentinel, amount[0], tuple(map(float, useful)))
