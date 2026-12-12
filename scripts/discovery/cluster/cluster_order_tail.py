"""Bound the two unresolved graph widths without changing the 42074 exposure."""

import math
import random

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import cluster_order as io
from scripts.discovery import writer_balanced as archive
from scripts.discovery.cluster_order_check import COST
from scripts.discovery.refit_model_data import digest, require


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def fill(a, u):
    b = a.copy()
    b[u] = 0
    for v in bits(a[u]):
        b[v] = (a[v] | a[u]) & ~((1 << u) | (1 << v))
    return b


def exact(graph, k, limit=50000):
    # After elimination, paths whose interiors lie among the removed
    # vertices determine all fill edges. The surviving mask suffices.
    failed = set()

    def visit(a, live):
        if not live:
            return []
        if live in failed:
            return None
        if len(failed) >= limit:
            raise OverflowError
        choices = []
        for u in bits(live):
            d = a[u].bit_count()
            if d > k:
                continue
            common = a[u]
            gaps = 0
            for v in bits(a[u]):
                missed = a[u] & ~(a[v] | (1 << v))
                gaps += missed.bit_count()
                if missed:
                    common &= (1 << v) | (missed if missed.bit_count() == 1 else 0)
            if common or not d:
                # Contract to a common endpoint of all missing edges.
                # The resulting minor coincides with clique fill, and
                # adding the bag back requires width d <= k.
                choices = [(gaps, d, u)]
                break
            choices.append((gaps, d, u))
        for _, _, u in sorted(choices):
            rest = visit(fill(a, u), live ^ (1 << u))
            if rest is not None:
                return [u, *rest]
        failed.add(live)
        return None

    try:
        order = visit(graph, (1 << len(graph)) - 1)
    except OverflowError:
        return "limit", None, len(failed)
    return ("feasible" if order else "excluded"), order, len(failed)


def minor(graph, rng):
    a = graph.copy()
    bound = 0
    while any(a):
        u = min((v for v, m in enumerate(a) if m), key=lambda v: (a[v].bit_count(), rng.random()))
        bound = max(bound, a[u].bit_count())
        v = min(bits(a[u]), key=lambda v: ((a[u] & a[v]).bit_count(), rng.random()))
        a[v] = (a[u] | a[v]) & ~((1 << u) | (1 << v))
        for w in bits(a[u] & ~(1 << v)):
            a[w] = (a[w] & ~(1 << u)) | (1 << v)
        a[u] = 0
    return bound


def greedy(graph, rng):
    live = (1 << len(graph)) - 1
    seq = []
    a = graph
    use_fill = rng.random() < 0.5
    while live:

        def key(u, a=a):
            d = a[u].bit_count()
            missing = sum((a[u] & ~(a[v] | (1 << v))).bit_count() for v in bits(a[u]))
            return (missing, d, rng.random()) if use_fill else (d, 0, rng.random())

        u = min(bits(live), key=key)
        seq.append(u)
        a = fill(a, u)
        live ^= 1 << u
    return np.asarray(seq, np.int64)


@njit(cache=True)
def score(a, order, b, scratch):
    b[:, :] = a
    width = total = volume = 0
    for u in order:
        d = 0
        for v in range(len(a)):
            if b[u, v]:
                b[v, u] = 0
                scratch[d] = v
                d += 1
        if d >= len(COST):
            return 100.0, 100
        for i in range(d):
            v = scratch[i]
            for j in range(i):
                w = scratch[j]
                b[v, w] = b[w, v] = 1
        width = max(width, d)
        volume += COST[d]
        total += d
    return width + math.log(volume + total * 1e-5) * 0.03, width


@njit(cache=True)
def improve(a, current, draws):
    scratch = np.empty(len(a), np.int32)
    b = np.empty_like(a)
    cost, _ = score(a, current, b, scratch)
    best = cost
    result = current.copy()
    trial = current.copy()
    for t in range(len(draws)):
        i = int(draws[t, 0] * len(a))
        j = int(draws[t, 1] * len(a))
        trial[:] = current
        step = 1 if i < j else -1
        for k in range(i, j, step):
            trial[k] = trial[k + step]
        trial[j] = current[i]
        new, _ = score(a, trial, b, scratch)
        temp = 0.026 * (1 - t / len(draws)) ** 2
        if new <= cost or draws[t, 2] < math.exp((cost - new) / temp):
            current[:] = trial
            cost = new
            if new < best:
                best = new
                result[:] = trial
    return best, result


def arrange(graph, order):
    a = graph
    rank = {u: i for i, u in enumerate(order)}
    children = [[] for _ in graph]
    cost = [0] * len(graph)
    peak = [0] * len(graph)
    bags = [0] * len(graph)
    for u in order:
        bags[u] = a[u]
        cost[u] = int(COST[a[u].bit_count()])
        if a[u]:
            p = min(bits(a[u]), key=rank.get)
            children[p].append(u)
        children[u].sort(key=lambda v: cost[v] - peak[v])
        pending = 0
        for v in children[u]:
            peak[u] = max(peak[u], peak[v] + pending)
            pending += cost[v]
        peak[u] = max(peak[u], pending + cost[u])
        a = fill(a, u)

    def emit(u):
        for v in children[u]:
            yield from emit(v)
        yield u

    result = list(emit(order[-1]))
    require(sorted(result) == list(range(len(graph))), "bad order")
    a = graph
    for u in result:
        require(a[u] == bags[u], "changed separator")
        a = fill(a, u)
    return dict(
        upper=max(mask.bit_count() for mask in bags), volume=sum(cost), peak=peak[order[-1]], order=result
    )


def solve(x, i):
    rng = random.Random(811)
    draws = np.random.default_rng(811)
    seq = x.order[slice(*x.atom_off[i : i + 2])].astype(np.int64)
    graph = [0] * len(seq)
    a = np.zeros((len(seq), len(seq)), np.uint8)
    for j in range(*x.bond_off[i : i + 2]):
        u, v = int(x.src[j]), int(x.dst[j])
        graph[u] |= 1 << v
        graph[v] |= 1 << u
        a[u, v] = a[v, u] = 1
    lower = max(minor(graph, rng) for _ in range(60))
    trials = []
    candidates = [seq]
    for k in range(lower, 5):
        status, order, count = exact(graph, k)
        trials.append([k, status, count])
        if order:
            candidates.append(np.array(order))
        if status != "excluded":
            break
        lower = k + 1
    best = 100.0
    winner = seq.copy()
    rounds = 40 if len(seq) > 50 else 6
    for t in range(rounds):
        start = (
            candidates[t] if t < len(candidates) else (winner.copy() if t % 3 == 2 else greedy(graph, rng))
        )
        cost, trial = improve(a, start, draws.random((3100, 3)))
        if cost < best:
            best = cost
            winner = trial
    info = arrange(graph, winner.tolist())
    require(lower <= info["upper"] <= x.width[i], "bounds inconsistent")
    return dict(position=int(x.position[i]), lower=lower, exact=trials, **info)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = {}
        for name in ("history", "prospective"):
            x = io.load(name)
            (i,) = np.flatnonzero(x.width > 4)
            result[name] = solve(x, i)
            print(name, result[name], flush=True)
        archive.publish(
            io.ROOT / "tail.json",
            scope,
            receipt=io.PIN,
            operator=digest(__file__),
            replay=digest("scripts/discovery/cluster/cluster_order_check.py"),
            roles=result,
            allow_promotion=False,
            allow_evaluation=False,
        )
