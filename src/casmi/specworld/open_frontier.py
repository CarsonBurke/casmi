"""Unseeded best-first decoding under a fixed table of categorical scores.

Every heavy pair takes exactly one order including zero. A suffix budget
bounds undecided edges before charges are fixed. After the last positive order,
an exact atom DP conditions charges, valences and H on the chosen topology.
This is a reference search over integer drawings, not a sanitization test.
"""

from __future__ import annotations

import heapq
from itertools import count
from typing import NamedTuple

import numpy as np
from numba import njit

from casmi.specworld.bond_frontier import CERTIFIED_VALENCE_DICT
from casmi.structure.certify import atom_label, certificate, csr

Edges = tuple[tuple[int, int, int], ...]


class Drawing(NamedTuple):
    atoms: tuple[int, ...]
    edges: Edges
    charges: tuple[int, ...]
    hydrogen: tuple[int, ...]
    score: float

    def key(self):
        """Exact constitutional drawing under these labels, no tautomer merge."""
        z = np.array(self.atoms, np.int64)
        zero = np.zeros_like(z)
        label = atom_label(z, self.charges, self.hydrogen, zero, zero)
        adj = csr(len(z), [(i, j) for i, j, _ in self.edges], [d for _, _, d in self.edges])
        code = certificate(label, *adj)
        if not len(code):
            raise ValueError("graph canonicalization refused")
        return code.tobytes()


class Result(NamedTuple):
    drawings: tuple[Drawing, ...]
    expanded: int
    remaining_upper: float


class _Topology(NamedTuple):
    index: int
    left: int
    degree: tuple[int, ...]
    roots: tuple[int, ...]
    components: int
    edges: Edges


class _Sites(NamedTuple):
    edges: Edges
    charge_left: int
    h_left: int
    charges: tuple[int, ...]
    hydrogens: tuple[int, ...]
    choices: tuple
    suffix: tuple


@njit(cache=True)
def _bounds(scores, budget):
    """Best unconstrained remaining logit sum at each exact bond-unit count."""
    n = len(scores)
    best = np.full((n + 1, budget + 1), -np.inf)
    best[n, 0] = 0.0
    for i in range(n - 1, -1, -1):
        for units in range(min(budget, 3 * (n - i)) + 1):
            for d in range(min(3, units) + 1):
                best[i, units] = max(best[i, units], scores[i, d] + best[i + 1, units - d])
    return best


def _budgets(allowed, h, totals, parts):
    # Bit v means that summed valence v exists at the indicated net charge.
    by_q = {0: 1}
    for options in allowed:
        updated = {}
        for q0, mask in by_q.items():
            for q, v, _ in options:
                updated[q0 + q] = updated.get(q0 + q, 0) | (mask << v)
        by_q = updated
    bits = 0
    for q in totals:
        bits |= by_q.get(q, 0)
    n = len(allowed)
    # B = (total valence - total H)/2. Even cycles and charged states need
    # no special case. Leave exact valence matching until the degrees are known.
    largest = min(3 * n * (n - 1) // 2, (bits.bit_length() - 1 - h) // 2)
    return [b for b in range(n - max(parts), largest + 1) if bits & (1 << (2 * b + h))]


def _sites(degree, allowed, h_scores, h):
    choices = tuple(
        tuple((q, v - d, score + h_scores[i, v - d]) for q, v, score in states if d <= v <= d + h)
        for i, (states, d) in enumerate(zip(allowed, degree, strict=True))
    )
    # suffix[i][q,h] bounds the best charges of all atoms from i onward.
    suffix = [{} for _ in range(len(degree) + 1)]
    suffix[-1][0, 0] = 0.0
    for i in reversed(range(len(degree))):
        row = suffix[i]
        for q, hs, score in choices[i]:
            for (rest_q, rest_h), tail in suffix[i + 1].items():
                if rest_h + hs <= h:
                    key = q + rest_q, hs + rest_h
                    row[key] = max(row.get(key, -np.inf), score + tail)
    return choices, tuple(suffix)


def _options(values, name, lo, hi):
    values = np.asarray(values)
    if (
        values.ndim != 1
        or not len(values)
        or values.dtype.kind not in "iu"
        or int(values.min()) < lo
        or int(values.max()) > hi
    ):
        raise ValueError(f"invalid {name}")
    return tuple(dict.fromkeys(map(int, values)))


def _scores(data, n, width):
    if data is None:
        return np.zeros((n, width))
    a = np.asarray(data, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != n or a.shape[1] < width or not np.isfinite(a).all():
        raise ValueError("missing or nonfinite atom logits")
    return a - a.max(1, keepdims=True)


def _row_ceiling(edges, u, v):
    """An interchangeable atom cannot outrank an indistinguishable predecessor.

    In upper-triangle row order, if consecutive columns share their prior
    history, a larger order in the second column would improve the entire
    prefix by exchanging the two atoms. A lexicographic maximum survives.
    """
    if v == u + 1:
        return 3
    first, second, order = [], [], 0
    for i, j, d in edges:
        if j == v - 1:
            if i == u:
                order = d
            else:
                first.append((i, d))
        elif j == v:
            second.append((i, d))
    return order if first == second else 3


@njit(cache=True)
def _shells(off, nbr, degree, depth, width):
    n = len(degree)
    out = np.zeros((depth, width, width), np.int64)
    queue = np.empty(n, np.int64)
    distance = np.empty(n, np.int64)
    for start in range(n):
        distance.fill(-1)
        distance[start] = 0
        queue[0] = start
        head, tail = 0, 1
        while head < tail:
            u = queue[head]
            head += 1
            d = distance[u] + 1
            for e in range(off[u], off[u + 1]):
                v = nbr[e]
                if distance[v] >= 0:
                    continue
                distance[v] = d
                if v > start:
                    i, j = degree[start], degree[v]
                    out[d - 1, min(i, j), max(i, j)] += 1
                if d < depth:
                    queue[tail] = v
                    tail += 1
    return out


def _histogram(edges, degree, depth, width):
    off, nbr, _ = csr(len(degree), [(i, j) for i, j, _ in edges], [d for _, _, d in edges])
    return _shells(off, nbr, np.asarray(degree, np.int64), depth, width)


def distance_counts(drawing: Drawing, depth: int, *, width: int = 7) -> np.ndarray:
    """Local graph supervision invariant to atom ordering.

    Bin [d-1,a,b] counts unordered pairs at shortest path length d through
    heavy-atom edges whose total occupied orders are a <= b. Disconnected
    pairs and distances greater than depth are omitted.
    """
    if any(not isinstance(v, int) or v <= 0 for v in (depth, width)):
        raise ValueError("expected positive depth and histogram width")
    degree = [0] * len(drawing.atoms)
    for i, j, d in drawing.edges:
        if not 0 <= i < j < len(degree) or d not in (1, 2, 3):
            raise ValueError("invalid edge")
        degree[i] += d
        degree[j] += d
    if not degree or max(degree) >= width:
        raise ValueError("occupied orders outside histogram")
    return _histogram(drawing.edges, degree, depth, width)


def decode(
    atoms,
    hydrogens: int,
    bond_logits,
    *,
    charge_logits=None,
    valence_logits=None,
    hydrogen_logits=None,
    degree_pair_scores=None,
    expected_distance_counts=None,
    quotient: bool = True,
    net_charges=(0,),
    local_charges=(0, -1, 1),
    components=(1,),
    limit: int = 16,
    max_nodes: int = 10000,
) -> Result:
    """Rank unique exact drawings from an inventory, without a required scaffold.

    Atoms are atomic numbers in the same order as symmetric [n,n,4] bond
    logits. Optional charge scores index q+2, valence and H scores index their
    counts. Neutral total charge and one component are the defaults. Select
    other charge/component counts independently of the candidate graph.

    Scores sum categorical logits after subtracting row maxima. Optional
    symmetric nonpositive degree_pair_scores add one term per occupied edge,
    indexed by the total occupied bond order at either endpoint. Optional
    predicted distance_counts incur one unit of cost per absolute count error.
    Supply only predictions from observable inputs at inference. Quotient
    prunes redundant prefixes only under complete slot exchangeability.
    Each drawing receives the score of its best ordering. Ties may be output
    in any order. remaining_upper bounds the score of every unexplored state
    and is -inf only on exhaustion. Nodes count search expansions, not DP work.
    """
    z = np.asarray(atoms)
    if z.ndim != 1 or not len(z) or z.dtype.kind not in "iu" or int(z.min()) < 2 or int(z.max()) > 255:
        raise ValueError("expected a nonempty heavy inventory")
    if (
        any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
            for v in (hydrogens, limit, max_nodes)
        )
        or min(limit, max_nodes) < 1
        or hydrogens < 0
    ):
        raise ValueError("expected a nonnegative H count and positive integer limits")
    z = tuple(map(int, z))
    h, n = int(hydrogens), len(z)
    totals = _options(net_charges, "net charges", -2 * n, 2 * n)
    local = _options(local_charges, "atom charges", -2, 2)
    parts = _options(components, "components", 1, n)
    score = np.asarray(bond_logits, dtype=np.float64)
    if (
        score.shape != (n, n, 4)
        or not np.isfinite(score).all()
        or not np.array_equal(score, score.transpose(1, 0, 2))
    ):
        raise ValueError("expected symmetric finite [n,n,4] logits")
    charges = _scores(charge_logits, n, 5)
    possible = [
        [
            (q, int(v))
            for q in local
            for v in CERTIFIED_VALENCE_DICT.get((a, q), ())
            if v > 0 or n == 1 or max(parts) > 1
        ]
        for a in z
    ]
    if not all(possible):
        return Result((), 0, -np.inf)
    capacity = tuple(max(v for _, v in choices) for choices in possible)
    valence = _scores(valence_logits, n, max(capacity) + 1)
    h_scores = _scores(hydrogen_logits, n, min(h, max(capacity)) + 1)
    relation = None
    if degree_pair_scores is not None:
        relation = np.asarray(degree_pair_scores, dtype=np.float64)
        if (
            relation.ndim != 2
            or relation.shape[0] != relation.shape[1]
            or relation.shape[0] <= max(capacity)
            or not np.isfinite(relation).all()
            or (relation > 0).any()
            or not np.array_equal(relation, relation.T)
        ):
            raise ValueError("expected symmetric nonpositive occupied-degree scores")
    counts = None
    if expected_distance_counts is not None:
        counts = np.asarray(expected_distance_counts, dtype=np.float64)
        if (
            counts.ndim != 3
            or counts.shape[0] < 1
            or counts.shape[1] != counts.shape[2]
            or counts.shape[1] <= max(capacity)
            or not np.isfinite(counts).all()
            or (counts < 0).any()
            or np.tril(counts, -1).any()
        ):
            raise ValueError("expected nonnegative upper triangular distance counts")
    allowed = tuple(
        tuple((q, v, charges[i, q + 2] + valence[i, v]) for q, v in opts) for i, opts in enumerate(possible)
    )
    budgets = _budgets(allowed, h, totals, parts)
    if not budgets:
        return Result((), 0, -np.inf)

    fixed = all(len(opts) == 1 for opts in allowed)
    if fixed:
        fixed_q = tuple(opts[0][0] for opts in allowed)
        fixed_site_score = sum(opts[0][2] for opts in allowed)
    i, j = np.triu_indices(n, 1)
    scores = score[i, j]
    scores -= scores.max(1, keepdims=True)
    exchangeable = (
        quotient
        and n > 1
        and len(set(z)) == 1
        and np.all(scores == scores[0])
        and all(np.all(x == x[0]) for x in (charges, valence, h_scores))
    )
    # Order changes only search speed and tie resolution. Absent edges keep
    # their actual score. The DP considers all four orders even after sorting.
    perm = np.argsort(scores[:, 0] - scores[:, 1:].max(1), kind="stable")
    ends = tuple(zip(i[perm].tolist(), j[perm].tolist(), strict=True))
    scores = scores[perm]
    last_pair = [-1] * n
    for k, (u, v) in enumerate(ends):
        last_pair[u] = last_pair[v] = k
    fewest, most = min(parts), max(parts)
    bound = _bounds(scores, budgets[-1])
    agenda = []
    serial = count()

    def push(upper, depth, earned, state):
        heapq.heappush(agenda, (-upper, -depth, next(serial), earned, state))

    for b in budgets:
        push(bound[0, b], 0, 0.0, _Topology(0, b, (0,) * n, tuple(range(n)), n, ()))

    expanded = 0
    found = {}
    while agenda and expanded < max_nodes and len(found) < limit:
        neg_upper, _, _, earned, state = heapq.heappop(agenda)
        expanded += 1
        if isinstance(state, _Sites):
            k = len(state.charges)
            if k == n:
                candidate = Drawing(z, state.edges, state.charges, state.hydrogens, float(earned))
                found.setdefault(candidate.key(), candidate)
                continue
            for q, hs, s in state.choices[k]:
                qr, hr = state.charge_left - q, state.h_left - hs
                tail = state.suffix[k + 1].get((qr, hr))
                if tail is None:
                    continue
                child = _Sites(
                    state.edges,
                    qr,
                    hr,
                    state.charges + (q,),
                    state.hydrogens + (hs,),
                    state.choices,
                    state.suffix,
                )
                push(earned + s + tail, len(ends) + k + 1, earned + s, child)
            continue
        if state.left == 0:
            if state.components not in parts:
                continue
            # Remaining pair orders must all be zero and are already charged
            # in the bound. The atom and H totals are now exact subproblems.
            topology_score = -neg_upper
            if relation is not None:
                topology_score += sum(relation[state.degree[i], state.degree[j]] for i, j, _ in state.edges)
            if counts is not None:
                observed = _histogram(state.edges, state.degree, counts.shape[0], counts.shape[1])
                topology_score -= np.abs(observed - counts).sum()
            if fixed:
                hs = tuple(v - d for v, d in zip(capacity, state.degree, strict=True))
                total = topology_score + fixed_site_score + sum(h_scores[i, k] for i, k in enumerate(hs))
                push(total, len(ends) + n, total, _Sites(state.edges, 0, 0, fixed_q, hs, (), ()))
                continue
            choices, suffix = _sites(state.degree, allowed, h_scores, h)
            for q in totals:
                tail = suffix[0].get((q, h))
                if tail is not None:
                    push(
                        topology_score + tail,
                        len(ends),
                        topology_score,
                        _Sites(state.edges, q, h, (), (), choices, suffix),
                    )
            continue

        k = state.index
        u, v = ends[k]
        ru, rv = state.roots[u], state.roots[v]
        degrees = state.degree
        max_d = min(3, state.left, capacity[u] - degrees[u], capacity[v] - degrees[v])
        if exchangeable and max_d:
            max_d = min(max_d, _row_ceiling(state.edges, u, v))
        # Favor a link over an absence only when the admissible score
        # bounds tie. Prune isolated vertices as soon as their last option
        # disappears under the connected-only contract.
        isolated = most == 1 and (
            (degrees[u] == 0 and last_pair[u] == k) or (degrees[v] == 0 and last_pair[v] == k)
        )
        for d in range(max_d, int(isolated) - 1, -1):
            rem = state.left - d
            tail = bound[k + 1, rem]
            count_after = state.components - int(d > 0 and ru != rv)
            if count_after < fewest or count_after - rem > most or tail == -np.inf:
                continue
            new_degree, roots, edges = degrees, state.roots, state.edges
            if d:
                deg = list(degrees)
                deg[u] += d
                deg[v] += d
                new_degree = tuple(deg)
                edges = edges + ((u, v, d),)
                if ru != rv:
                    roots = tuple(ru if t == rv else t for t in roots)
            child = _Topology(k + 1, rem, new_degree, roots, count_after, edges)
            partial = earned + scores[k, d]
            push(partial + tail, k + 1, partial, child)
    upper = -agenda[0][0] if agenda else -np.inf
    return Result(tuple(found.values()), expanded, float(upper))
