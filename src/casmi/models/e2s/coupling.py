from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from rdkit import RDLogger
from scipy.optimize import linear_sum_assignment

from casmi.core.cache import write_part
from casmi.core.chem import ELEMENT_INDEX
from casmi.models.e2s import graphs
from casmi.models.e2s.graphs import N_BOND_TYPES, MolTensors

BUDGET = 0.02
WL_ROUNDS = 4
_FORBIDDEN = 1 << 20
_ROUND = 32
_ANCHORS = 8
_REANCHORS = 6


@lru_cache(maxsize=1 << 14)
def mol_tensors(smiles: str) -> MolTensors | None:
    t = graphs.tensors(smiles)
    if isinstance(t, str):
        return None
    for array in (t.element, t.charge, t.hs, t.bonds):
        array.setflags(write=False)
    return t


def _tensors(mol: str | MolTensors) -> MolTensors:
    if isinstance(mol, MolTensors):
        return mol
    t = mol_tensors(mol)
    if t is None:
        raise ValueError(f"no tensors for {mol!r}")
    return t


def permuted(t: MolTensors, perm: np.ndarray) -> MolTensors:
    return MolTensors(t.element[perm], t.charge[perm], t.hs[perm], t.bonds[np.ix_(perm, perm)])


@njit(cache=True)
def _counts(a, b, node, perm):
    n = len(perm)
    bond = nodes = 0
    for i in range(n):
        nodes += node[i, perm[i]]
        for j in range(i + 1, n):
            bond += a[i, j] != b[perm[i], perm[j]]
    return bond, nodes


@njit(cache=True)
def _row_costs(a, b, node, perm, out):
    n = len(perm)
    for i in range(n):
        c = node[i, perm[i]]
        for j in range(n):
            c += a[i, j] != b[perm[i], perm[j]]
        out[i] = c


@njit(cache=True)
def _swap_gain(a, b, node, perm, i, j):
    pi, pj = perm[i], perm[j]
    g = node[i, pi] + node[j, pj] - node[i, pj] - node[j, pi]
    for k in range(len(perm)):
        if k != i and k != j:
            pk = perm[k]
            g += (int(a[i, k] != b[pi, pk]) + int(a[j, k] != b[pj, pk])
                  - int(a[i, k] != b[pj, pk]) - int(a[j, k] != b[pi, pk]))
    return g


@njit(cache=True)
def _descend(a, b, node, el, perm, rows):
    n = len(perm)
    total = 0
    improved = True
    while improved:
        improved = False
        _row_costs(a, b, node, perm, rows)
        for i in range(n):
            if rows[i] == 0:
                continue
            for j in range(n):
                if j == i or el[j] != el[i]:
                    continue
                g = _swap_gain(a, b, node, perm, i, j)
                if g > 0:
                    perm[i], perm[j] = perm[j], perm[i]
                    total += g
                    improved = True
    return total


@njit(cache=True)
def _step_costs(a, b, node, el, el_b, perm):
    n = len(perm)
    out = np.full((n, n), _FORBIDDEN, np.int64)
    for i in range(n):
        for k in range(n):
            if el[i] != el_b[k]:
                continue
            c = 2 * node[i, k]
            for j in range(n):
                if j != i:
                    c += a[i, j] != b[k, perm[j]]
            out[i, k] = c
    return out


@njit(cache=True)
def _bound_costs(a, b, node, el, el_b, n_el):
    n = len(el)
    ca = np.zeros((n, n_el, N_BOND_TYPES), np.int64)
    cb = np.zeros((n, n_el, N_BOND_TYPES), np.int64)
    for i in range(n):
        for j in range(n):
            if j != i:
                ca[i, el[j], a[i, j]] += 1
                cb[i, el_b[j], b[i, j]] += 1
    out = np.full((n, n), _FORBIDDEN, np.int64)
    for i in range(n):
        for k in range(n):
            if el[i] != el_b[k]:
                continue
            c = 2 * node[i, k]
            for e in range(n_el):
                m = shared = 0
                for t in range(N_BOND_TYPES):
                    m += ca[i, e, t]
                    shared += min(ca[i, e, t], cb[k, e, t])
                c += m - shared
            out[i, k] = c
    return out


@njit(cache=True)
def _wl(bonds, el, rounds):
    n = len(el)
    h = np.zeros((rounds + 1, n), np.uint64)
    for i in range(n):
        h[0, i] = np.uint64(el[i] + 1) * np.uint64(0x9E3779B97F4A7C15)
    for r in range(rounds):
        for i in range(n):
            s = np.uint64(0)
            for j in range(n):
                t = bonds[i, j]
                if t:
                    x = (h[r, j] ^ (np.uint64(t) * np.uint64(0xC2B2AE3D27D4EB4F))) * np.uint64(0xFF51AFD7ED558CCD)
                    s += x ^ (x >> np.uint64(29))
            x = (h[r, i] * np.uint64(0x9E3779B97F4A7C15)) ^ s
            x *= np.uint64(0xBF58476D1CE4E5B9)
            h[r + 1, i] = x ^ (x >> np.uint64(31))
    return h


@njit(cache=True)
def _wl_costs(ha, hb):
    rounds, n = ha.shape
    out = np.zeros((n, n), np.int64)
    for i in range(n):
        for k in range(n):
            r = 0
            while r < rounds and ha[r, i] == hb[r, k]:
                r += 1
            out[i, k] = rounds - r
    return out


@njit(cache=True)
def _grow(a, b, el, el_b, wl, i0, k0, anchors, seed, perm, used, queue):
    np.random.seed(seed)
    n = len(perm)
    perm[:] = -1
    used[:] = False
    perm[i0] = k0
    used[k0] = True
    queue[0] = i0
    head, tail = 0, 1
    ties = np.empty(n, np.int64)
    while True:
        while head < tail:
            i = queue[head]
            head += 1
            k = perm[i]
            for j in range(n):
                if a[i, j] == 0 or perm[j] >= 0:
                    continue
                best, best_cost = -1, 1 << 30
                for m in range(n):
                    if used[m] or b[k, m] != a[i, j] or el_b[m] != el[j]:
                        continue
                    c = wl[j, m]
                    for q in range(tail):
                        c += 8 * (a[j, queue[q]] != b[m, perm[queue[q]]])
                    if c < best_cost:
                        best, best_cost = m, c
                if best >= 0:
                    perm[j] = best
                    used[best] = True
                    queue[tail] = j
                    tail += 1
        if tail == n or anchors == 0:
            return tail
        anchors -= 1
        pick, partner, pick_ties, pick_cost = -1, -1, 1 << 30, 1 << 30
        for i in range(n):
            if perm[i] >= 0:
                continue
            n_ties, low = 0, 1 << 30
            for m in range(n):
                if used[m] or el_b[m] != el[i]:
                    continue
                c = wl[i, m]
                for q in range(tail):
                    c += 8 * (a[i, queue[q]] != b[m, perm[queue[q]]])
                if c < low:
                    low, n_ties = c, 0
                if c == low:
                    ties[n_ties] = m
                    n_ties += 1
            if n_ties < pick_ties or (n_ties == pick_ties and low < pick_cost):
                pick, pick_ties, pick_cost = i, n_ties, low
                partner = ties[np.random.randint(n_ties)]
        perm[pick] = partner
        used[partner] = True
        queue[tail] = pick
        head = tail
        tail += 1


@njit(cache=True)
def _completion_costs(a, b, node, el, el_b, wl, perm, used):
    n = len(perm)
    out = np.full((n, n), _FORBIDDEN, np.int64)
    for i in range(n):
        if perm[i] >= 0:
            out[i, perm[i]] = 0
            continue
        for k in range(n):
            if used[k] or el[i] != el_b[k]:
                continue
            c = 2 * node[i, k] + wl[i, k]
            for j in range(n):
                if perm[j] >= 0:
                    c += 2 * (a[i, j] != b[k, perm[j]])
            out[i, k] = c
    return out


@njit(cache=True)
def _restarts(a, b, node, el, classes, class_off, perm, cost, lower, iters, seed, rows):
    np.random.seed(seed)
    n = len(perm)
    cur, cur_cost = perm.copy(), cost
    trial = perm.copy()
    hot = np.empty(n, np.int64)
    for _ in range(iters):
        if cost <= lower:
            break
        trial[:] = cur
        _row_costs(a, b, node, trial, rows)
        n_hot = 0
        for i in range(n):
            if rows[i] > 0 and class_off[el[i] + 1] - class_off[el[i]] > 1:
                hot[n_hot] = i
                n_hot += 1
        if n_hot == 0:
            break
        for _ in range(1 + np.random.randint(3)):
            i = hot[np.random.randint(n_hot)]
            lo, hi = class_off[el[i]], class_off[el[i] + 1]
            j = classes[lo + np.random.randint(hi - lo)]
            if j != i:
                trial[i], trial[j] = trial[j], trial[i]
        bond, nodes = _counts(a, b, node, trial)
        c = bond + nodes - _descend(a, b, node, el, trial, rows)
        if c <= cur_cost:
            cur[:] = trial
            cur_cost = c
            if c < cost:
                perm[:] = trial
                cost = c
    return cost


@njit(cache=True)
def _exact(a, b, node, el, el_b, order, upper, max_nodes):
    n = len(el)
    perm = np.full(n, -1, np.int64)
    best = np.full(n, -1, np.int64)
    used = np.zeros(n, np.bool_)
    tried = np.full(n, -1, np.int64)
    partial = np.zeros(n + 1, np.int64)
    depth = nodes = 0
    while depth >= 0:
        if depth == n:
            upper = partial[n]
            best[:] = perm
            depth -= 1
            continue
        i = order[depth]
        if perm[i] >= 0:
            used[perm[i]] = False
            perm[i] = -1
        k = tried[depth] + 1
        placed = False
        while k < n:
            if not used[k] and el_b[k] == el[i]:
                c = partial[depth] + node[i, k]
                for d in range(depth):
                    j = order[d]
                    c += a[i, j] != b[k, perm[j]]
                if c < upper:
                    placed = True
                    break
            k += 1
        if not placed:
            tried[depth] = -1
            depth -= 1
            continue
        nodes += 1
        if nodes > max_nodes:
            return upper, best, False
        tried[depth] = k
        perm[i] = k
        used[k] = True
        partial[depth + 1] = c
        depth += 1
    return upper, best, True


@dataclass(frozen=True)
class Coupling:
    perm: np.ndarray
    n_bond: int
    n_node: int
    lower: int
    restarts: int = 0
    n_atom: int = 0

    @property
    def n_diff(self) -> int:
        return self.n_bond + self.n_node + self.n_atom

    @property
    def proven(self) -> bool:
        return self.n_diff <= self.lower


def _problem(a: MolTensors, b: MolTensors, rng: np.random.Generator | None):
    n = len(a)
    if n != len(b) or not np.array_equal(np.sort(a.element), np.sort(b.element)):
        raise ValueError("couplings are between molecules with the same heavy atoms")
    sa, sb = (rng.permutation(n), rng.permutation(n)) if rng is not None else (np.arange(n), np.arange(n))
    a, b = permuted(a, sa), permuted(b, sb)
    codes, el = np.unique(a.element, return_inverse=True)
    el_b = np.searchsorted(codes, b.element)
    node = (a.hs[:, None] != b.hs[None]).astype(np.int64) + (a.charge[:, None] != b.charge[None])
    return a.bonds, b.bonds, node, el.astype(np.int64), el_b.astype(np.int64), len(codes), sa, sb


def _assign(costs: np.ndarray) -> np.ndarray:
    return linear_sum_assignment(costs)[1].astype(np.int64)


def couple_tensors(a: MolTensors, b: MolTensors, budget: float = BUDGET, rng: np.random.Generator | None = None,
                   start: np.ndarray | None = None, rounds: int | None = None) -> Coupling:
    rng = np.random.default_rng(0) if rng is None else rng
    ba, bb, node, el, el_b, n_el, sa, sb = _problem(a, b, rng)
    n = len(el)
    if start is not None:
        start = np.asarray(start, np.int64)
        if not (np.array_equal(np.sort(start), np.arange(n)) and np.array_equal(a.element, b.element[start])):
            raise ValueError("start is not an element-preserving bijection")
    bound = _bound_costs(ba, bb, node, el, el_b, n_el)
    lower = int(-(-bound[np.arange(n), _assign(bound)].sum() // 2))
    wl = _wl_costs(_wl(ba, el, WL_ROUNDS), _wl(bb, el_b, WL_ROUNDS))
    rows = np.empty(n, np.int64)

    def polish(perm: np.ndarray) -> tuple[np.ndarray, int]:
        cost = sum(_counts(ba, bb, node, perm)) - _descend(ba, bb, node, el, perm, rows)
        while cost > lower:
            step = _assign(_step_costs(ba, bb, node, el, el_b, perm))
            c = sum(_counts(ba, bb, node, step)) - _descend(ba, bb, node, el, step, rows)
            if c >= cost:
                break
            perm, cost = step, c
        return perm, cost

    perm, cost = polish(_assign(bound + 2 * wl) if start is None else np.argsort(sb)[start[sa]])
    restarts = 0
    if cost > lower and (budget > 0 if rounds is None else rounds > 0):
        classes = np.argsort(el, kind="stable")
        class_off = np.searchsorted(el[classes], np.arange(n_el + 1))
        classes_b = np.argsort(el_b, kind="stable")
        grown, used, queue = np.empty(n, np.int64), np.empty(n, np.bool_), np.empty(n, np.int64)
        deadline = time.perf_counter() + budget
        while cost > lower and (time.perf_counter() < deadline if rounds is None else restarts < rounds):
            _row_costs(ba, bb, node, perm, rows)
            hot = np.flatnonzero(rows)
            for i in rng.choice(hot, min(_ANCHORS, len(hot)), replace=False):
                same = classes_b[class_off[el[i]]:class_off[el[i] + 1]]
                if rng.random() < 0.7:
                    same = same[wl[i, same] == wl[i, same].min()]
                _grow(ba, bb, el, el_b, wl, i, rng.choice(same), _REANCHORS, int(rng.integers(1 << 31)),
                      grown, used, queue)
                trial, c = polish(_assign(_completion_costs(ba, bb, node, el, el_b, wl, grown, used)))
                if c < cost:
                    perm, cost = trial, c
            cost = _restarts(ba, bb, node, el, classes, class_off, perm, cost, lower, _ROUND,
                             int(rng.integers(1 << 31)), rows)
            restarts += 1
    out = np.empty(n, np.int64)
    out[sa] = sb[perm]
    bond, nodes = _counts(ba, bb, node, perm)
    return Coupling(out, int(bond), int(nodes), lower, restarts)


def exact(a: MolTensors, b: MolTensors, upper: int | None = None, max_nodes: int = 50_000_000
          ) -> tuple[int | None, np.ndarray | None, bool]:
    ba, bb, node, el, el_b, _, _, _ = _problem(a, b, None)
    n = len(el)
    adjacency = ba > 0
    order, seen = [], np.zeros(n, bool)
    while len(order) < n:
        frontier = [int(np.argmax(np.where(seen, -1, adjacency.sum(1))))]
        seen[frontier[0]] = True
        while frontier:
            order.extend(frontier)
            nxt = [int(j) for i in frontier for j in np.flatnonzero(adjacency[i])]
            frontier = [j for j in dict.fromkeys(nxt) if not seen[j]]
            seen[frontier] = True
    limit = n * (n + 3) if upper is None else upper
    cost, perm, done = _exact(ba, bb, node, el, el_b, np.array(order, np.int64), limit, max_nodes)
    return (int(cost), perm, done) if perm[0] >= 0 else (None, None, done)


def _padded(t: MolTensors, extra: np.ndarray) -> MolTensors:
    n, k = len(t), len(extra)
    bonds = np.zeros((n + k, n + k), np.uint8)
    bonds[:n, :n] = t.bonds
    zeros = np.zeros(k, np.int8)
    return MolTensors(np.concatenate([t.element, extra.astype(np.int8)]), np.concatenate([t.charge, zeros]),
                      np.concatenate([t.hs, zeros]), bonds)


def couple_across(a: MolTensors, b: MolTensors, budget: float = BUDGET, rng: np.random.Generator | None = None,
                  rounds: int | None = None) -> Coupling:
    ea, eb = (np.bincount(t.element, minlength=len(ELEMENT_INDEX)) for t in (a, b))
    lack_a = np.repeat(np.arange(len(ea)), np.maximum(eb - ea, 0))
    lack_b = np.repeat(np.arange(len(ea)), np.maximum(ea - eb, 0))
    n_atom = len(lack_a) + len(lack_b)
    if n_atom == 0:
        return couple_tensors(a, b, budget, rng, rounds=rounds)
    c = couple_tensors(_padded(a, lack_a), _padded(b, lack_b), budget, rng, rounds=rounds)
    perm = np.where(c.perm[:len(a)] < len(b), c.perm[:len(a)], -1)
    return Coupling(perm, c.n_bond, c.n_node, c.lower + n_atom, c.restarts, n_atom)


def placed(target: MolTensors, seed: MolTensors, perm: np.ndarray) -> MolTensors:
    perm = np.asarray(perm, np.int64)
    has = perm >= 0
    if has.all():
        return permuted(seed, perm)
    at = np.where(has, perm, 0)
    both = has[:, None] & has[None]
    return MolTensors(target.element.copy(), np.where(has, seed.charge[at], 0).astype(np.int8),
                      np.where(has, seed.hs[at], 0).astype(np.int8), np.where(both, seed.bonds[np.ix_(at, at)], 0).astype(np.uint8))


def _read(target: MolTensors, seed: MolTensors, perm: np.ndarray, across: bool = False) -> Coupling:
    perm = np.asarray(perm)
    ok = perm.dtype.kind in "iu" and perm.shape == (len(target),) and (across or len(seed) == len(target))
    if ok and perm.dtype.kind == "u":
        ok = bool(perm.max(initial=0) < len(seed))
    if ok:
        perm = perm.astype(np.int64)
        has = perm >= 0
        named = perm[has]
        ok = (perm.min(initial=0) >= -1 and perm.max(initial=-1) < len(seed) and len(np.unique(named)) == len(named)
              and np.array_equal(target.element[has], seed.element[named]) and (across or has.all()))
    if not ok:
        raise ValueError("perm is not an element-preserving coupling of these molecules")
    s = placed(target, seed, perm)
    lone = np.ones(len(seed), bool)
    lone[named] = False
    n_bond = np.triu(target.bonds != s.bonds).sum() + np.triu((seed.bonds > 0) & (lone[:, None] | lone[None])).sum()
    n_node = ((target.hs != s.hs).sum() + (target.charge != s.charge).sum()
              + (seed.hs[lone] != 0).sum() + (seed.charge[lone] != 0).sum())
    return Coupling(perm, int(n_bond), int(n_node), 0, 0, int(lone.sum() + (~has).sum()))


@dataclass(frozen=True)
class Aligned:
    coupling: Coupling
    seed: MolTensors
    pairs: np.ndarray
    nodes: np.ndarray
    unmatched: np.ndarray


def align(target: MolTensors, seed: MolTensors, budget: float = BUDGET, rng: np.random.Generator | None = None,
          rounds: int | None = None, perm: np.ndarray | None = None, across: bool = False) -> Aligned:
    if perm is None:
        c = (couple_across if across else couple_tensors)(target, seed, budget, rng, rounds=rounds)
    else:
        c = _read(target, seed, perm, across)
    s = placed(target, seed, c.perm)
    return Aligned(c, s, target.bonds != s.bonds, (target.hs != s.hs) | (target.charge != s.charge), c.perm < 0)


def couple(mol_a: str | MolTensors, mol_b: str | MolTensors, budget: float = BUDGET,
           rng: np.random.Generator | None = None) -> tuple[np.ndarray, int]:
    c = couple_tensors(_tensors(mol_a), _tensors(mol_b), budget, rng)
    return c.perm, c.n_diff


def diff_region(target: str | MolTensors, rival: str | MolTensors, budget: float = BUDGET,
                rng: np.random.Generator | None = None, perm: np.ndarray | None = None,
                across: bool = False) -> tuple[np.ndarray, np.ndarray]:
    a = align(_tensors(target), _tensors(rival), budget, rng, perm=perm, across=across)
    return a.pairs, a.nodes


class CouplingCache:
    SCHEMA = {"target": pl.String, "seed": pl.String, "perm": pl.List(pl.Int16), "n_diff": pl.Int32}

    def __init__(self, root: Path | None = None):
        self.root = root
        self._known: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
        self._new: list[tuple[str, str]] = []
        if root is not None and root.exists():
            for part in sorted(root.glob("*.parquet")):
                table = pl.read_parquet(part)
                if "tautomer" in table.columns:
                    raise ValueError(f"{part} predates the drawn reading (couplings may be of canonical tautomers)")
                for *key, perm, n in table.select(*self.SCHEMA).iter_rows():
                    self._known[tuple(key)] = (self._frozen(perm), n)

    def __len__(self) -> int:
        return len(self._known)

    @staticmethod
    def _frozen(perm) -> np.ndarray:
        perm = np.array(perm, np.int64)
        perm.setflags(write=False)
        return perm

    def get(self, target: str, seed: str) -> tuple[np.ndarray, int] | None:
        return self._known.get((target, seed))

    def put(self, target: str, seed: str, perm: np.ndarray, n_diff: int) -> None:
        self._known[target, seed] = (self._frozen(perm), int(n_diff))
        self._new.append((target, seed))

    def flush(self) -> None:
        if self.root is None or not self._new:
            return
        rows = [(*key, self._known[key][0].tolist(), self._known[key][1]) for key in self._new]
        self.root.mkdir(parents=True, exist_ok=True)
        write_part(pl.DataFrame(rows, schema=self.SCHEMA, orient="row"),
                   self.root / f"{time.time_ns():020d}-{mp.current_process().pid}.parquet")
        self._new.clear()


def sample_seed(target: str | MolTensors, isomer_candidates: Sequence[str | MolTensors], rng: np.random.Generator,
                allowed: np.ndarray | None = None, cache: CouplingCache | None = None, budget: float = BUDGET,
                keys: tuple[str, Sequence[str]] | None = None
                ) -> tuple[MolTensors, int] | None:
    n = len(isomer_candidates)
    if allowed is not None:
        allowed = np.asarray(allowed)
        if allowed.dtype != bool or allowed.shape != (n,):
            raise ValueError("allowed is a boolean mask over the candidates")
    if cache is not None:
        if keys is None:
            if isinstance(target, MolTensors) or any(isinstance(c, MolTensors) for c in isomer_candidates):
                raise ValueError("cached couplings of tensors need keys")
            keys = (target, isomer_candidates)
        if len(keys[1]) != n:
            raise ValueError("keys name every candidate")
    t = _tensors(target)
    for i in rng.permutation(np.arange(n) if allowed is None else np.flatnonzero(allowed)):
        s = isomer_candidates[i]
        s = s if isinstance(s, MolTensors) else mol_tensors(s)
        if s is None or len(s) != len(t) or not np.array_equal(np.sort(s.element), np.sort(t.element)):
            continue
        hit = cache.get(keys[0], keys[1][i]) if cache is not None else None
        if hit is None:
            c = couple_tensors(t, s, budget, rng)
            hit = (c.perm, c.n_diff)
            if cache is not None:
                cache.put(keys[0], keys[1][i], *hit)
        else:
            try:
                stale = _read(t, s, hit[0]).n_diff != hit[1]
            except ValueError:
                stale = True
            if stale:
                raise ValueError(f"the coupling cached for {keys[0]!r}, {keys[1][i]!r} is of other molecules")
        return permuted(s, hit[0]), hit[1]
    return None


PAIR_SCHEMA = {"n_diff": pl.Int32, "n_bond": pl.Int32, "n_node": pl.Int32, "lower": pl.Int32, "n_atoms": pl.Int32,
               "n_presence": pl.Int32, "restarts": pl.Int32, "n_unmatched": pl.Int32, "n_target": pl.Int32}


def _pair_rows(task: tuple[list[tuple[str, str]], float, int, bool]) -> list[tuple | None]:
    pairs, budget, seed, across = task
    RDLogger.DisableLog("rdApp.*")
    rng = np.random.default_rng(seed)
    out = []
    for smiles_a, smiles_b in pairs:
        a, b = mol_tensors(smiles_a), mol_tensors(smiles_b)
        if a is None or b is None or not (across or (len(a) == len(b) and np.array_equal(np.sort(a.element), np.sort(b.element)))):
            out.append(None)
            continue
        al = align(a, b, budget, rng, across=across)
        c = al.coupling
        presence = int(np.triu((a.bonds > 0) != (al.seed.bonds > 0)).sum())
        out.append((c.n_diff, c.n_bond, c.n_node, c.lower, len(a), presence, c.restarts, c.n_atom,
                    int(np.triu(al.pairs).sum() + (a.hs != al.seed.hs).sum() + (a.charge != al.seed.charge).sum())))
    return out


RECORD = "pairs.json"


def _peak_rss(_: int = 0) -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def couple_pairs(pairs: list[tuple[str, str]], workers: int = 16, budget: float = BUDGET, chunk: int = 64,
                 seed: int = 0, pool: mp.pool.Pool | None = None, across: bool = False
                 ) -> pl.DataFrame:
    tasks = [(pairs[i:i + chunk], budget, seed + i, across) for i in range(0, len(pairs), chunk)]
    if pool is not None:
        parts = pool.map(_pair_rows, tasks)
    elif workers <= 1:
        parts = [_pair_rows(t) for t in tasks]
    else:
        with mp.get_context("forkserver").Pool(workers) as own:
            parts = own.map(_pair_rows, tasks)
    rows = [r if r is not None else (None,) * len(PAIR_SCHEMA) for part in parts for r in part]
    return pl.DataFrame(rows, schema=PAIR_SCHEMA, orient="row")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs", help="couple the (a, b) SMILES pairs of a table; resumable by part")
    p.add_argument("--pairs", type=Path, required=True, help="parquet with columns a, b (others are carried)")
    p.add_argument("--out", type=Path, required=True, help="directory of part-NNNNN.parquet")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--budget", type=float, default=BUDGET)
    p.add_argument("--part", type=int, default=20_000, help="pairs per part file (the checkpoint unit)")
    p.add_argument("--across", action="store_true", help="couple pairs of different formulas, unmatched atoms counted")
    args = ap.parse_args()

    table = pl.read_parquet(args.pairs)
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = hashlib.sha256("\n".join([*table["a"], *table["b"]]).encode()).hexdigest()
    made = {"pairs": pairs, "part": args.part, "budget": args.budget, "across": args.across,
            "columns": list(PAIR_SCHEMA)}
    record = args.out / RECORD
    if record.exists() or any(args.out.glob("part-*.parquet")):
        try:
            same = json.loads(record.read_text()) == made
        except (FileNotFoundError, json.JSONDecodeError):
            same = False
        if not same:
            raise SystemExit(f"{args.out} holds parts made otherwise ({record.name}): couple into another directory")
    else:
        tmp = record.with_name(f".{record.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(made))
        tmp.replace(record)
    t0, done = time.perf_counter(), 0
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        for k, start in enumerate(range(0, table.height, args.part)):
            path = args.out / f"part-{k:05d}.parquet"
            if path.exists():
                continue
            part = table.slice(start, args.part)
            res = couple_pairs(list(zip(part["a"], part["b"], strict=True)), budget=args.budget, seed=start,
                               pool=pool, across=args.across)
            write_part(part.hstack(res), path)
            done += part.height
            print(f"part {k}: {done} pairs, {done / (time.perf_counter() - t0):.0f} pairs/s", flush=True)
        peak = max(pool.map(_peak_rss, range(4 * args.workers), chunksize=1))
    print(f"peak RSS, GiB: main {_peak_rss() / 2**20:.2f}, largest worker asked {peak / 2**20:.2f}", flush=True)


if __name__ == "__main__":
    main()
