"""Atom couplings between two molecules, of one formula or a small group apart: the source of E2S's seed-coupled
bond flow.

The stage-2 flow starts from a retrieved real molecule of the target's formula (a seed) instead of noise, so it
has to move only what differs. What differs depends on which seed atom is called which target atom: `couple`
finds an element-preserving bijection between the heavy atoms of two molecules that minimises the number of
graph variables that differ under it,

    n_diff = n_bond + n_node
    n_bond   atom pairs whose bond type differs (`casmi.e2s.graphs.BOND_TYPES`: none, single, double, triple,
             aromatic; an aromatic bond against a single or double one is a difference)
    n_node   atoms' hydrogen counts that differ, plus atoms' formal charges that differ

which is a graph edit distance restricted to substitutions (both graphs have the same atoms). Bonds and elements
alone do not determine a structure (the metric key is recovered from them for .874 of structures, and for all
with hydrogens and charges), so the node variables are part of the flow's state and of the count.

Conventions.
- The molecules are E2S's graphs (`casmi.e2s.graphs`): the tensors of the SMILES as drawn, stereo removed, atoms
  in its parse order, RDKit's perceived aromaticity as its own bond type. Training couples the
  tensors the model sees, read from the graph cache (`casmi.e2s.graphs.Graphs.tensors`): `align`,
  `couple_tensors` and `sample_seed` take `MolTensors` and parse nothing. SMILES (`couple`, `mol_tensors`, the
  `pairs` command) are for studies. `perm[i]` is the atom of `b` coupled to atom i of `a`; `permuted(b, perm)`
  is `b` in `a`'s atom order.
- Tautomers. Molecules are read as drawn, so two tautomers of one metric key are two graphs and couple at the
  bond, hydrogen and charge entries where their drawings differ. Over eval, temporal and mined pairs the drawn
  and the canonical-tautomer readings gave the same n_diff distribution (the coupling measurement's report);
  the canonical one moved some one-move neighbours further apart (7 % above the best of four readings).
- Other formulas. `couple_across` couples molecules whose heavy atoms differ: the atoms one side lacks are left
  unmatched (`perm` -1) and counted, with their bonds and node variables (`Coupling.n_atom`). The padded
  problem is larger and less constrained than an isomer pair's: beyond what exhaustive search covers (8 atoms)
  the count is an upper bound whose tightness is not known (in 36 of 170 unrelated pairs of up to 30 atoms at 3
  rounds, coupling a to b and b to a gave different counts, by at most 4).
- Hydrogens are implicit. A neutral atom's hydrogen count is its valence minus its bond orders, so between
  neutral molecules of one formula hydrogen differences sit only on atoms whose bonds differ; they are counted
  because the flow has to change them, and each charge that moves is counted once more per atom. Elements are
  the only constraint on the bijection: a charged atom may be coupled to a neutral one of its element.
- Ties (symmetric atoms, equal-cost couplings) are broken by `rng`: both atom orders are shuffled before
  solving, so a coupling carries nothing of either SMILES's atom order beyond what the minimum forces
  (automorphic couplings come out uniformly). Distinct couplings of equal count are not equally likely: a
  hydroxyl moved along a chain is read as the chain re-aligned (4 bonds) 19 times in 20, as the oxygen moved
  (2 bonds, 2 hydrogen counts) otherwise. Without an `rng` the generator is `default_rng(0)` on every call.
- Only heavy atoms have to agree: molecules that differ in hydrogens alone (C=C, C#C) are coupled, and differ
  in node variables. Molecules above `casmi.e2s.graphs.MAX_ATOMS` have no tensors, as there.

Solver. The minimum is NP-hard. `couple_tensors` (1) starts from an assignment (`scipy`'s
`linear_sum_assignment`) on Weisfeiler-Lehman neighbourhood agreement plus the row bound below, (2) alternates
assignment steps given the current coupling (each atom re-coupled against where its neighbours are) with
pairwise swaps inside element classes until no swap lowers the count, (3) restarts until `budget` seconds are
spent (or `rounds` rounds are run: the clock makes a result depend on the machine's load, a round count does
not) or the count meets the lower bound, alternately from common subgraphs grown breadth-first from an anchor
at an atom that still differs (re-anchored when growth stops, completed by assignment) and from perturbed
couplings (swaps at such atoms). The growth is what finds a chain or repeated unit coupled one position off,
where no swap helps; with it, starting from a maximum common substructure (rdRascalMCES, rdFMCS) found nothing
better on eval pairs and is not used. `lower` is the row bound: an atom coupled to another differs from it in at least the entries their sorted rows
cannot share, each differing pair is seen from both ends, so the minimum assignment of those row costs, halved,
is below every coupling's count. `proven` couplings (n_diff == lower) are optimal, about one in ten eval pairs;
`exact` is a branch and bound for checking the rest. A round is not interrupted, so above ~100 atoms a call
outlasts its budget (0.2 s at 120 atoms).

    python -m casmi.e2s.coupling pairs --pairs pairs.parquet --out DIR    # (a, b) SMILES -> n_diff, chunked
    python -m casmi.e2s.coupling pairs --pairs pairs.parquet --out DIR --across   # of any two formulas
"""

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

from casmi.cache import write_part
from casmi.chem import ELEMENT_INDEX
from casmi.e2s import graphs
from casmi.e2s.graphs import N_BOND_TYPES, MolTensors

BUDGET = 0.02  # seconds of restarts per pair after the first descent; see `couple_tensors`
WL_ROUNDS = 4
_FORBIDDEN = 1 << 20  # assignment cost of coupling two elements
_ROUND = 32  # perturbed descents, and
_ANCHORS = 8  # grown couplings, per restart round (between looks at the clock)
_REANCHORS = 6  # times a grown coupling resumes from a new anchor before assignment completes it


@lru_cache(maxsize=1 << 14)
def mol_tensors(smiles: str) -> MolTensors | None:
    """Tensors of a SMILES in its own atom order: E2S's graph (`casmi.e2s.graphs.tensors`); None where E2S has no
    graph (unparsable, an element outside `casmi.chem.ELEMENTS`, more than `casmi.e2s.graphs.MAX_ATOMS` atoms).
    The arrays are shared by every caller and read-only."""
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
    """`t` with its atoms reordered so that atom i is its atom `perm[i]`."""
    return MolTensors(t.element[perm], t.charge[perm], t.hs[perm], t.bonds[np.ix_(perm, perm)])


# --- kernels: `a`, `b` (n, n) uint8 bond types, `node` (n, n) the node variables differing between atom i of a
# --- and atom k of b, `el` (n,) element of a's atoms, `perm` (n,) a's atoms to b's ----------------------------

@njit(cache=True)
def _counts(a, b, node, perm):
    """(bond entries, node variables) differing under `perm`."""
    n = len(perm)
    bond = nodes = 0
    for i in range(n):
        nodes += node[i, perm[i]]
        for j in range(i + 1, n):
            bond += a[i, j] != b[perm[i], perm[j]]
    return bond, nodes


@njit(cache=True)
def _row_costs(a, b, node, perm, out):
    """Per atom of a: its bond entries and node variables differing under `perm`."""
    n = len(perm)
    for i in range(n):
        c = node[i, perm[i]]
        for j in range(n):
            c += a[i, j] != b[perm[i], perm[j]]
        out[i] = c


@njit(cache=True)
def _swap_gain(a, b, node, perm, i, j):
    """How much the count falls when atoms i and j of a exchange their partners."""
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
    """Swaps partners inside element classes while a swap lowers the count; returns the total gain. A swap of two
    atoms whose rows agree everywhere cannot gain, so only atoms that differ somewhere are tried as the first."""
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
    """(n, n) cost of coupling atom i to atom k while every other atom keeps its partner."""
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
    """(n, n) twice the least number of variables in which atom i can differ from atom k of its element under
    any element-preserving coupling of the others, bond entries counted once: per element of the other atom, the
    bond types of row i and row k that cannot be paired equal."""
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
    """(rounds + 1, n) uint64 Weisfeiler-Lehman colours: round 0 the element, each later round an atom's colour
    with the multiset of its neighbours' (bond type, colour)."""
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
    """(n, n) rounds, from the first, at which two atoms' colours stop agreeing: 0 for equal neighbourhoods."""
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
    """Couples atom i0 to k0 and grows the coupling along bonds of equal type, breadth first: each uncoupled
    neighbour of a coupled atom takes the free neighbour of its partner, across a bond of the same type, that
    agrees best with the atoms coupled so far (then in neighbourhood colour). Where growth stops with atoms
    left, it resumes (up to `anchors` times) from the uncoupled atom with the fewest equally good partners, on
    one of them drawn at random. Atoms never reached stay -1.

    This is the move the swaps lack: a repeated unit or a chain coupled one position off is a local optimum of
    swaps, and is found whole from an anchor on each side of the difference."""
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
    """(n, n) assignment costs that keep a partial coupling (-1: uncoupled) and couple the rest by their
    agreement with it."""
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
    """Iterated local search from `perm` (updated in place to the best found): perturb the current coupling by
    one to three swaps at atoms that differ, descend, keep it if no worse. Returns the best count."""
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
    """Depth-first branch and bound over a's atoms in `order`: the least count below `upper` and its coupling, or
    (`upper`, no coupling) when there is none; the third value is False when `max_nodes` ran out first."""
    n = len(el)
    perm = np.full(n, -1, np.int64)
    best = np.full(n, -1, np.int64)
    used = np.zeros(n, np.bool_)
    tried = np.full(n, -1, np.int64)  # per depth, the last partner tried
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


# --- solver ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Coupling:
    """`perm[i]`: the atom of b coupled to atom i of a (-1: none, `couple_across` only). `n_diff` = `n_bond` +
    `n_node` + `n_atom` differing variables under it, at least `lower` under any coupling; `n_atom` atoms of
    either molecule are unmatched (their bonds are in `n_bond`, their hydrogens and charges in `n_node`);
    `restarts` rounds of restarts were run."""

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
    """Both molecules in shuffled atom orders (`rng`; as given without) with elements renumbered from 0, their
    node-variable differences, and the shuffles."""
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
    """The best coupling of `b`'s atoms to `a`'s found within about `budget` seconds of restarts (the first
    descent and a round under way are not interrupted: milliseconds at 40 atoms), or in exactly `rounds` rounds
    of them when given, whatever the clock says. `rng` breaks ties and drives the restarts
    (`np.random.default_rng(0)` without one); the result is a function of it only under `rounds`, since how
    many rounds fit a budget depends on the machine. `start` is a coupling to start from instead of the
    neighbourhood assignment (an element-preserving one, e.g. from a common substructure)."""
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
        """Descents alternated with assignment steps against the current coupling, while they lower the count."""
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
        classes_b = np.argsort(el_b, kind="stable")  # b's atoms by element, under the same offsets
        grown, used, queue = np.empty(n, np.int64), np.empty(n, np.bool_), np.empty(n, np.int64)
        deadline = time.perf_counter() + budget
        while cost > lower and (time.perf_counter() < deadline if rounds is None else restarts < rounds):
            # anchors at atoms that still differ, on partners of the most similar neighbourhood or any of the element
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
    """(least n_diff below `upper`, its coupling, whether the search finished) by branch and bound; (None, None,
    finished) when no coupling is below `upper` (default: any). For checking `couple_tensors`."""
    ba, bb, node, el, el_b, _, _, _ = _problem(a, b, None)
    n = len(el)
    adjacency = ba > 0
    order, seen = [], np.zeros(n, bool)
    while len(order) < n:  # breadth first from the atoms of most bonds, so that partners are constrained early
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
    """`t` followed by bare atoms of elements `extra`: no bond, no hydrogen, no charge."""
    n, k = len(t), len(extra)
    bonds = np.zeros((n + k, n + k), np.uint8)
    bonds[:n, :n] = t.bonds
    zeros = np.zeros(k, np.int8)
    return MolTensors(np.concatenate([t.element, extra.astype(np.int8)]), np.concatenate([t.charge, zeros]),
                      np.concatenate([t.hs, zeros]), bonds)


def couple_across(a: MolTensors, b: MolTensors, budget: float = BUDGET, rng: np.random.Generator | None = None,
                  rounds: int | None = None) -> Coupling:
    """`couple_tensors` for molecules whose heavy atoms may differ (a seed one small group away from the
    target's formula). Each molecule is completed with bare atoms (no bond, hydrogen or charge) of the elements
    the other has more of, the two are coupled, and an atom coupled to a bare one is unmatched: `perm` is -1
    for an atom of `a` without partner, and of `b`'s atoms those `perm` does not name have none. An unmatched
    atom costs 1 (`n_atom`), each of its bonds 1 (`n_bond`) and its hydrogen count and charge 1 each when not
    zero (`n_node`), so an added methyl or hydroxyl is 4 with its neighbour's hydrogen. Matching as many atoms
    as the elements allow loses nothing: coupling two atoms never costs more than leaving both unmatched. With
    the same atoms on both sides this is `couple_tensors`."""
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
    """The seed in the target's atom order under `perm`: `permuted(seed, perm)`, and where an atom of the target
    has no partner (-1, `couple_across`) a bare atom of its element. Seed atoms without partner are dropped: this
    is the seed as a state over the target's atoms."""
    perm = np.asarray(perm, np.int64)
    has = perm >= 0
    if has.all():
        return permuted(seed, perm)
    at = np.where(has, perm, 0)
    both = has[:, None] & has[None]
    return MolTensors(target.element.copy(), np.where(has, seed.charge[at], 0).astype(np.int8),
                      np.where(has, seed.hs[at], 0).astype(np.int8), np.where(both, seed.bonds[np.ix_(at, at)], 0).astype(np.uint8))


def _read(target: MolTensors, seed: MolTensors, perm: np.ndarray, across: bool = False) -> Coupling:
    """The counts of a given coupling (no lower bound: 0), which has to be one: an integer per atom of the
    target, a seed atom of its element named once or -1, and -1 (or a seed of other atoms) only `across`."""
    perm = np.asarray(perm)
    ok = perm.dtype.kind in "iu" and perm.shape == (len(target),) and (across or len(seed) == len(target))
    if ok and perm.dtype.kind == "u":  # no unsigned value may pass for -1 once signed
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
    lone = np.ones(len(seed), bool)  # the seed's atoms without partner
    lone[named] = False
    n_bond = np.triu(target.bonds != s.bonds).sum() + np.triu((seed.bonds > 0) & (lone[:, None] | lone[None])).sum()
    n_node = ((target.hs != s.hs).sum() + (target.charge != s.charge).sum()
              + (seed.hs[lone] != 0).sum() + (seed.charge[lone] != 0).sum())
    return Coupling(perm, int(n_bond), int(n_node), 0, 0, int(lone.sum() + (~has).sum()))


@dataclass(frozen=True)
class Aligned:
    """A seed (or rival) coupled to a target: the `coupling` (`.perm`, `.n_diff` and its parts), the `seed` in
    the target's atom order (`placed`), and where the two differ there: `pairs` (n, n) bool, the atom pairs whose
    bond type differs (symmetric: each pair twice), `nodes` (n,) bool, the atoms whose hydrogen count or charge
    differs (one flag where both do, so the masks hold `coupling.n_diff` variables or one fewer per such atom),
    and `unmatched` (n,) bool, the target's atoms the seed has no partner for (none for one formula). Such an
    atom is bare in `seed` and in `nodes` only if the target's has a hydrogen or a charge, so a consumer that
    must regenerate it reads `unmatched`. Across formulas the masks cover the target's atoms only: the seed's
    dropped atoms and their bonds are in `coupling.n_diff` and in no mask, so what the masks hold depends on
    which molecule is the target."""

    coupling: Coupling
    seed: MolTensors
    pairs: np.ndarray
    nodes: np.ndarray
    unmatched: np.ndarray


def align(target: MolTensors, seed: MolTensors, budget: float = BUDGET, rng: np.random.Generator | None = None,
          rounds: int | None = None, perm: np.ndarray | None = None, across: bool = False) -> Aligned:
    """The training-time entry point: two graphs as the model sees them (`casmi.e2s.graphs.Graphs.tensors`) to the
    seed's coupling, the seed in the target's order and the region where they differ. `perm` is a coupling
    already found (a cached one), read instead of solving: two solves of one pair may return different couplings
    of equal or, under a time budget, unequal count (`rounds` makes a solve a function of `rng`). `across`
    allows a seed of another formula (`couple_across`) and a `perm` with unmatched atoms; otherwise either is a
    ValueError, as is a `perm` that is not a coupling of the two."""
    if perm is None:
        c = (couple_across if across else couple_tensors)(target, seed, budget, rng, rounds=rounds)
    else:
        c = _read(target, seed, perm, across)
    s = placed(target, seed, c.perm)
    return Aligned(c, s, target.bonds != s.bonds, (target.hs != s.hs) | (target.charge != s.charge), c.perm < 0)


def couple(mol_a: str | MolTensors, mol_b: str | MolTensors, budget: float = BUDGET,
           rng: np.random.Generator | None = None) -> tuple[np.ndarray, int]:
    """(perm, n_diff): an element-preserving bijection from `mol_a`'s heavy atoms to `mol_b`'s (SMILES or
    tensors) with few differing graph variables, and how many (see the module docstring). `couple_tensors`
    returns the bond/node split and the lower bound as well."""
    c = couple_tensors(_tensors(mol_a), _tensors(mol_b), budget, rng)
    return c.perm, c.n_diff


def diff_region(target: str | MolTensors, rival: str | MolTensors, budget: float = BUDGET,
                rng: np.random.Generator | None = None, perm: np.ndarray | None = None,
                across: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(pair mask (n, n) bool, node mask (n,) bool) in the target's atom order: `align`'s `pairs` and `nodes`
    for SMILES or tensors (`across`: of another formula; `align` also gives the unmatched atoms). A rival
    already in the target's order (`sample_seed`'s) takes `perm=np.arange(n)`."""
    a = align(_tensors(target), _tensors(rival), budget, rng, perm=perm, across=across)
    return a.pairs, a.nodes


# --- training-time source ---------------------------------------------------------------------------------------

class CouplingCache:
    """Couplings by (target key, seed key), in memory, and under `root` when given: every part file there is read
    at construction and `flush` writes the couplings added since as a new part (`casmi.cache.write_part`), so
    loader workers can share what a precompute or an earlier epoch found. A key names one atom order: use the
    SMILES string (or the row of a table of them), not an InChIKey, whose stereoisomers are drawn in different
    orders. A cached coupling fixes its tie-breaks; they were drawn at random once. The couplings handed out are
    read-only. A part with a `tautomer` column predates the drawn reading (its couplings may be of canonical
    tautomers) and is refused."""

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
    """A flow source for `target`: one of `isomer_candidates` (structures of the target's formula) drawn uniformly
    among the `allowed` (a boolean mask over all of them; the caller's split decides what may be a seed, nothing
    here does), as tensors in the target's atom order (`.bonds` is x0's bond matrix, `.hs` and `.charge` its node
    variables) and its n_diff to the target. None when no allowed candidate has the target's atoms.

    Target and candidates are graphs (`MolTensors` of the graph cache: training) or SMILES (read by
    `mol_tensors`). Couplings are kept in `cache` under `keys` = (the target's name, one name per candidate,
    allowed or not), which default to the SMILES and must be given with tensors: a name stands for one atom
    order (the stored SMILES string or the graph cache row, as text). A cached coupling that is not one of the
    two molecules at its recorded count (a name reused for another order) is a ValueError. The seed's region is
    `align(target, seed, perm=np.arange(n))`."""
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
        s = isomer_candidates[i]  # the first drawn candidate that can be coupled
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


# --- batches ----------------------------------------------------------------------------------------------------

PAIR_SCHEMA = {"n_diff": pl.Int32, "n_bond": pl.Int32, "n_node": pl.Int32, "lower": pl.Int32, "n_atoms": pl.Int32,
               "n_presence": pl.Int32, "restarts": pl.Int32, "n_unmatched": pl.Int32, "n_target": pl.Int32}


def _pair_rows(task: tuple[list[tuple[str, str]], float, int, bool]) -> list[tuple | None]:
    """One row of `PAIR_SCHEMA` per (a, b) SMILES pair; None where a molecule has no tensors or, unless `across`,
    the atoms differ. `n_atoms` is a's; `n_presence` counts the differing bond entries over a's atoms where one
    side has no bond (the others differ in type only: bond order, or aromatic against single or double);
    `n_unmatched` the unmatched atoms of both (`Coupling.n_atom`) and `n_target` the variables differing over
    a's atoms (`Aligned`): n_diff for one formula, and across formulas not the same for (a, b) and (b, a)."""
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


RECORD = "pairs.json"  # how a directory of coupled parts was made


def _peak_rss(_: int = 0) -> int:
    """This process's peak resident set, KiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def couple_pairs(pairs: list[tuple[str, str]], workers: int = 16, budget: float = BUDGET, chunk: int = 64,
                 seed: int = 0, pool: mp.pool.Pool | None = None, across: bool = False
                 ) -> pl.DataFrame:
    """`PAIR_SCHEMA` rows of (a, b) SMILES pairs, in order (nulls where there is no coupling), over `workers`
    processes; `across` couples pairs of different formulas too (`couple_across`). Pairs of one molecule should
    be adjacent: each worker keeps the tensors it has read."""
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
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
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
    # Parts are only resumed for the pairs, part size, settings and columns they were written with.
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
