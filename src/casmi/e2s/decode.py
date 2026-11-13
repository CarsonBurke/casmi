"""Exact constrained decoding of a masked region: the most likely completions that are molecules.

Stage 2 of E2S opens a region of a seed graph (`casmi.e2s.flow.Mask`: atom pairs whose bond type is unknown and
atoms whose hydrogen count and charge are) and asks the network once for factorised log-probabilities of the
masked entries. Sampling them spends most draws on graphs that are no molecule or one already drawn; `decode`
returns instead the N completions of highest total log-probability among the valid ones, exactly.

A completion assigns a bond type (`casmi.e2s.graphs.BOND_TYPES`) to every masked pair and a hydrogen count
(0..`MAX_HS`) and a charge (-`MAX_CHARGE`..`MAX_CHARGE`) to every masked node; unmasked entries keep the graph's
values. It is valid when
- RDKit sanitises it (`casmi.e2s.graphs.to_mol`: a Kekule form of the aromatic bonds under the explicit
  hydrogens) and leaves no radical electron, and every atom's bond orders (those of RDKit's Kekule form) plus
  hydrogens are a valence of its element and charge (`Valence`). The second is stricter than RDKit on aromatic
  atoms, where sanitisation lets a carbon carry an aromatic bond, a triple bond and a hydrogen;
- it is written the way E2S writes molecules, a fixed point of sanitisation: the aromatic bonds are exactly
  those RDKit perceives and no group is one RDKit rewrites, so a benzene ring drawn with alternating bonds, an
  aromatic type on a bond of no aromatic ring, or a nitro group drawn N(=O)=O is no completion (the molecule
  has one, its sanitised form), and one molecule is one completion per atom labelling;
- the formula is the graph's: the masked nodes' hydrogens and charges sum to what they were (heavy atoms are
  fixed);
- it has `components` connected components (1: a molecule).
Completions need not be canonical tautomers; `decode` merges them by the metric key (`casmi.chem.metric_key`,
as `casmi.e2s.graphs.round_trip` reads it) and a key scores as its best completion.

Search. Best-first branch and bound over the masked entries in a fixed order (`_plan`: pairs in a breadth-first
order of the atoms they touch, an atom's node right after its last pair). A partial assignment's bound is its
log-probability so far plus every undecided entry's maximum, which no completion below it exceeds, so leaves
leave the queue in non-increasing score and the first N valid distinct keys are the answer; ties leave deepest
first, which makes the search depth-first, and the queue short, under uniform logits. Pruned as entries are
decided (`_search`), all necessary conditions of validity:
- an atom's bond orders so far, and what its undecided pairs can still add, against the valences its element
  allows (`Valence`: derived from RDKit itself, so the kernel refuses nothing RDKit accepts);
- an atom whose pairs are all decided: its hydrogens and charge if unmasked must fit exactly; if masked, only
  the (hydrogens, charge) its bonds allow are branched on, one child where valence determines them;
- the hydrogen and charge totals against what the undecided nodes can still hold.
Connectivity is checked on full assignments (union-find over the components the unmasked bonds leave), and
RDKit has the last word on each (`Completions`): Kekule forms, perceived aromaticity. Nothing is assumed of
how many aromatic bonds an atom has: an aryne's triple-bonded atoms have one.

Block by block. `beam` decodes a region as a sequence of blocks, asking an injected model for each block's
log-probabilities given what the earlier blocks decided, and keeps the best partial completions; `Completions`
with `later` is the search of one block, which prunes only what no later block can repair.

Limits. Scores are float64 sums: completions closer than rounding (~1e-12) may leave in either order. A masked
node whose true hydrogens exceed `MAX_HS` or charge `MAX_CHARGE` cannot be completed to the truth (the flow's
classes, `casmi.e2s.flow`). The queue is bounded by `max_nodes`; a search that would outgrow it stops
(`Completions.overflow`).
"""

from __future__ import annotations

import heapq
import itertools
from collections import namedtuple
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
from numba import njit
from rdkit import Chem

from casmi.chem import ELEMENTS, metric_key
from casmi.e2s.flow import MAX_CHARGE, MAX_HS, N_CHARGE, N_HS, Mask
from casmi.e2s.graphs import _RDKIT_BOND, AROMATIC, N_BOND_TYPES, NONE, MolTensors, _unsanitised, to_mol

MAX_VALENCE = 6  # the largest bond orders + hydrogens an atom may have (sulfur's, a hexafluorophosphate's)
TABLE_CHARGE = 4  # `Valence` tables cover charges -4..4 (an unmasked atom beyond has no valid completion)
N_NODE = N_HS * N_CHARGE  # a node entry's values: hydrogens * N_CHARGE + charge class
_ORDER = np.array([0, 1, 2, 3, 1], np.int64)  # what a bond type adds to an atom's bond orders; aromatic 1
_BOND_ORDER = np.array([0, 1, 2, 3, 1.5])  # a bond type in RDKit's adjacency matrix
EXHAUSTED, FULL, GROW = range(3)  # why `_search` returned: nothing left, output full, queue full
_NO_KEY = ""


# --- which atoms exist ------------------------------------------------------------------------------------------

def _rdkit_accepts(symbol: str, charge: int, valence: int) -> bool:
    """Whether RDKit takes an atom of this element and charge with `valence` single bonds, without radicals."""
    mol = Chem.RWMol()
    atom = Chem.Atom(symbol)
    atom.SetFormalCharge(charge)
    atom.SetNoImplicit(True)
    mol.AddAtom(atom)
    for _ in range(valence):
        methyl = Chem.Atom("C")
        methyl.SetNumExplicitHs(3)
        methyl.SetNoImplicit(True)
        mol.AddBond(0, mol.AddAtom(methyl), Chem.BondType.SINGLE)
    out = mol.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:  # whatever RDKit raises on a valence it refuses
        return False
    return out.GetAtomWithIdx(0).GetNumRadicalElectrons() == 0


@dataclass(frozen=True)
class Valence:
    """The atom states completions may hold, as bit sets: bit v of `plain[e, q + TABLE_CHARGE]` says an atom of
    element e (`casmi.chem.ELEMENTS`) and charge q without aromatic bonds may have bond orders plus hydrogens v;
    `arom` likewise for an atom with aromatic bonds, each counted 1 (its Kekule double bond, if it has one, is
    not in v). Both int64 (elements, 2 * TABLE_CHARGE + 1).

    `plain` is the definition of an atom's valence being satisfied and `arom` what the search can test before a
    Kekule form exists. They constrain the atoms of masked entries (and, of a completion with aromatic bonds,
    every atom, whose Kekule form the completion may shift); a narrower table (`observed`) is a stricter
    validity."""

    plain: np.ndarray
    arom: np.ndarray

    @classmethod
    @cache
    def rdkit(cls) -> Valence:
        """Every state up to `MAX_VALENCE` RDKit sanitises without a radical electron, where RDKit has a rule:
        an element and charge it takes at every valence (a fluorine at -2) it knows nothing of, and has no
        state here. RDKit's test is a function of the element, the charge and the total valence alone (hydrogens
        and bonds of any order count alike); an aromatic atom's Kekule form adds one double bond or none to
        the aromatic bonds counted 1."""
        plain = np.zeros((len(ELEMENTS), 2 * TABLE_CHARGE + 1), np.int64)
        for e, symbol in enumerate(ELEMENTS):
            if symbol == "H":
                continue
            for q in range(-TABLE_CHARGE, TABLE_CHARGE + 1):
                bits = sum(int(_rdkit_accepts(symbol, q, v)) << v for v in range(MAX_VALENCE + 1))
                plain[e, q + TABLE_CHARGE] = 0 if bits == 2 ** (MAX_VALENCE + 1) - 1 else bits
        return cls(plain, plain | (plain >> 1))

    @classmethod
    def observed(cls, molecules: Iterable[MolTensors], min_count: int = 1) -> Valence:
        """The states at least `min_count` atoms of these molecules are in (Kekule bond orders plus hydrogens),
        among `rdkit()`'s: what uniform logits should be allowed to propose, since RDKit takes charge states no
        molecule has (a carbanion beside every cation). A completion with an atom in no such state is invalid
        under this table, the true one included."""
        counts = np.zeros((len(ELEMENTS), 2 * TABLE_CHARGE + 1, MAX_VALENCE + 1), np.int64)
        for t in molecules:
            mol = to_mol(t)
            Chem.Kekulize(mol, clearAromaticFlags=True)
            total = Chem.GetAdjacencyMatrix(mol, useBO=True, force=True).sum(1).astype(np.int64) + t.hs
            keep = (np.abs(t.charge) <= TABLE_CHARGE) & (total <= MAX_VALENCE)
            np.add.at(counts, (t.element[keep], t.charge[keep] + TABLE_CHARGE, total[keep]), 1)
        plain = ((counts >= min_count) << np.arange(MAX_VALENCE + 1)).sum(-1) & cls.rdkit().plain
        return cls(plain, plain | (plain >> 1))


# --- kernels ----------------------------------------------------------------------------------------------------

# A region's search plan (`_plan`). Entries ("variables") in search order: `kind` 0 a pair, 1 a node; `a`, `b` the
# local atoms (b = -1 for a node); `left_a`, `left_b` the atom's masked pairs still undecided after this one;
# `logp` (variables, N_NODE) the values' log-probabilities (a pair uses the first N_BOND_TYPES), `best` their
# maximum; `src` the pair's or node's index in the caller's lists. Local atoms (those of masked entries): `atoms`
# their indices in the molecule; `s0`, `k0` bond orders and aromatic bonds over unmasked pairs; `free` whether the
# node is masked, `h0` its hydrogens if not; `plain`, `arom` (atoms, N_CHARGE) the `Valence` bit sets per charge
# class (an unmasked atom's own charge in column 0); `hi`, `lo` the largest and smallest bond orders the atom can
# end with (a masked node's hydrogens taken as 0 and MAX_HS); `comp` the atom's component under the unmasked
# bonds, of `n_comp`; `h_target`, `q_target` what the masked nodes' hydrogens and charges must sum to. A block
# before the last (`final` False) leaves entries to later blocks: `slack` the atom's pairs among them, and `free`
# is set as well where the node is theirs.
Plan = namedtuple("Plan", ["kind", "a", "b", "left_a", "left_b", "src", "logp", "best", "atoms", "s0", "k0", "free",
                           "h0", "plain", "arom", "hi", "lo", "comp", "n_comp", "h_target", "q_target", "slack",
                           "final"])


@njit(cache=True)
def _bit_range(mask):
    """(lowest, highest) set bit; (MAX_VALENCE + 1, -1) of an empty set."""
    low, high = MAX_VALENCE + 1, -1
    for v in range(MAX_VALENCE + 1):
        if (mask >> v) & 1:
            high = v
            if low > v:
                low = v
    return low, high


@njit(cache=True)
def _plan(bonds, hs, charge, element, pair_i, pair_j, nodes, bond_lp, hs_lp, charge_lp, plain, arom, later_pair,
          later_node, final, h_total, q_total):
    """The `Plan` of a region: masked pairs (`pair_i`, `pair_j`) and masked nodes (`nodes`, atom indices) of a
    molecule, with their log-probabilities (`bond_lp` (pairs, N_BOND_TYPES), `hs_lp` (nodes, N_HS), `charge_lp`
    (nodes, N_CHARGE)) and the `Valence` tables; `later_pair` (n, n) and `later_node` (n,) bool the entries later
    blocks decide (none if `final`), `h_total`, `q_total` the hydrogens and charge of the finished molecule."""
    n, n_pairs, n_nodes = len(element), len(pair_i), len(nodes)
    loc = np.full(n, -1, np.int64)
    atoms = np.empty(n, np.int64)
    m = 0
    for p in range(n_pairs):
        for g in (pair_i[p], pair_j[p]):
            if loc[g] < 0:
                loc[g] = m
                atoms[m] = g
                m += 1
    for g in nodes:
        if loc[g] < 0:
            loc[g] = m
            atoms[m] = g
            m += 1
    atoms = atoms[:m]
    free = later_node[atoms]
    slack = later_pair[atoms].sum(1)
    node_of = np.full(m, -1, np.int64)
    for i in range(n_nodes):
        free[loc[nodes[i]]] = True
        node_of[loc[nodes[i]]] = i
    hidden = later_pair.copy()  # the pairs whose bond is not known: this block's and later ones'
    for p in range(n_pairs):
        hidden[pair_i[p], pair_j[p]] = hidden[pair_j[p], pair_i[p]] = True
    masked = np.zeros((m, m), np.bool_)
    degree = np.zeros(m, np.int64)
    for p in range(n_pairs):
        a, b = loc[pair_i[p]], loc[pair_j[p]]
        masked[a, b] = masked[b, a] = True
        degree[a] += 1
        degree[b] += 1

    # Atoms breadth-first over the masked pairs from the busiest, so that an atom's pairs are decided close
    # together and its valence prunes early; pairs by their later atom, then their earlier.
    pos = np.full(m, -1, np.int64)
    queue = np.empty(m, np.int64)
    placed = 0
    while placed < m:
        start = -1
        for a in range(m):
            if pos[a] < 0 and (start < 0 or degree[a] > degree[start]):
                start = a
        pos[start] = placed
        queue[placed] = start
        head = placed
        placed += 1
        while head < placed:
            a = queue[head]
            head += 1
            for b in range(m):
                if masked[a, b] and pos[b] < 0:
                    pos[b] = placed
                    queue[placed] = b
                    placed += 1
    rank = np.empty(n_pairs, np.int64)
    for p in range(n_pairs):
        a, b = pos[loc[pair_i[p]]], pos[loc[pair_j[p]]]
        rank[p] = max(a, b) * m + min(a, b)
    order = np.argsort(rank)

    n_vars = n_pairs + n_nodes
    kind = np.zeros(n_vars, np.int64)
    va = np.zeros(n_vars, np.int64)
    vb = np.full(n_vars, -1, np.int64)
    left_a = np.zeros(n_vars, np.int64)
    left_b = np.zeros(n_vars, np.int64)
    src = np.zeros(n_vars, np.int64)
    logp = np.full((n_vars, N_NODE), -np.inf)
    left = degree.copy()
    v = 0
    for step in range(-1, n_pairs):
        if step < 0:  # nodes of atoms without a masked pair come first
            done = queue[:m]
        else:
            p = order[step]
            a, b = loc[pair_i[p]], loc[pair_j[p]]
            left[a] -= 1
            left[b] -= 1
            va[v], vb[v], left_a[v], left_b[v], src[v] = a, b, left[a], left[b], p
            logp[v, :N_BOND_TYPES] = bond_lp[p]
            v += 1
            done = np.array([a, b])
        for a in done:
            if node_of[a] >= 0 and left[a] == 0 and (step >= 0 or degree[a] == 0):
                i = node_of[a]
                kind[v], va[v], src[v] = 1, a, i
                for h in range(N_HS):
                    for c in range(N_CHARGE):
                        logp[v, h * N_CHARGE + c] = hs_lp[i, h] + charge_lp[i, c]
                v += 1
    best = np.empty(n_vars)
    for v in range(n_vars):
        best[v] = logp[v].max()

    s0 = np.zeros(m, np.int64)
    k0 = np.zeros(m, np.int64)
    h0 = np.zeros(m, np.int64)
    t_plain = np.zeros((m, N_CHARGE), np.int64)
    t_arom = np.zeros((m, N_CHARGE), np.int64)
    hi = np.zeros(m, np.int64)
    lo = np.zeros(m, np.int64)
    h_target, q_target = h_total, q_total  # less what the unmasked nodes hold
    for g in range(n):
        if loc[g] < 0 or node_of[loc[g]] < 0:
            h_target -= hs[g]
            q_target -= charge[g]
    for a in range(m):
        g = atoms[a]
        for j in range(n):
            t = bonds[g, j]
            if t and not hidden[g, j]:
                s0[a] += _ORDER[t]
                k0[a] += t == AROMATIC
        e = element[g]
        if free[a]:
            union = 0
            for c in range(N_CHARGE):
                t_plain[a, c] = plain[e, c - MAX_CHARGE + TABLE_CHARGE]
                t_arom[a, c] = arom[e, c - MAX_CHARGE + TABLE_CHARGE]
                union |= t_plain[a, c] | t_arom[a, c]
            low, high = _bit_range(union)
            hi[a], lo[a] = high, low - MAX_HS
        else:
            h0[a] = hs[g]
            if abs(charge[g]) <= TABLE_CHARGE:
                t_plain[a, 0] = plain[e, charge[g] + TABLE_CHARGE]
                t_arom[a, 0] = arom[e, charge[g] + TABLE_CHARGE]
            low, high = _bit_range(t_plain[a, 0] | t_arom[a, 0])
            hi[a], lo[a] = high - h0[a], low - h0[a]

    # Components under the unmasked bonds: all a completion's masked pairs have to join.
    comp = np.full(n, -1, np.int64)
    stack = np.empty(n, np.int64)
    n_comp = 0
    for root in range(n):
        if comp[root] >= 0:
            continue
        comp[root] = n_comp
        stack[0] = root
        top = 1
        while top:
            top -= 1
            u = stack[top]
            for w in range(n):
                if bonds[u, w] and comp[w] < 0 and not hidden[u, w]:
                    comp[w] = n_comp
                    stack[top] = w
                    top += 1
        n_comp += 1
    return Plan(kind, va, vb, left_a, left_b, src, logp, best, atoms, s0, k0, free, h0, t_plain, t_arom, hi, lo,
                comp[atoms], n_comp, h_target, q_target, slack, final)


@njit(cache=True)
def _before(bound, depth, x, y):
    """Whether queue node x leaves before y: the higher bound, then the deeper."""
    return bound[x] > bound[y] or (bound[x] == bound[y] and depth[x] > depth[y])


@njit(cache=True)
def _push(heap, size, bound, depth, x):
    i = size
    heap[i] = x
    while i > 0:
        up = (i - 1) // 2
        if not _before(bound, depth, heap[i], heap[up]):
            break
        heap[i], heap[up] = heap[up], heap[i]
        i = up


@njit(cache=True)
def _pop(heap, size, bound, depth):
    """Removes and returns the first node of a queue of `size` nodes."""
    x = heap[0]
    size -= 1
    heap[0] = heap[size]
    i = 0
    while True:
        first = i
        for child in (2 * i + 1, 2 * i + 2):
            if child < size and _before(bound, depth, heap[child], heap[first]):
                first = child
        if first == i:
            return x
        heap[i], heap[first] = heap[first], heap[i]
        i = first


@njit(cache=True)
def _atom_fits(plan, a, s, k, left):
    """Whether local atom a, with bond orders `s` and `k` aromatic bonds over its decided pairs and `left`
    masked pairs undecided, can still end in an allowed state. Pairs of later blocks are undecided too; only
    the upper bound binds while there are any."""
    left += plan.slack[a]
    if s > plan.hi[a] or s + 3 * left < plan.lo[a]:
        return False
    if left:
        return True
    if plan.free[a]:
        states = 0  # over the charges, the hydrogen counts that fit
        for c in range(N_CHARGE):
            states |= ((plan.arom[a, c] if k else plan.plain[a, c]) >> s) & (2 ** N_HS - 1)
        return states != 0
    return ((plan.arom[a, 0] if k else plan.plain[a, 0]) >> (s + plan.h0[a])) & 1 == 1


@njit(cache=True)
def _totals_fit(plan, first, s, left, h_used, q_used):
    """Whether the masked nodes of variables `first` on can still bring the hydrogens and charges to their
    targets, given every atom's bond orders `s` and undecided pairs `left`."""
    if not plan.final:  # later blocks' nodes share the totals
        return True
    h_min, h_max, n_rest = h_used, h_used, 0
    for v in range(first, len(plan.kind)):
        if plan.kind[v]:
            a = plan.a[v]
            n_rest += 1
            h_max += min(MAX_HS, max(0, plan.hi[a] - s[a]))
            h_min += max(0, plan.lo[a] + MAX_HS - s[a] - 3 * left[a])
    return h_min <= plan.h_target <= h_max and abs(plan.q_target - q_used) <= MAX_CHARGE * n_rest


@njit(cache=True)
def _search(plan, components, pool, bound, depth, heap, spare, state, out, out_score):
    """Runs the search until `out` is full (returns (written, FULL)), the queue has no room for a node's children
    ((written, GROW): call again with larger arrays) or nothing is left ((written, EXHAUSTED)). Rows of `out`
    are full assignments (a value per variable of the plan) passing every pruning test and connectivity, in
    non-increasing `out_score`.

    The queue lives in the caller's arrays, so a call resumes the last: `pool` (nodes, variables) int8 the
    assignments, `bound` and `depth` per node, `heap` the node ids in heap order, `spare` released ids, `state`
    = [queue size, spare ids, ids ever used, started]."""
    n_vars, m = len(plan.kind), len(plan.atoms)
    size, n_spare, used = state[0], state[1], state[2]
    if not state[3]:
        state[3] = 1
        bound[0], depth[0] = plan.best.sum(), 0
        heap[0] = 0
        size, used = 1, 1
    s = np.empty(m, np.int64)
    k = np.empty(m, np.int64)
    left = np.empty(m, np.int64)
    parent = np.empty(plan.n_comp, np.int64)
    written, why = 0, EXHAUSTED
    while size:
        if written == len(out):
            why = FULL
            break
        if n_spare + len(bound) - used < N_NODE:
            why = GROW
            break
        x = _pop(heap, size, bound, depth)
        size -= 1
        spare[n_spare] = x
        n_spare += 1
        d, above = depth[x], bound[x]  # read now: a child may take x's place
        if d == n_vars:
            joined = plan.n_comp
            if joined > 1:
                parent[:] = np.arange(plan.n_comp)
                for v in range(n_vars):
                    if plan.kind[v] == 0 and pool[x, v]:
                        i, j = plan.comp[plan.a[v]], plan.comp[plan.b[v]]
                        while parent[i] != i:
                            parent[i] = parent[parent[i]]
                            i = parent[i]
                        while parent[j] != j:
                            parent[j] = parent[parent[j]]
                            j = parent[j]
                        if i != j:
                            parent[i] = j
                            joined -= 1
            if joined == components or not plan.final:
                out[written] = pool[x]
                out_score[written] = above
                written += 1
            continue
        s[:] = plan.s0
        k[:] = plan.k0
        left[:] = 0
        h_used = q_used = 0
        for v in range(n_vars):
            if plan.kind[v] == 0:
                if v < d:
                    t = pool[x, v]
                    s[plan.a[v]] += _ORDER[t]
                    s[plan.b[v]] += _ORDER[t]
                    k[plan.a[v]] += t == AROMATIC
                    k[plan.b[v]] += t == AROMATIC
                else:
                    left[plan.a[v]] += 1
                    left[plan.b[v]] += 1
            elif v < d:
                h_used += pool[x, v] // N_CHARGE
                q_used += pool[x, v] % N_CHARGE - MAX_CHARGE
        a = plan.a[d]
        for value in range(N_BOND_TYPES if plan.kind[d] == 0 else N_NODE):
            lp = plan.logp[d, value]
            if lp == -np.inf:
                continue
            if plan.kind[d] == 0:
                b = plan.b[d]
                add, ar = _ORDER[value], value == AROMATIC
                if not (_atom_fits(plan, a, s[a] + add, k[a] + ar, left[a] - 1)
                        and _atom_fits(plan, b, s[b] + add, k[b] + ar, left[b] - 1)):
                    continue
                s[a] += add
                s[b] += add
                left[a] -= 1
                left[b] -= 1
                fits = _totals_fit(plan, d + 1, s, left, h_used, q_used)
                s[a] -= add
                s[b] -= add
                left[a] += 1
                left[b] += 1
            else:
                h, c = value // N_CHARGE, value % N_CHARGE
                if plan.slack[a]:  # later pairs add 0 to 3 each, and may be the atom's first aromatic bonds
                    low, high = _bit_range(plan.arom[a, c])
                    fits = s[a] + h <= high and s[a] + h + 3 * plan.slack[a] >= low
                else:
                    fits = ((plan.arom[a, c] if k[a] else plan.plain[a, c]) >> (s[a] + h)) & 1 == 1
                fits = (fits and _totals_fit(plan, d + 1, s, left, h_used + h, q_used + c - MAX_CHARGE))
            if not fits:
                continue
            if n_spare:
                n_spare -= 1
                y = spare[n_spare]
            else:
                y = used
                used += 1
            pool[y, :d] = pool[x, :d]
            pool[y, d] = value
            depth[y] = d + 1
            if d + 1 == n_vars:  # a leaf's bound is its score, summed in one order whatever the path
                total = 0.0
                for v in range(n_vars):
                    total += plan.logp[v, pool[y, v]]
                bound[y] = total
            else:
                bound[y] = above - plan.best[d] + lp
            _push(heap, size, bound, depth, y)
            size += 1
    state[0], state[1], state[2] = size, n_spare, used
    return written, why


# --- completions ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Completion:
    """A valid completion: its total log-probability over the masked entries, its tensors (the graph's atom
    order) and its sanitised molecule; of a block before the last, a partial one, which has no molecule yet."""

    logp: float
    tensors: MolTensors
    mol: Chem.Mol | None


@dataclass(frozen=True)
class Product:
    """A decoded structure: its metric key, the canonical SMILES of its best completion, that completion's
    log-probability and tensors."""

    key: str
    smiles: str
    logp: float
    tensors: MolTensors


def _region(mask: Mask) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A mask's entries: the pairs (i < j) and the node atoms, int64."""
    pair_i, pair_j = np.nonzero(np.triu(mask.pair, 1))
    return pair_i.astype(np.int64), pair_j.astype(np.int64), np.flatnonzero(mask.node).astype(np.int64)


class Completions:
    """The valid completions of a masked region of `t`, best first (an iterator of `Completion`).

    Log-probabilities as the flow heads give them, over the whole molecule: `bond_logp` (n, n, bond types),
    `hs_logp` (n, `N_HS`), `charge_logp` (n, `N_CHARGE`); only masked entries are read, None is uniform (0), and
    a value at -inf is never taken. After iteration: `candidates` assignments passed the kernel's tests, `valid`
    of them RDKit's; `exhausted` says every valid completion was yielded, `overflow` that the queue outgrew
    `max_nodes` and the search stopped short.

    Block by block (`beam`): `later` are the entries blocks after this one decide, whose values in `t` are not
    read. The completions are then partial: every one a later block can still make valid is yielded (an atom
    with a later pair or node is only held under its largest valence; connectivity, the totals and RDKit wait
    for the last block), as may be some that none can. `hydrogens` and `charge` are the finished molecule's
    totals (default `t`'s own), which the last block's nodes must bring the graph to."""

    def __init__(self, t: MolTensors, mask: Mask, bond_logp: np.ndarray | None = None,
                 hs_logp: np.ndarray | None = None, charge_logp: np.ndarray | None = None, *,
                 valence: Valence | None = None, components: int = 1, max_nodes: int = 1 << 22,
                 later: Mask | None = None, hydrogens: int | None = None, charge: int | None = None):
        self.t = t
        self.final = later is None
        n = len(t.element)
        later_pair = np.zeros((n, n), bool) if later is None else later.pair & ~mask.pair
        later_node = np.zeros(n, bool) if later is None else later.node & ~mask.node
        self.pair_i, self.pair_j, self.nodes = _region(mask)
        self.valence = valence = Valence.rdkit() if valence is None else valence
        bond_lp = np.zeros((len(self.pair_i), N_BOND_TYPES)) if bond_logp is None else bond_logp[self.pair_i, self.pair_j]
        hs_lp = np.zeros((len(self.nodes), N_HS)) if hs_logp is None else hs_logp[self.nodes]
        charge_lp = np.zeros((len(self.nodes), N_CHARGE)) if charge_logp is None else charge_logp[self.nodes]
        self.plan = _plan(np.ascontiguousarray(t.bonds), np.ascontiguousarray(t.hs), np.ascontiguousarray(t.charge),
                          np.ascontiguousarray(t.element), self.pair_i, self.pair_j, self.nodes,
                          np.ascontiguousarray(bond_lp, np.float64), np.ascontiguousarray(hs_lp, np.float64),
                          np.ascontiguousarray(charge_lp, np.float64), valence.plain, valence.arom,
                          np.ascontiguousarray(later_pair), later_node, self.final,
                          int(t.hs.sum()) if hydrogens is None else hydrogens,
                          int(t.charge.sum()) if charge is None else charge)
        self.components, self.max_nodes = components, max_nodes
        self.candidates = self.valid = 0
        self.exhausted = self.overflow = False
        self._queue = self._arrays(64)
        self._state = np.zeros(4, np.int64)
        self._batch = 16  # assignments asked of the kernel per call; doubles, since most callers stop early
        self._template: Chem.RWMol | None = None

    def _arrays(self, nodes: int) -> tuple[np.ndarray, ...]:
        return (np.zeros((nodes, len(self.plan.kind)), np.int8), np.zeros(nodes), np.zeros(nodes, np.int64),
                np.zeros(nodes, np.int64), np.zeros(nodes, np.int64))

    def assignments(self) -> Iterator[tuple[float, np.ndarray]]:
        """(score, values per plan variable) of the assignments the kernel passes, best first: completions but
        for RDKit's judgement."""
        while not (self.exhausted or self.overflow):
            out = np.empty((self._batch, len(self.plan.kind)), np.int8)
            score = np.empty(self._batch)
            written, why = _search(self.plan, self.components, *self._queue, self._state, out, score)
            if why == GROW:
                nodes = 2 * len(self._queue[1])
                if nodes > self.max_nodes:
                    self.overflow = True
                else:
                    grown = self._arrays(nodes)
                    for old, new in zip(self._queue, grown, strict=True):
                        new[:len(old)] = old
                    self._queue = grown
            self.exhausted = why == EXHAUSTED
            self._batch = min(2 * self._batch, 4096)
            self.candidates += written
            yield from zip(score[:written].tolist(), out[:written], strict=True)

    def tensors(self, values: np.ndarray) -> MolTensors:
        """The molecule's tensors under an assignment."""
        plan, t = self.plan, self.t
        bonds, hs, charge = t.bonds.copy(), t.hs.copy(), t.charge.copy()
        pair = plan.kind == 0
        i, j = self.pair_i[plan.src[pair]], self.pair_j[plan.src[pair]]
        bonds[i, j] = bonds[j, i] = values[pair]
        atoms = self.nodes[plan.src[~pair]]
        hs[atoms] = values[~pair] // N_CHARGE
        charge[atoms] = values[~pair] % N_CHARGE - MAX_CHARGE
        return MolTensors(t.element, charge, hs, bonds)

    def molecule(self, done: MolTensors) -> Chem.Mol | None:
        """The sanitised molecule of a completion's tensors, None if it is not valid: `casmi.e2s.graphs.to_mol`
        built by editing a copy of the seed's molecule (only masked entries differ), then the radical and
        perceived-aromaticity tests."""
        if self._template is None:
            self._template = _unsanitised(self.t)
        mol = Chem.RWMol(self._template)
        t = self.t
        for i, j in zip(self.pair_i.tolist(), self.pair_j.tolist(), strict=True):
            code = int(done.bonds[i, j])
            if code == t.bonds[i, j]:
                continue
            if code == NONE:
                mol.RemoveBond(i, j)
                continue
            if t.bonds[i, j] == NONE:
                mol.AddBond(i, j, _RDKIT_BOND[code])
            bond = mol.GetBondBetweenAtoms(i, j)
            bond.SetBondType(_RDKIT_BOND[code])
            bond.SetIsAromatic(code == AROMATIC)
        touched = self.plan.atoms
        aromatic = (done.bonds[touched] == AROMATIC).any(1)
        for g, ar in zip(touched.tolist(), aromatic.tolist(), strict=True):
            atom = mol.GetAtomWithIdx(g)
            atom.SetNumExplicitHs(int(done.hs[g]))
            atom.SetFormalCharge(int(done.charge[g]))
            atom.SetIsAromatic(ar)
        try:
            Chem.SanitizeMol(mol)
        except Exception:  # whatever RDKit raises on tensors that are not a molecule
            return None
        if any(mol.GetAtomWithIdx(g).GetNumRadicalElectrons() for g in touched.tolist()):
            return None
        # Sanitisation must have left the graph as written: the aromatic bonds (1.5 in RDKit's adjacency) where
        # the tensors have them, and no group rewritten (it turns a pentavalent nitro into its charged form).
        if not np.array_equal(Chem.GetAdjacencyMatrix(mol, useBO=True), _BOND_ORDER[done.bonds]):
            return None
        if any(a.GetFormalCharge() != q for a, q in zip(mol.GetAtoms(), done.charge.tolist(), strict=True)):
            return None
        if aromatic.any():  # sanitisation is lenient on aromatic atoms: their valences in its Kekule form
            kekule = Chem.Mol(mol)  # which carries the cached adjacency over: hence `force`
            Chem.Kekulize(kekule, clearAromaticFlags=True)
            total = Chem.GetAdjacencyMatrix(kekule, useBO=True, force=True).sum(1).astype(np.int64) + done.hs
            known = np.abs(done.charge) <= TABLE_CHARGE
            allowed = self.valence.plain[t.element[known], done.charge[known] + TABLE_CHARGE]
            if not (known.all() and total.max() <= MAX_VALENCE and ((allowed >> total[known]) & 1).all()):
                return None
        return mol.GetMol()

    def __iter__(self) -> Iterator[Completion]:
        for score, values in self.assignments():
            done = self.tensors(values)
            mol = self.molecule(done) if self.final else None
            if mol is not None or not self.final:
                self.valid += 1
                yield Completion(score, done, mol)


def _products(completions: Iterable[Completion], n: int | None) -> list[Product]:
    """The first `n` distinct structures (all with `n` None) of completions in best-first order."""
    found: list[Product] = []
    keys: dict[str, str] = {}  # canonical SMILES -> metric key, the costly step, once per graph
    taken: set[str] = {_NO_KEY}
    for c in completions:
        if n is not None and len(found) >= n:
            break
        smiles = Chem.MolToSmiles(c.mol)
        if smiles in keys:
            continue
        key = keys[smiles] = metric_key(smiles) or _NO_KEY
        if key not in taken:
            taken.add(key)
            found.append(Product(key, smiles, c.logp, c.tensors))
    return found


def decode(t: MolTensors, mask: Mask, n: int | None, bond_logp: np.ndarray | None = None,
           hs_logp: np.ndarray | None = None, charge_logp: np.ndarray | None = None, *,
           valence: Valence | None = None, components: int = 1, max_nodes: int = 1 << 22) -> list[Product]:
    """The `n` most likely distinct structures (all with `n` None) among the valid completions of a masked region,
    best first: see the module docstring and `Completions` for the arguments. Structures are told apart by
    metric key; one that RDKit's tautomer canonicaliser refuses has no key and is left out."""
    return _products(Completions(t, mask, bond_logp, hs_logp, charge_logp, valence=valence, components=components,
                                 max_nodes=max_nodes), n)


Logits = tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]  # bond, hydrogen, charge: `Completions`


def beam(t: MolTensors, blocks: Sequence[Mask], logits: Callable[[MolTensors, Mask], Logits], width: int, *,
         n: int | None = None, valence: Valence | None = None, components: int = 1,
         max_nodes: int = 1 << 22) -> list[Product]:
    """Decodes a region block by block with a model that is asked again after each block: the `n` (default
    `width`) best distinct structures the beam ends with, scored by the sum of their blocks' log-probabilities.

    `blocks` partition the region (disjoint masks, in decoding order). `logits(graph, block)` is the model call:
    the log-probabilities (`Completions`' three arrays) of the block's entries given a graph whose earlier
    blocks hold a beam member's values and whose later blocks still hold `t`'s. After each block the beam keeps
    the `width` most likely partial completions, exactly (members' completions are merged best first, and a
    partial completion is dropped by the search only if no later block can make it valid); the last block's are
    valid completions, of which structures are told apart by metric key as in `decode`. A beam wide enough to
    hold every partial completion returns what a search of the whole region under the same model would."""
    hydrogens, charge = int(t.hs.sum()), int(t.charge.sum())
    members = [Completion(0.0, t, None)]
    for b, block in enumerate(blocks):
        rest = blocks[b + 1:]
        later = Mask(np.any([r.pair for r in rest], 0), np.any([r.node for r in rest], 0)) if rest else None
        streams = [_extended(m, Completions(m.tensors, block, *logits(m.tensors, block), valence=valence,
                                            components=components, max_nodes=max_nodes, later=later,
                                            hydrogens=hydrogens, charge=charge)) for m in members]
        merged = heapq.merge(*streams, key=lambda c: -c.logp)
        if later is None:
            return _products(merged, width if n is None else n)
        members = list(itertools.islice(merged, width))
    return []


def _extended(member: Completion, completions: Iterable[Completion]) -> Iterator[Completion]:
    """A beam member's completions of the next block, scored from the first block on."""
    for c in completions:
        yield Completion(member.logp + c.logp, c.tensors, c.mol)
