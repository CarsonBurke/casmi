"""RDKit's per-atom and per-bond features of a drawn graph, computed from the graph alone (numba, no RDKit).

A drawn graph is what `casmi.e2s.graphs` stores and the serving pack ships: per atom its element (index into
`casmi.chem.ELEMENTS`), total hydrogens and formal charge, per bond its two atoms and type (1 single, 2 double,
3 triple, 4 aromatic: RDKit's perceived aromaticity). From these, `features` gives `casmi.molstore.atom_features`
and `bond_features` as RDKit computes them on a sanitised molecule:

  atom   element, degree (≤ 6), total H (≤ 4), charge + 2 (clipped to 0..4), aromatic, rings through the atom
         (≤ 3), smallest ring size (≤ 9, 0 outside rings), hybridisation code, total valence (≤ 6)
  bond   type, conjugated, in a ring

How each is reproduced:
- **Rings.** A bond is in a ring when it is not a bridge. Rings are the relevant cycles: the cycles that are
  not a GF(2) sum of shorter ones (Horton's candidate cycles, reduced shortest first). That is the union of all
  minimum cycle bases, which RDKit's symmetrised SSSR approximates.
- **Valence.** RDKit takes it from the Kekulé form. An aromatic atom has a double bond in that form when its
  σ count (an aromatic bond counts 1) lies below the least valence its element and charge allow (`_VALENCES`).
- **Conjugation and hybridisation.** RDKit's rules (`ConjugHybrid.cpp`: `isAtomConjugCand`, `markConjAtomBonds`,
  `numBondsPlusLonePairs`), applied to those valences.

Radical electrons and isotopes are not in a drawn graph, so a structure that has them is outside this
function's contract. Agreement with RDKit is measured, not assumed: on 200k store representatives (2026-11-12,
data/tmp/datacore_20261112/parity.json; the script, `measure0.py parity`, is archived in
data/tmp/archive/datacore-skeleton-switch-2026-11-12.tgz) element, degree, H, charge, aromaticity, valence, bond
type and ring membership agree on every row, hybridisation on 99.79 % and conjugation on 99.76 % (radicals and
pentavalent or aromatic P).
"""

from __future__ import annotations

import numba
import numpy as np
from numba import njit, prange

from casmi.chem import ELEMENTS

# Per element (ELEMENTS order): RDKit's default valence, outer-shell electrons, atomic number.
_DEFAULT_VALENCE = {"C": 4, "H": 1, "N": 3, "O": 2, "P": 3, "S": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1, "Si": 4, "B": 3,
                    "Se": 2, "Na": 1, "K": 1, "As": 3}
_OUTER = {"C": 4, "H": 1, "N": 5, "O": 6, "P": 5, "S": 6, "F": 7, "Cl": 7, "Br": 7, "I": 7, "Si": 4, "B": 3, "Se": 6,
          "Na": 1, "K": 1, "As": 5}
_ATOMIC_NUMBER = {"C": 6, "H": 1, "N": 7, "O": 8, "P": 15, "S": 16, "F": 9, "Cl": 17, "Br": 35, "I": 53, "Si": 14,
                  "B": 5, "Se": 34, "Na": 11, "K": 19, "As": 33}
DEFAULT_VALENCE = np.array([_DEFAULT_VALENCE[e] for e in ELEMENTS], np.int64)
OUTER = np.array([_OUTER[e] for e in ELEMENTS], np.int64)
ATOMIC_NUMBER = np.array([_ATOMIC_NUMBER[e] for e in ELEMENTS], np.int64)
# Allowed valences by outer-shell electrons (RDKit's periodic table); a charged atom takes those of the element it is
# isoelectronic with (N+ like C: 4; O+ like N: 3; C- like N: 3; B- like C: 4).
_VALENCES_BY_OUTER = {1: (1,), 3: (3,), 4: (4,), 5: (3, 5), 6: (2, 4, 6), 7: (1,)}
MAX_VALENCES = 3
VALENCES = np.full((9, MAX_VALENCES), -1, np.int64)  # by outer electrons 0..8
for _n, _v in _VALENCES_BY_OUTER.items():
    VALENCES[_n, : len(_v)] = _v
VALENCES[2, 0] = 2
VALENCES[8, 0] = 0

N_ATOM = 9
N_BOND = 3
MAX_RING_WORDS = 4  # ring bonds per molecule up to 256 (bitsets of 64-bit words)
MAX_CYCLES = 4096  # relevant cycles kept per molecule; past this `features` reports overflow


@njit(cache=True)
def _bridges(n: int, off: np.ndarray, nbr: np.ndarray, eid: np.ndarray, m: int) -> np.ndarray:
    """Whether each bond is a bridge (iterative Tarjan lowlink)."""
    bridge = np.zeros(m, np.bool_)
    disc = np.full(n, -1, np.int64)
    low = np.zeros(n, np.int64)
    parent_edge = np.full(n, -1, np.int64)
    it = np.zeros(n, np.int64)
    stack = np.empty(n, np.int64)
    t = 0
    for s in range(n):
        if disc[s] >= 0:
            continue
        top = 0
        stack[0] = s
        disc[s] = low[s] = t
        t += 1
        it[s] = off[s]
        while top >= 0:
            v = stack[top]
            if it[v] < off[v + 1]:
                k = it[v]
                it[v] += 1
                w, e = nbr[k], eid[k]
                if e == parent_edge[v]:
                    continue
                if disc[w] < 0:
                    disc[w] = low[w] = t
                    t += 1
                    parent_edge[w] = e
                    it[w] = off[w]
                    top += 1
                    stack[top] = w
                else:
                    low[v] = min(low[v], disc[w])
            else:
                top -= 1
                if top >= 0:
                    u = stack[top]
                    low[u] = min(low[u], low[v])
                    if low[v] > disc[u]:
                        bridge[parent_edge[v]] = True
    return bridge


@njit(cache=True)
def _csr(n: int, bi: np.ndarray, bj: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CSR adjacency over the bonds `keep` marks: (off, neighbour, bond index)."""
    off = np.zeros(n + 1, np.int64)
    for e in range(len(bi)):
        if keep[e]:
            off[bi[e] + 1] += 1
            off[bj[e] + 1] += 1
    off = np.cumsum(off)
    at = off[:-1].copy()
    nbr = np.empty(off[-1], np.int64)
    eid = np.empty(off[-1], np.int64)
    for e in range(len(bi)):
        if keep[e]:
            a, b = bi[e], bj[e]
            nbr[at[a]], eid[at[a]] = b, e
            at[a] += 1
            nbr[at[b]], eid[at[b]] = a, e
            at[b] += 1
    return off, nbr, eid


@njit(cache=True)
def _relevant_cycles(n: int, bi: np.ndarray, bj: np.ndarray, ring: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Relevant cycles of the ring bonds as bond bitsets over ring-bond places, with their lengths, and whether
    more than `MAX_CYCLES` (or more ring bonds than the bitsets hold) were found."""
    m = len(bi)
    place = np.full(m, -1, np.int64)
    r = 0
    for e in range(m):
        if ring[e]:
            place[e] = r
            r += 1
    if r == 0:
        return np.zeros((0, MAX_RING_WORDS), np.uint64), np.zeros(0, np.int64), False
    if r > 64 * MAX_RING_WORDS:
        return np.zeros((0, MAX_RING_WORDS), np.uint64), np.zeros(0, np.int64), True
    off, nbr, eid = _csr(n, bi, bj, ring)
    # Horton candidates: for each root and ring bond (x, y) off the root's BFS tree, P(root, x) + (x, y) + P(y, root)
    # when the two paths meet only at the root.
    cap = n * r + 1
    cand = np.zeros((cap, MAX_RING_WORDS), np.uint64)
    length = np.zeros(cap, np.int64)
    nc = 0
    dist = np.empty(n, np.int64)
    pedge = np.empty(n, np.int64)
    pnode = np.empty(n, np.int64)
    queue = np.empty(n, np.int64)
    mark = np.zeros(n, np.int64)
    stamp = 0
    for root in range(n):
        if off[root] == off[root + 1]:
            continue
        dist[:] = -1
        dist[root] = 0
        pedge[root] = -1
        pnode[root] = -1
        head, tail = 0, 1
        queue[0] = root
        while head < tail:
            v = queue[head]
            head += 1
            for k in range(off[v], off[v + 1]):
                w = nbr[k]
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    pedge[w] = eid[k]
                    pnode[w] = v
                    queue[tail] = w
                    tail += 1
        for e in range(m):
            if not ring[e]:
                continue
            x, y = bi[e], bj[e]
            if dist[x] < 0 or dist[y] < 0 or pedge[x] == e or pedge[y] == e:
                continue
            stamp += 1
            v = x
            while v != root:
                mark[v] = stamp
                v = pnode[v]
            ok = True
            v = y
            while v != root:
                if mark[v] == stamp:
                    ok = False
                    break
                v = pnode[v]
            if not ok:
                continue
            bits = cand[nc]
            bits[place[e] >> 6] |= np.uint64(1) << np.uint64(place[e] & 63)
            for start in (x, y):
                v = start
                while v != root:
                    p = place[pedge[v]]
                    bits[p >> 6] |= np.uint64(1) << np.uint64(p & 63)
                    v = pnode[v]
            length[nc] = dist[x] + dist[y] + 1
            nc += 1
    order = np.argsort(length[:nc], kind="mergesort")
    basis = np.zeros((r, MAX_RING_WORDS), np.uint64)
    pivot = np.zeros(r, np.int64)
    nb = 0
    out = np.zeros((MAX_CYCLES, MAX_RING_WORDS), np.uint64)
    out_len = np.zeros(MAX_CYCLES, np.int64)
    no = 0
    shorter = 0  # basis vectors of length below the current group's (a prefix of the basis)
    current = -1
    v = np.zeros(MAX_RING_WORDS, np.uint64)
    for idx in order:
        if length[idx] != current:
            current = length[idx]
            shorter = nb
        v[:] = cand[idx]
        for b in range(shorter):  # relevant: not a sum of strictly shorter cycles
            if (v[pivot[b] >> 6] >> np.uint64(pivot[b] & 63)) & np.uint64(1):
                v ^= basis[b]
        if not v.any():
            continue
        dup = False
        for k in range(no):
            if out_len[k] == current and (out[k] == cand[idx]).all():
                dup = True
                break
        if dup:
            continue
        if no == MAX_CYCLES:
            return out[:no], out_len[:no], True
        out[no] = cand[idx]
        out_len[no] = current
        no += 1
        for b in range(shorter, nb):  # and into the basis if independent of every cycle kept so far
            if (v[pivot[b] >> 6] >> np.uint64(pivot[b] & 63)) & np.uint64(1):
                v ^= basis[b]
        if v.any():
            for w in range(MAX_RING_WORDS):
                if v[w]:
                    word = v[w]
                    bit = 0
                    while not (word >> np.uint64(bit)) & np.uint64(1):
                        bit += 1
                    pivot[nb] = 64 * w + bit
                    break
            basis[nb] = v
            nb += 1
    return out[:no], out_len[:no], False


@njit(cache=True)
def _least_valence(outer: int, charge: int, at_least: int) -> int:
    """The least valence the element (by outer electrons) allows at this charge that is at least `at_least`; -1 if
    none."""
    shifted = outer - charge  # the isoelectronic element: N+ ~ C, O+ ~ N, C- ~ N, B- ~ C
    if shifted < 0 or shifted > 8:
        return -1
    for k in range(MAX_VALENCES):
        val = VALENCES[shifted, k]
        if val >= at_least:
            return val
    return -1


@njit(cache=True)
def _conj_cand(a: int, element, total_degree, degree, charge, explicit_unsat) -> bool:
    """RDKit's `isAtomConjugCand` (2026.03): never a halogen; else an early element or not a group 15/16 one (or a
    group 16 one of degree < 2), with electrons to give to a π system (`countAtomElec` > 0)."""
    el = element[a]
    nouter = OUTER[el]
    if nouter == 7:
        return False
    if not (ATOMIC_NUMBER[el] <= 10 or (nouter != 5 and nouter != 6) or (nouter == 6 and degree[a] < 2)):
        return False
    deg = total_degree[a]
    if deg > 3:
        return False
    dv = DEFAULT_VALENCE[el]
    nlp = max(nouter - dv - charge[a], 0)
    res = (dv - deg) + nlp
    if res > 1 and explicit_unsat[a] > 1:
        res = 1
    return res > 0


@njit(cache=True)
def features(element: np.ndarray, hs: np.ndarray, charge: np.ndarray, bi: np.ndarray, bj: np.ndarray,
             btype: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(atom features (n, 9) int8, bond features (m, 3) int8 in the given bond order, flags) of one drawn graph.
    flags: 1 = ring perception overflowed (`MAX_CYCLES`), 2 = an atom's valence fits none its element allows."""
    n, m = len(element), len(bi)
    flags = 0
    off, nbr, eid = _csr(n, bi, bj, np.ones(m, np.bool_))
    bridge = _bridges(n, off, nbr, eid, m)
    ring = ~bridge
    cycles, lengths, over = _relevant_cycles(n, bi, bj, ring)
    if over:
        flags |= 1
    place = np.full(m, -1, np.int64)
    r = 0
    for e in range(m):
        if ring[e]:
            place[e] = r
            r += 1
    n_rings = np.zeros(n, np.int64)
    min_ring = np.zeros(n, np.int64)
    seen = np.zeros(n, np.int64)
    for c in range(len(cycles)):
        for e in range(m):
            p = place[e]
            if p >= 0 and (cycles[c, p >> 6] >> np.uint64(p & 63)) & np.uint64(1):
                for a in (bi[e], bj[e]):
                    if seen[a] != c + 1:
                        seen[a] = c + 1
                        n_rings[a] += 1
                        if min_ring[a] == 0 or lengths[c] < min_ring[a]:
                            min_ring[a] = lengths[c]
    degree = np.zeros(n, np.int64)
    aromatic = np.zeros(n, np.bool_)
    sigma = np.zeros(n, np.int64)  # bond orders with an aromatic bond counted 1
    for e in range(m):
        for a in (bi[e], bj[e]):
            degree[a] += 1
            if btype[e] == 4:
                aromatic[a] = True
                sigma[a] += 1
            else:
                sigma[a] += btype[e]
    valence = np.zeros(n, np.int64)
    total_degree = np.zeros(n, np.int64)
    explicit_unsat = np.zeros(n, np.int64)
    for a in range(n):
        base = sigma[a] + hs[a]
        val = base
        if aromatic[a]:
            least = _least_valence(OUTER[element[a]], charge[a], base)
            if least < 0:
                flags |= 2
            elif least > base:
                val = base + 1
        valence[a] = val
        total_degree[a] = degree[a] + hs[a]
        explicit_unsat[a] = val - hs[a] - degree[a]
    conj = np.zeros(m, np.bool_)
    for e in range(m):
        conj[e] = btype[e] == 4
    for a in range(n):  # markConjAtomBonds
        if not _conj_cand(a, element, total_degree, degree, charge, explicit_unsat):
            continue
        if total_degree[a] < 2 or total_degree[a] > 3:
            continue
        for k1 in range(off[a], off[a + 1]):
            e1 = eid[k1]
            if btype[e1] == 1:  # valence contribution below 1.5
                continue
            for k2 in range(off[a], off[a + 1]):
                e2 = eid[k2]
                if e2 == e1:
                    continue
                b = nbr[k2]
                if total_degree[b] > 3:
                    continue
                if _conj_cand(b, element, total_degree, degree, charge, explicit_unsat):
                    conj[e1] = True
                    conj[e2] = True
    atoms = np.zeros((n, N_ATOM), np.int8)
    for a in range(n):
        el = element[a]
        has_conj = False
        for k in range(off[a], off[a + 1]):
            if conj[eid[k]]:
                has_conj = True
        if ATOMIC_NUMBER[el] <= 1:
            hyb = 0
        else:
            free = OUTER[el] - (valence[a] + charge[a])
            norbs = total_degree[a] + int(free / 2)  # C++ division truncates
            if norbs == 2:
                hyb = 1
            elif norbs == 3:
                hyb = 2
            elif norbs == 4:
                hyb = 2 if (total_degree[a] <= 3 and has_conj) else 3
            elif norbs == 5 or norbs == 6:
                hyb = 4
            else:
                hyb = 0
        atoms[a, 0] = el
        atoms[a, 1] = min(degree[a], 6)
        atoms[a, 2] = min(hs[a], 4)
        atoms[a, 3] = max(-2, min(2, charge[a])) + 2
        atoms[a, 4] = aromatic[a]
        atoms[a, 5] = min(n_rings[a], 3)
        atoms[a, 6] = min(min_ring[a], 9)
        atoms[a, 7] = hyb
        atoms[a, 8] = min(valence[a], 6)
    bonds = np.zeros((m, N_BOND), np.int8)
    for e in range(m):
        bonds[e, 0] = btype[e]
        bonds[e, 1] = conj[e]
        bonds[e, 2] = ring[e]
    return atoms, bonds, flags


CHUNK = 64  # rows a thread takes at a time in a batch


@njit(cache=True, parallel=True)
def _batch_features(atom: np.ndarray, atom_off: np.ndarray, bond: np.ndarray, bond_off: np.ndarray,
                    rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The kernel of `batch_features`."""
    k = len(rows)
    na = np.empty(k + 1, np.int64)
    nb = np.empty(k + 1, np.int64)
    na[0] = nb[0] = 0
    for t in range(k):
        r = rows[t]
        na[t + 1] = na[t] + atom_off[r + 1] - atom_off[r]
        nb[t + 1] = nb[t] + bond_off[r + 1] - bond_off[r]
    out_a = np.zeros((na[k], N_ATOM), np.int8)
    out_b = np.zeros((nb[k], N_BOND), np.int8)
    flags = np.zeros(k, np.int64)
    for t in prange(k):
        r = rows[t]
        a = atom[atom_off[r]:atom_off[r + 1]].astype(np.int64)
        b = bond[bond_off[r]:bond_off[r + 1]].astype(np.int64)
        fa, fb, fl = features(a[:, 0], a[:, 1], a[:, 2], b[:, 0], b[:, 1], b[:, 2])
        out_a[na[t]:na[t + 1]] = fa
        out_b[nb[t]:nb[t + 1]] = fb
        flags[t] = fl
    return out_a, na, out_b, nb, flags


def batch_features(atom: np.ndarray, atom_off: np.ndarray, bond: np.ndarray, bond_off: np.ndarray,
                   rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`features` of drawn-graph CSR rows `rows` (atom (A, 3): element, H, charge; bond (B, 3): i, j, type, as
    `casmi.e2s.graphs` stores them): (atom features, their row offsets, bond features, their offsets, flags)."""
    with numba.parallel_chunksize(CHUNK):  # rows of a batch differ in cost a hundredfold: handed out dynamically
        return _batch_features(atom, atom_off, bond, bond_off, rows)
