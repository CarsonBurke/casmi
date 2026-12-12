"""Drawn graphs and inverse fingerprints of parsed molecules, read from RDKit's own serialisation in numba.

`casmi.structure.graph.drawn_graph` and `casmi.inverse.fingerprint.fingerprint_mol` read a molecule through RDKit's
Python API, a call an atom or bond: ~.12 and ~.20 ms a structure of a worker's time. `records` reads the same facts
from `Mol.ToBinary()` (the molecule as RDKit holds it: its atoms with their computed valences and hybridisation,
its bonds, the rings its parse found) and computes both records of a chunk of molecules in one numba call, equal to
those functions' byte for byte:
  - the drawn graph (`drawn_graph`'s nine atom and three bond features, in RDKit's atom and bond order);
  - the count fingerprint (`fingerprint_mol`): RDKit's Morgan (radius 3, 4096 bits), atom-pair (2048) and
    topological-torsion (1024) generators at their defaults. Their atom invariants, their 32-bit boost
    `hash_combine` hashing and their environment rules (Morgan's dedup of equal bond neighbourhoods, atom pairs at
    topological distance 1-30, torsions over the 4-atom paths of non-hydrogen atoms, 3-rings closed included) are
    RDKit 2026.03's, read from its sources (MorganGenerator.cpp, AtomPairGenerator.cpp,
    TopologicalTorsionGenerator.cpp, FingerprintUtil.cpp, Subgraphs.cpp).
What the reader does not cover, it hands back (`status` FALLBACK) and `records` makes with those functions instead:
another pickle version (any RDKit but the 2026.03 format, 16.3), query, mapped, dummy-labelled or monomer atoms,
isotopes, atomic number 0, bond types other than single, double, triple and aromatic, bonds with query or end-point
data, a molecule without ring info, and an atom RDKit would reject (explicit valence below its bonds). The gate
(data/tmp/gen_20261122/fastfeat/gate) and `tests/core/test_pickled.py` hold it equal on real structures.

Torch-free, like every module a record worker imports.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import rdkit
from numba import njit
from rdkit import Chem

from casmi.chem import ELEMENTS
from casmi.inverse.fingerprint import EMPTY as EMPTY_FP
from casmi.inverse.fingerprint import FP_MORGAN, FP_MORGAN_RADIUS, FP_PAIR, FP_TORSION, fingerprint_mol
from casmi.molstore import _HYB, N_ATOM_FEAT, N_BOND_FEAT
from casmi.structure.graph import _BOND, EMPTY, MAX_ATOMS, drawn_graph

OK, FALLBACK = 0, 1  # a record's status: read from the pickle; to be made by RDKit's API
# The RDKit whose pickle format, invariants and hashing this reader repeats (gated on it): under any other, every
# record is made by RDKit's API, until the gate is rerun and these are moved
RDKIT_VERSION = "2026.03.3"
PICKLE_VERSION = (16, 3)  # MolPickler's major and minor version, the format this reader is written against

# Tables by RDKit's enum values, as literals so that numba's cache key (the source of this module and the casmi
# modules it imports, `casmi.numba_cache`) covers them; `_check_tables` holds them to RDKit's and the Python
# features' own tables at import
ATOMIC_NUMBERS = (6, 1, 7, 8, 15, 16, 9, 17, 35, 53, 14, 5, 34, 11, 19, 33)  # of `casmi.chem.ELEMENTS`
ELEMENT_OF = np.full(256, -1, np.int8)  # atomic number -> `casmi.chem.ELEMENTS` index
ELEMENT_OF[list(ATOMIC_NUMBERS)] = np.arange(len(ATOMIC_NUMBERS))
SP3 = 4  # Atom::HybridizationType::SP3
HYB_OF = np.zeros(16, np.int8)  # Atom::HybridizationType -> the drawn feature (`casmi.molstore._HYB`)
HYB_OF[[2, 3, 4, 6, 7]] = (1, 2, 3, 4, 4)  # SP, SP2, SP3, SP3D, SP3D2
BOND_OF = np.zeros(32, np.int8)  # Bond::BondType -> the drawn feature (`graph._BOND`); 0 where the reader falls back
BOND_OF[[1, 2, 3, 12]] = (1, 2, 3, 4)  # SINGLE, DOUBLE, TRIPLE, AROMATIC


def _check_tables() -> None:
    pt = Chem.GetPeriodicTable()
    assert tuple(pt.GetAtomicNumber(e) for e in ELEMENTS) == ATOMIC_NUMBERS, "ELEMENTS moved: update ATOMIC_NUMBERS"
    assert int(Chem.HybridizationType.SP3) == SP3
    hyb = np.zeros(16, np.int8)
    for h, v in _HYB.items():
        hyb[int(h)] = v
    assert (hyb == HYB_OF).all(), "_HYB moved: update HYB_OF"
    bond = np.zeros(32, np.int8)
    for t, v in _BOND.items():
        bond[int(t)] = v
    assert (bond == BOND_OF).all(), "graph._BOND moved: update BOND_OF"


_check_tables()
# AtomPairs::atomNumberTypes (FingerprintUtil.h): an element's type index, else the last (15)
AP_TYPE = np.full(256, 15, np.int64)
for _i, _z in enumerate((5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 51, 52, 53)):
    AP_TYPE[_z] = _i
FP_DIM = FP_MORGAN + FP_PAIR + FP_TORSION
CODE_LIMIT = (1 << 9) - 1  # (1 << codeSize) - 1: atom codes are taken modulo 511
MAX_DISTANCE = 30  # the atom-pair generator's maxDistance

# MolPickler::Tags
BEGINATOM, BEGINBOND = 1, 11
RING_TAGS = (20, 66, 67, 68)  # BEGINSSSR, BEGINSYMMSSSR, BEGINFASTFIND, BEGINFINDOTHERORUNKNOWN

M32 = np.uint64(0xFFFFFFFF)
GOLDEN = np.uint64(0x9E3779B9)
U2, U6, U32 = np.uint64(2), np.uint64(6), np.uint64(32)
ONE = np.uint64(1)


@njit(inline="always")
def _combine(seed, v):
    """gboost::hash_combine on 32-bit hashes (both < 2**32, as uint64)."""
    return (seed ^ ((v + GOLDEN + (seed << U6) + (seed >> U2)) & M32)) & M32


@njit(inline="always")
def _u32(v):
    """An int as the uint32 it is cast to (as uint64)."""
    return np.uint64(v & 0xFFFFFFFF)


@njit(inline="always")
def _i32(b, p):
    v = np.int64(b[p]) | (np.int64(b[p + 1]) << 8) | (np.int64(b[p + 2]) << 16) | (np.int64(b[p + 3]) << 24)
    return v - (np.int64(1) << 32) if v >= (np.int64(1) << 31) else v


@njit(inline="always")
def _index(b, p, wide):
    return (_i32(b, p), p + 4) if wide else (np.int64(b[p]), p + 1)


@njit(cache=True)
def _parse(b, p, q):
    """The atoms, bonds and ring counts of the pickle b[p:q], or ok False where the reader does not cover it."""
    z8 = np.zeros(0, np.int64)
    fail = (False, z8, z8, z8, z8, z8, z8, z8, z8, z8, z8, z8, z8, z8, z8, z8, z8, z8, z8, z8)
    if q - p < 30 or not (b[p] == 0xEF and b[p + 1] == 0xBE and b[p + 2] == 0xAD and b[p + 3] == 0xDE):
        return fail
    if _i32(b, p + 4) != 0 or _i32(b, p + 8) != PICKLE_VERSION[0] or _i32(b, p + 12) != PICKLE_VERSION[1]:
        return fail
    n, m = _i32(b, p + 20), _i32(b, p + 24)
    if n < 0 or m < 0 or b[p + 28] != 0x80 or b[p + 29] != BEGINATOM:
        return fail
    wide = n > 255
    anum = np.zeros(n, np.int64)
    arom = np.zeros(n, np.int64)
    noimp = np.zeros(n, np.int64)
    charge = np.zeros(n, np.int64)
    hyb = np.full(n, SP3, np.int64)
    nexh = np.zeros(n, np.int64)
    expv = np.zeros(n, np.int64)
    impv = np.zeros(n, np.int64)
    p += 30
    for a in range(n):
        if p + 6 > q:
            return fail
        anum[a] = b[p]
        flags = b[p + 1]
        if flags & 0x1E or anum[a] == 0:  # query, map number, dummy label, monomer info; a dummy atom
            return fail
        arom[a] = (flags >> 6) & 1
        noimp[a] = (flags >> 5) & 1
        prop = _i32(b, p + 2)
        if prop & ~0xFE:  # an isotope (bit 8), a mass delta (bit 0) or a field this reader does not know
            return fail
        p += 6
        fields = 0
        for bit in range(1, 8):
            fields += (prop >> bit) & 1
        if p + fields > q:
            return fail
        if prop & 2:
            charge[a] = np.int64(b[p]) - 256 if b[p] >= 128 else np.int64(b[p])
            p += 1
        if prop & 4:  # chiral tag: no feature reads it
            p += 1
        if prop & 8:
            hyb[a] = b[p]
            p += 1
        if prop & 16:
            nexh[a] = b[p]
            p += 1
        if prop & 32:
            expv[a] = b[p]
            p += 1
        if prop & 64:
            impv[a] = b[p]
            p += 1
        if prop & 128:  # radical electrons: no feature reads them
            p += 1
    if p >= q or b[p] != BEGINBOND:
        return fail
    p += 1
    bu = np.zeros(m, np.int64)
    bv = np.zeros(m, np.int64)
    btype = np.ones(m, np.int64)
    bconj = np.zeros(m, np.int64)
    width = 4 if wide else 1
    for e in range(m):
        if p + 2 * width + 1 > q:
            return fail
        bu[e], p = _index(b, p, wide)
        bv[e], p = _index(b, p, wide)
        flags = b[p]
        p += 1
        if flags & 0x11:  # query, end points
            return fail
        bconj[e] = (flags >> 5) & 1
        if p + ((flags >> 3) & 1) + ((flags >> 2) & 1) + 2 * ((flags >> 1) & 1) > q:
            return fail
        if flags & 8:
            btype[e] = b[p]
            p += 1
        if flags & 4:  # direction
            p += 1
        if flags & 2:  # stereo, then its atoms
            p += 2 + np.int64(b[p + 1]) * width
            if p > q:
                return fail
        t = btype[e]
        if not (t == 1 or t == 2 or t == 3 or t == 12):
            return fail
        if not (0 <= bu[e] < n and 0 <= bv[e] < n):
            return fail
    if p + 5 > q:
        return fail
    tag = b[p]
    if not (tag == RING_TAGS[0] or tag == RING_TAGS[1] or tag == RING_TAGS[2] or tag == RING_TAGS[3]):
        return fail
    nrings = _i32(b, p + 1)
    p += 5
    # adjacency, to find a ring's bonds
    deg = np.zeros(n, np.int64)
    for e in range(m):
        deg[bu[e]] += 1
        deg[bv[e]] += 1
    nb_off = np.zeros(n + 1, np.int64)
    for a in range(n):
        nb_off[a + 1] = nb_off[a] + deg[a]
    nb_atom = np.zeros(2 * m, np.int64)
    nb_bond = np.zeros(2 * m, np.int64)
    fill = nb_off[:n].copy()
    for e in range(m):
        nb_atom[fill[bu[e]]], nb_bond[fill[bu[e]]] = bv[e], e
        fill[bu[e]] += 1
        nb_atom[fill[bv[e]]], nb_bond[fill[bv[e]]] = bu[e], e
        fill[bv[e]] += 1
    nring = np.zeros(n, np.int64)
    minring = np.zeros(n, np.int64)
    bring = np.zeros(m, np.int64)
    ring = np.zeros(n, np.int64)
    for _ in range(nrings):
        if p + width > q:
            return fail
        size, p = _index(b, p, wide)
        if size < 1 or size > n or p + size * width > q:
            return fail
        for j in range(size):
            ring[j], p = _index(b, p, wide)
            if not 0 <= ring[j] < n:
                return fail
        for j in range(size):
            x, y = ring[j], ring[(j + 1) % size]
            nring[x] += 1
            if minring[x] == 0 or size < minring[x]:
                minring[x] = size
            found = -1
            for k in range(nb_off[x], nb_off[x + 1]):
                if nb_atom[k] == y:
                    found = nb_bond[k]
            if found < 0:
                return fail
            bring[found] += 1
    return (True, anum, arom, noimp, charge, hyb, nexh, expv, impv, bu, bv, btype, bconj, nring, minring, bring, deg,
            nb_off, nb_atom, nb_bond)


@njit(inline="always")
def _add(counts, touched, nt, bit):
    if counts[bit] == 0:
        touched[nt] = bit
        nt += 1
    counts[bit] += 1
    return nt


@njit(cache=True)
def _set_hash(words):
    h = np.uint64(0xCBF29CE484222325)
    for w in words:
        h = (h ^ w) * np.uint64(0x100000001B3)
    return h ^ (h >> U32)


@njit(cache=True)
def _morgan(n, m, anum, charge, toths, deg, nring, nb_off, nb_atom, nb_bond, btype, counts, touched, nt):
    """MorganEnvGenerator at radius 3 with MorganAtomInvGenerator's connectivity invariants and the bond types as
    bond invariants: every environment's bit (its code modulo 4096) counted into `counts`."""
    size = np.uint64(FP_MORGAN)
    cur = np.zeros(n, np.uint64)
    for a in range(n):
        hn = toths[a]  # getTotalNumHs(true): its hydrogens and its hydrogen neighbours
        for k in range(nb_off[a], nb_off[a + 1]):
            if anum[nb_atom[k]] == 1:
                hn += 1
        h = _combine(np.uint64(0), np.uint64(anum[a]))
        h = _combine(h, np.uint64(deg[a] + toths[a]))
        h = _combine(h, np.uint64(hn))
        h = _combine(h, _u32(charge[a]))
        h = _combine(h, np.uint64(0))  # the mass delta (no isotopes here)
        if nring[a]:
            h = _combine(h, ONE)
        cur[a] = h
        nt = _add(counts, touched, nt, np.int64(h % size))
    words = max(1, (m + 63) // 64)
    nbhd = np.zeros((n, words), np.uint64)
    round_nbhd = np.zeros((n, words), np.uint64)
    nxt = np.zeros(n, np.uint64)
    dead = np.zeros(n, np.bool_)
    cap = FP_MORGAN_RADIUS * n + 1
    seen = np.zeros((cap, words), np.uint64)
    seen_hash = np.zeros(cap, np.uint64)
    slots = 1
    while slots < 2 * cap:
        slots *= 2
    table = np.full(slots, -1, np.int64)
    nseen = 0
    keys = np.zeros(n, np.uint64)
    for layer in range(FP_MORGAN_RADIUS):
        nk = 0
        for a in range(n):
            if dead[a]:
                continue
            if deg[a] == 0:
                dead[a] = True
                continue
            pairs = np.zeros(deg[a], np.uint64)
            for j in range(deg[a]):
                o, e = nb_atom[nb_off[a] + j], nb_bond[nb_off[a] + j]
                round_nbhd[a, e >> 6] |= ONE << np.uint64(e & 63)
                for w in range(words):
                    round_nbhd[a, w] |= nbhd[o, w]
                pairs[j] = (np.uint64(btype[e]) << U32) | cur[o]
            pairs.sort()
            invar = _combine(np.uint64(layer), cur[a])
            for pr in pairs:
                invar = _combine(invar, _combine(_combine(np.uint64(0), pr >> U32), pr & M32))
            nxt[a] = invar
            keys[nk] = (invar << U32) | np.uint64(a)
            nk += 1
        order = np.sort(keys[:nk])
        for key in order:
            # the environments of a round in RDKit's order of (neighbourhood, code, atom): of those with one
            # neighbourhood, the least (code, atom) is counted and the rest die, as do all whose neighbourhood an
            # earlier round counted
            a = np.int64(key & M32)
            h = _set_hash(round_nbhd[a])
            s = np.int64(h & np.uint64(slots - 1))
            found = False
            while table[s] >= 0:
                i = table[s]
                if seen_hash[i] == h:
                    found = True
                    for w in range(words):
                        if seen[i, w] != round_nbhd[a, w]:
                            found = False
                    if found:
                        break
                s = (s + 1) & (slots - 1)
            if found:
                dead[a] = True
            else:
                seen[nseen] = round_nbhd[a]
                seen_hash[nseen] = h
                table[s] = nseen
                nseen += 1
                nt = _add(counts, touched, nt, np.int64((key >> U32) % size))
        cur, nxt = nxt, cur
        nxt[:] = 0
        nbhd[:] = round_nbhd
    return nt


@njit(inline="always")
def _atom_code(a, anum, arom, hyb, nexh, expv, deg):
    """AtomPairs::getAtomCode(atom, 0, false), or -1 where numPiElectrons would fail RDKit's invariant."""
    if arom[a]:
        npi = 1
    elif hyb[a] != SP3:
        npi = expv[a] - (nexh[a] + deg[a])  # every bond covered contributes valence
        if npi < 0:
            return -1
    else:
        npi = 0
    return (deg[a] % 7) | ((npi % 3) << 3) | (AP_TYPE[anum[a]] << 5)


@njit(cache=True)
def _pairs_torsions(n, m, anum, code, bu, bv, nb_off, nb_atom, counts, touched, nt):
    """The atom-pair (AtomPairEnvGenerator: pairs at topological distance 1-30) and torsion (the 4-atom paths of
    non-hydrogen atoms, simple or closing a 3-ring, codes less 2 for the torsion correction) environments' bits."""
    pair_size, tt_size = np.uint64(FP_PAIR), np.uint64(FP_TORSION)
    dist = np.full(n, -1, np.int64)
    queue = np.zeros(n, np.int64)
    for i in range(n):
        dist[:] = -1
        dist[i] = 0
        queue[0] = i
        head, tail = 0, 1
        while head < tail:
            x = queue[head]
            head += 1
            if dist[x] == MAX_DISTANCE:
                continue
            for k in range(nb_off[x], nb_off[x + 1]):
                y = nb_atom[k]
                if dist[y] < 0:
                    dist[y] = dist[x] + 1
                    queue[tail] = y
                    tail += 1
        ci = np.uint64(code[i] % CODE_LIMIT)
        for j in range(i + 1, n):
            if dist[j] >= 1:
                cj = np.uint64(code[j] % CODE_LIMIT)
                h = _combine(np.uint64(0), min(ci, cj))
                h = _combine(h, np.uint64(dist[j]))
                h = _combine(h, max(ci, cj))
                nt = _add(counts, touched, nt, FP_MORGAN + np.int64(h % pair_size))
    tcode = np.zeros(n, np.uint64)
    for a in range(n):
        tcode[a] = _u32(code[a] - 2) % np.uint64(CODE_LIMIT) + ONE
    path = np.zeros(4, np.uint64)
    for e in range(m):
        u, v = bu[e], bv[e]
        if anum[u] == 1 or anum[v] == 1:
            continue
        for ka in range(nb_off[u], nb_off[u + 1]):
            x = nb_atom[ka]
            if x == v or anum[x] == 1:
                continue
            for kd in range(nb_off[v], nb_off[v + 1]):
                y = nb_atom[kd]
                if y in (u, x) or anum[y] == 1:
                    continue
                path[0], path[1], path[2], path[3] = tcode[x], tcode[u] - ONE, tcode[v] - ONE, tcode[y]
                rev = path[0] > path[3] or (path[0] == path[3] and path[1] > path[2])
                h = np.uint64(0)
                for t in range(4):
                    h = _combine(h, path[3 - t] if rev else path[t])
                nt = _add(counts, touched, nt, FP_MORGAN + FP_PAIR + np.int64(h % tt_size))
    # Subgraphs::pathFinderHelper lets a path's last step close a ring, so every 3-ring is a path [a, b, c, a]
    # too; of its six atom orders (one bond set) the lexicographically first is kept: a < b < c
    for a in range(n):
        if anum[a] == 1:
            continue
        for kb in range(nb_off[a], nb_off[a + 1]):
            x = nb_atom[kb]
            if x <= a or anum[x] == 1:
                continue
            for kc in range(nb_off[x], nb_off[x + 1]):
                y = nb_atom[kc]
                if y <= x or anum[y] == 1:
                    continue
                closed = False
                for k in range(nb_off[y], nb_off[y + 1]):
                    if nb_atom[k] == a:
                        closed = True
                if not closed:
                    continue
                path[0], path[1], path[2], path[3] = tcode[a], tcode[x] - ONE, tcode[y] - ONE, tcode[a]
                rev = path[1] > path[2]
                h = np.uint64(0)
                for t in range(4):
                    h = _combine(h, path[3 - t] if rev else path[t])
                nt = _add(counts, touched, nt, FP_MORGAN + FP_PAIR + np.int64(h % tt_size))
    return nt


@njit(cache=True)
def _chunk(b, off, want_drawn, want_fp):
    """Each pickle's status, drawn graph (where `want_drawn[i]`) and fingerprint (where `want_fp`), as CSR
    columns; a record's entries are empty where it falls back."""
    k = len(off) - 1
    status = np.zeros(k, np.uint8)
    na = nb = nf = 0
    for i in range(k):
        if off[i + 1] - off[i] >= 30:
            n, m = max(_i32(b, off[i] + 20), 0), max(_i32(b, off[i] + 24), 0)
            if want_drawn[i] and n <= MAX_ATOMS:
                na += n
                nb += m
            nf += 0 if not want_fp else min(FP_MORGAN, (FP_MORGAN_RADIUS + 1) * n) + min(FP_PAIR, n * (n - 1) // 2) + FP_TORSION
    atoms = np.zeros((na, N_ATOM_FEAT), np.int8)
    ends = np.zeros((nb, 2), np.uint8)
    feats = np.zeros((nb, N_BOND_FEAT), np.int8)
    atom_off = np.zeros(k + 1, np.int64)
    bond_off = np.zeros(k + 1, np.int64)
    idx = np.zeros(nf, np.uint16)
    val = np.zeros(nf, np.uint8)
    fp_off = np.zeros(k + 1, np.int64)
    counts = np.zeros(FP_DIM, np.int64)
    touched = np.zeros(FP_DIM, np.int64)
    for i in range(k):
        atom_off[i + 1], bond_off[i + 1], fp_off[i + 1] = atom_off[i], bond_off[i], fp_off[i]
        (ok, anum, arom, noimp, charge, hyb, nexh, expv, impv, bu, bv, btype, bconj, nring, minring, bring, deg,
         nb_off, nb_atom, nb_bond) = _parse(b, off[i], off[i + 1])
        if not ok:
            status[i] = FALLBACK
            continue
        n, m = len(anum), len(bu)
        imp = np.where(noimp == 1, 0, impv)
        toths = nexh + imp
        code = np.zeros(n, np.int64)
        for a in range(n):
            code[a] = _atom_code(a, anum, arom, hyb, nexh, expv, deg)
            if code[a] < 0:
                status[i] = FALLBACK
        if status[i] == FALLBACK:
            continue
        if want_drawn[i] and 0 < n <= MAX_ATOMS:
            known = True
            for a in range(n):
                if ELEMENT_OF[anum[a]] < 0:
                    known = False
            if known:
                r = atom_off[i]
                for a in range(n):
                    atoms[r + a, 0] = ELEMENT_OF[anum[a]]
                    atoms[r + a, 1] = min(deg[a], 6)
                    atoms[r + a, 2] = toths[a]
                    atoms[r + a, 3] = charge[a]
                    atoms[r + a, 4] = arom[a]
                    atoms[r + a, 5] = min(nring[a], 3)
                    atoms[r + a, 6] = min(minring[a], 9)
                    atoms[r + a, 7] = HYB_OF[hyb[a]]
                    atoms[r + a, 8] = min(expv[a] + imp[a], 6)
                s = bond_off[i]
                for e in range(m):
                    ends[s + e, 0], ends[s + e, 1] = bu[e], bv[e]
                    feats[s + e, 0], feats[s + e, 1], feats[s + e, 2] = BOND_OF[btype[e]], bconj[e], min(bring[e], 1)
                atom_off[i + 1] += n
                bond_off[i + 1] += m
        if want_fp:
            nt = _morgan(n, m, anum, charge, toths, deg, nring, nb_off, nb_atom, nb_bond, btype, counts, touched, 0)
            nt = _pairs_torsions(n, m, anum, code, bu, bv, nb_off, nb_atom, counts, touched, nt)
            bits = np.sort(touched[:nt])
            f = fp_off[i]
            for j in range(nt):
                idx[f + j] = bits[j]
                val[f + j] = min(counts[bits[j]], 255)
                counts[bits[j]] = 0
            fp_off[i + 1] += nt
    return (status, atoms[:atom_off[k]], ends[:bond_off[k]], feats[:bond_off[k]], atom_off, bond_off,
            idx[:fp_off[k]], val[:fp_off[k]], fp_off)


def records(mols: Sequence[Chem.Mol | None], drawn: bool | Sequence[bool] = True,
            fp: bool = True) -> tuple[list | None, list | None]:
    """(`drawn_graph` of each molecule, `fingerprint_mol` of each), each a list in `mols`' order: the graphs where
    `drawn` (True, or per molecule; None where not asked, no list where none is), the fingerprints where `fp` (else
    no list). A molecule the pickle reader does not cover, or every one under another RDKit than `RDKIT_VERSION`,
    is made by those functions."""
    want = np.broadcast_to(np.asarray(drawn, np.bool_), (len(mols),))
    if rdkit.__version__ == RDKIT_VERSION:
        bins = [b"" if m is None else m.ToBinary() for m in mols]
        off = np.zeros(len(bins) + 1, np.int64)
        np.cumsum([len(x) for x in bins], out=off[1:])
        buf = np.frombuffer(b"".join(bins), np.uint8) if off[-1] else np.zeros(1, np.uint8)
        status, atoms, ends, feats, atom_off, bond_off, idx, val, fp_off = _chunk(buf, off, want.view(np.uint8), fp)
        fallback = status.tolist()
    else:
        fallback = [FALLBACK] * len(mols)
    graphs = fps = None
    if want.any():
        graphs = []
        for i, mol in enumerate(mols):
            if not want[i]:
                graphs.append(None)
            elif mol is None:
                graphs.append(EMPTY)
            elif fallback[i]:
                graphs.append(drawn_graph(mol))
            elif atom_off[i + 1] > atom_off[i]:
                a, b = slice(atom_off[i], atom_off[i + 1]), slice(bond_off[i], bond_off[i + 1])
                graphs.append((atoms[a], ends[b], feats[b]))
            else:
                graphs.append(EMPTY)
    if fp:
        fps = []
        for i, mol in enumerate(mols):
            if mol is None:
                fps.append(EMPTY_FP)
            elif fallback[i]:
                fps.append(fingerprint_mol(mol))
            else:
                f = slice(fp_off[i], fp_off[i + 1])
                fps.append((idx[f], val[f]))
    return graphs, fps
