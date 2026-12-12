from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from rdkit import Chem

from casmi.core.chem import ELEMENT_INDEX, ELEMENTS

H = -1
MAX_ORDER = 3


@dataclass(frozen=True)
class Graph:
    element: np.ndarray
    hs: np.ndarray
    bonds: np.ndarray

    def __len__(self) -> int:
        return len(self.element)


def from_smiles(smiles: str) -> Graph | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    Chem.Kekulize(mol, clearAromaticFlags=True)
    n = mol.GetNumAtoms()
    element = np.zeros(n, np.int8)
    hs = np.zeros(n, np.int8)
    for a in mol.GetAtoms():
        if a.GetFormalCharge() or a.GetNumRadicalElectrons() or a.GetIsotope() or a.GetSymbol() not in ELEMENT_INDEX:
            return None
        element[a.GetIdx()] = ELEMENT_INDEX[a.GetSymbol()]
        hs[a.GetIdx()] = a.GetTotalNumHs()
    bonds = np.zeros((n, n), np.int8)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bonds[i, j] = bonds[j, i] = int(b.GetBondTypeAsDouble())
    return Graph(element, hs, bonds)


_ORDER = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}


def to_smiles(g: Graph) -> str | None:
    rw = Chem.RWMol()
    for e, h in zip(g.element.tolist(), g.hs.tolist(), strict=True):
        a = Chem.Atom(ELEMENTS[e])
        a.SetNumExplicitHs(h)
        a.SetNoImplicit(True)
        rw.AddAtom(a)
    n = len(g)
    for i in range(n):
        for j in range(i + 1, n):
            if g.bonds[i, j]:
                rw.AddBond(i, j, _ORDER[int(g.bonds[i, j])])
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
        return None
    return Chem.MolToSmiles(m)


@njit(cache=True)
def units(bonds: np.ndarray, hs: np.ndarray) -> np.ndarray:
    n = len(hs)
    count = 0
    for i in range(n):
        if hs[i] > 0:
            count += 1
        for j in range(i + 1, n):
            if bonds[i, j] > 0:
                count += 1
    out = np.empty((count, 2), np.int32)
    k = 0
    for i in range(n):
        if hs[i] > 0:
            out[k, 0] = i
            out[k, 1] = H
            k += 1
        for j in range(i + 1, n):
            if bonds[i, j] > 0:
                out[k, 0] = i
                out[k, 1] = j
                k += 1
    return out


@njit(cache=True)
def _connected(bonds: np.ndarray) -> bool:
    n = bonds.shape[0]
    seen = np.zeros(n, np.bool_)
    stack = np.empty(n, np.int32)
    stack[0] = 0
    seen[0] = True
    top, count = 1, 1
    while top:
        top -= 1
        i = stack[top]
        for j in range(n):
            if bonds[i, j] > 0 and not seen[j]:
                seen[j] = True
                stack[top] = j
                top += 1
                count += 1
    return count == n


@njit(cache=True)
def _apply(bonds, hs, a, b, c, d, out_bonds, out_hs) -> bool:
    out_bonds[:] = bonds
    out_hs[:] = hs
    if b == H:
        out_hs[a] -= 1
    else:
        out_bonds[a, b] -= 1
        out_bonds[b, a] -= 1
    if d == H:
        out_hs[c] -= 1
    else:
        out_bonds[c, d] -= 1
        out_bonds[d, c] -= 1
    if a == c:
        return False
    out_bonds[a, c] += 1
    out_bonds[c, a] += 1
    if out_bonds[a, c] > MAX_ORDER:
        return False
    if b == H and d == H:
        return False
    if b == H:
        out_hs[d] += 1
    elif d == H:
        out_hs[b] += 1
    else:
        if b == d:
            return False
        out_bonds[b, d] += 1
        out_bonds[d, b] += 1
        if out_bonds[b, d] > MAX_ORDER:
            return False
    return _connected(out_bonds)


@njit(cache=True)
def switches(bonds: np.ndarray, hs: np.ndarray, us: np.ndarray) -> np.ndarray:
    m = len(us)
    n = len(hs)
    out = np.empty((max(2 * m * m, 1), 7), np.int32)
    tb = np.empty((n, n), np.int8)
    th = np.empty(n, np.int8)
    k = 0
    for p in range(m):
        a, b = us[p, 0], us[p, 1]
        for q in range(p + 1, m):
            c, d = us[q, 0], us[q, 1]
            if c in (a, b) or (d != H and d in (a, b)) or (b == H and d == H):
                continue
            for o in range(2):
                if o == 0:
                    A, B, C, D = a, b, c, d
                elif b != H:
                    A, B, C, D = b, a, c, d
                else:
                    A, B, C, D = a, b, d, c
                if _apply(bonds, hs, A, B, C, D, tb, th):
                    out[k, 0] = p
                    out[k, 1] = q
                    out[k, 2] = o
                    out[k, 3] = A
                    out[k, 4] = B
                    out[k, 5] = C
                    out[k, 6] = D
                    k += 1
    return out[:k]


@njit(cache=True)
def apply_switch(bonds, hs, a, b, c, d):
    tb = np.empty_like(bonds)
    th = np.empty_like(hs)
    ok = _apply(bonds, hs, a, b, c, d, tb, th)
    return ok, tb, th


MAX_DEGREE = 8


@njit(cache=True)
def _adjacency(bonds: np.ndarray, nbr: np.ndarray, deg: np.ndarray) -> None:
    n = bonds.shape[0]
    for i in range(n):
        deg[i] = 0
    for i in range(n):
        for j in range(i + 1, n):
            if bonds[i, j] > 0:
                nbr[i, deg[i]] = j
                deg[i] += 1
                nbr[j, deg[j]] = i
                deg[j] += 1


@njit(cache=True)
def _atom_labels(element: np.ndarray, hs: np.ndarray, deg: np.ndarray, lab: np.ndarray) -> None:
    for i in range(len(element)):
        x = np.uint64(element[i] + 1) * np.uint64(0x9E3779B97F4A7C15)
        x ^= np.uint64(hs[i] + 7) * np.uint64(0xBF58476D1CE4E5B9)
        x ^= np.uint64(deg[i] + 13) * np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
        lab[i] = x


@njit(cache=True)
def _refine(lab: np.ndarray, nbr: np.ndarray, deg: np.ndarray, out: np.ndarray) -> None:
    for i in range(len(lab)):
        acc = np.uint64(0)
        for k in range(deg[i]):
            x = lab[nbr[i, k]] * np.uint64(0x94D049BB133111EB)
            x ^= x >> np.uint64(31)
            acc += x * np.uint64(0xD6E8FEB86659FD93)
        y = lab[i] * np.uint64(0x9E3779B97F4A7C15) ^ acc
        y ^= y >> np.uint64(29)
        out[i] = y


@njit(cache=True)
def _wl_hash(element, hs, nbr, deg, lab, new, rounds: int) -> np.uint64:
    n = len(element)
    _atom_labels(element, hs, deg, lab)
    for _ in range(rounds):
        _refine(lab, nbr, deg, new)
        lab[:n] = new[:n]
    h = np.uint64(n) * np.uint64(0x9E3779B97F4A7C15)
    for i in range(n):
        x = lab[i] * np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        h += x * np.uint64(0x94D049BB133111EB)
    return h


@njit(cache=True)
def _fingerprint(element, hs, nbr, deg, lab, new, out, radius: int) -> None:
    out[:] = 0
    _atom_labels(element, hs, deg, lab)
    for r in range(radius + 1):
        for i in range(len(element)):
            b = (lab[i] ^ np.uint64(r)) % np.uint64(FP_WORDS * 64)
            out[b >> np.uint64(6)] |= np.uint64(1) << (b & np.uint64(63))
        if r < radius:
            _refine(lab, nbr, deg, new)
            lab[:] = new


@njit(cache=True)
def wl_hash(element: np.ndarray, hs: np.ndarray, bonds: np.ndarray, rounds: int = 8) -> np.uint64:
    n = len(element)
    nbr = np.empty((n, MAX_DEGREE), np.int32)
    deg = np.empty(n, np.int32)
    _adjacency(bonds, nbr, deg)
    return _wl_hash(element, hs, nbr, deg, np.empty(n, np.uint64), np.empty(n, np.uint64), rounds)


FP_WORDS = 32


@njit(cache=True)
def skeleton_hash(element: np.ndarray, hs: np.ndarray, bonds: np.ndarray) -> np.uint64:
    return wl_hash(element, np.zeros_like(hs), bonds)


@njit(cache=True)
def fingerprint(element: np.ndarray, hs: np.ndarray, bonds: np.ndarray, radius: int = 2) -> np.ndarray:
    n = len(element)
    nbr = np.empty((n, MAX_DEGREE), np.int32)
    deg = np.empty(n, np.int32)
    _adjacency(bonds, nbr, deg)
    out = np.zeros(FP_WORDS, np.uint64)
    _fingerprint(element, hs, nbr, deg, np.empty(n, np.uint64), np.empty(n, np.uint64), out, radius)
    return out


@njit(cache=True)
def popcount(x: np.uint64) -> int:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def fp_tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    inter = 0
    union = 0
    for w in range(len(a)):
        inter += popcount(a[w] & b[w])
        union += popcount(a[w] | b[w])
    return inter / union if union else 1.0


@njit(cache=True)
def _unlink(nbr: np.ndarray, deg: np.ndarray, i: int, j: int) -> None:
    for side in range(2):
        u, v = (i, j) if side == 0 else (j, i)
        for k in range(deg[u]):
            if nbr[u, k] == v:
                deg[u] -= 1
                nbr[u, k] = nbr[u, deg[u]]
                break


@njit(cache=True)
def _link(nbr: np.ndarray, deg: np.ndarray, i: int, j: int) -> None:
    nbr[i, deg[i]] = j
    deg[i] += 1
    nbr[j, deg[j]] = i
    deg[j] += 1


@njit(cache=True)
def _connected_adj(nbr: np.ndarray, deg: np.ndarray, seen: np.ndarray, stack: np.ndarray) -> bool:
    n = len(deg)
    seen[:] = False
    stack[0] = 0
    seen[0] = True
    top, count = 1, 1
    while top:
        top -= 1
        i = stack[top]
        for k in range(deg[i]):
            j = nbr[i, k]
            if not seen[j]:
                seen[j] = True
                stack[top] = j
                top += 1
                count += 1
    return count == n


@njit(cache=True)
def expand(element, hs, bonds, targets):
    us = units(bonds, hs)
    m, n = len(us), len(hs)
    cap = max(2 * m * m, 1)
    out = np.empty((cap, 7), np.int32)
    hashes = np.empty(cap, np.uint64)
    sims = np.zeros(cap, np.float64)
    skels = np.empty(cap, np.uint64)
    tb = bonds.copy()
    th = hs.copy()
    nbr0 = np.empty((n, MAX_DEGREE), np.int32)
    deg0 = np.empty(n, np.int32)
    _adjacency(bonds, nbr0, deg0)
    nbr = nbr0.copy()
    deg = deg0.copy()
    lab = np.empty(n, np.uint64)
    new = np.empty(n, np.uint64)
    fp = np.empty(FP_WORDS, np.uint64)
    seen = np.empty(n, np.bool_)
    stack = np.empty(n, np.int32)
    bare = np.zeros_like(hs)
    skel0 = _wl_hash(element, bare, nbr0, deg0, lab, new, 8)
    k = 0
    for p in range(m):
        a, b = us[p, 0], us[p, 1]
        for q in range(p + 1, m):
            c, d = us[q, 0], us[q, 1]
            if c in (a, b) or (d != H and d in (a, b)) or (b == H and d == H):
                continue
            for o in range(2):
                if o == 0:
                    A, B, C, D = a, b, c, d
                elif b != H:
                    A, B, C, D = b, a, c, d
                else:
                    A, B, C, D = a, b, d, c
                if B == H:
                    th[A] -= 1
                else:
                    tb[A, B] -= 1
                    tb[B, A] -= 1
                if D == H:
                    th[C] -= 1
                else:
                    tb[C, D] -= 1
                    tb[D, C] -= 1
                tb[A, C] += 1
                tb[C, A] += 1
                if B == H:
                    th[D] += 1
                elif D == H:
                    th[B] += 1
                else:
                    tb[B, D] += 1
                    tb[D, B] += 1
                ok = tb[A, C] <= MAX_ORDER and (B == H or D == H or tb[B, D] <= MAX_ORDER)
                if ok:
                    nbr[:] = nbr0
                    deg[:] = deg0
                    lost = False
                    linked = False
                    if B != H and tb[A, B] == 0:
                        _unlink(nbr, deg, A, B)
                        lost = True
                    if D != H and tb[C, D] == 0:
                        _unlink(nbr, deg, C, D)
                        lost = True
                    if tb[A, C] == 1:
                        _link(nbr, deg, A, C)
                        linked = True
                    if B != H and D != H and tb[B, D] == 1:
                        _link(nbr, deg, B, D)
                        linked = True
                    if lost:
                        ok = _connected_adj(nbr, deg, seen, stack)
                if ok:
                    out[k, 0] = p
                    out[k, 1] = q
                    out[k, 2] = o
                    out[k, 3] = A
                    out[k, 4] = B
                    out[k, 5] = C
                    out[k, 6] = D
                    hashes[k] = _wl_hash(element, th, nbr, deg, lab, new, 8)
                    skels[k] = _wl_hash(element, bare, nbr, deg, lab, new, 8) if lost or linked else skel0
                    if len(targets):
                        _fingerprint(element, th, nbr, deg, lab, new, fp, 2)
                        best = 0.0
                        for t in range(len(targets)):
                            best = max(best, fp_tanimoto(fp, targets[t]))
                        sims[k] = best
                    k += 1
                if B == H:
                    th[D] -= 1
                elif D == H:
                    th[B] -= 1
                else:
                    tb[B, D] -= 1
                    tb[D, B] -= 1
                tb[A, C] -= 1
                tb[C, A] -= 1
                if D == H:
                    th[C] += 1
                else:
                    tb[C, D] += 1
                    tb[D, C] += 1
                if B == H:
                    th[A] += 1
                else:
                    tb[A, B] += 1
                    tb[B, A] += 1
    return out[:k], hashes[:k], sims[:k], skels[:k]
