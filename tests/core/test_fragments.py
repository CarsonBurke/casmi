from __future__ import annotations

import itertools

import numpy as np
import pytest
from rdkit import Chem

from casmi.core.fragments import (
    ONE,
    _adjacency,
    _bridge_component,
    _cut_components,
    _flood,
    cut_labels,
    enumerate_fragments,
    mol_graph,
)

SMILES = ["CCOC(=O)CN", "c1ccccc1CO", "C1CCC2CCCCC2C1", "C1CCC12CCCC2", "C1CC2CCC1C2", "OC1C2CC3CC1CC(C2)C3",
          "CC(=O)[O-].[Na+]", "c1ccc2[nH]ccc2c1"]

COMPLEX_SMILES = [
    "OC1C2CC3CC1CC(C2)C3",
    "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "CCC1OC(=O)C(C)C(O)C(C)C(O)C(C)(O)CC(C)C(=O)C(C)C(O)C1(C)O",
    "c1ccccc1CC(=O)[O-].c1ccccc1CC[NH3+]",
    "CCCCCCCCCCCCCCCCCCCCCCCCc1ccc2c(c1)CCC2CCCCCCCCCCCCCCCCCCCCCCCCc1ccccc1CCCCCCCCCC",
    "C1CCCCCCCCCCCCCC1",
]


def edges(smiles: str) -> tuple[int, np.ndarray, np.ndarray]:
    g = mol_graph(Chem.MolFromSmiles(smiles))
    return g.n_atoms, g.bonds[:, 0].astype(np.int64), g.bonds[:, 1].astype(np.int64)


def brute_force(n: int, bu: np.ndarray, bv: np.ndarray, k: int) -> set[tuple[int, int]]:
    out = set()
    for mask in range(1, 1 << n):
        inside = [(mask >> a) & 1 for a in range(n)]
        boundary = sum(inside[u] != inside[v] for u, v in zip(bu, bv, strict=True))
        if boundary > k:
            continue
        atoms = [a for a in range(n) if inside[a]]
        reached, stack = {atoms[0]}, [atoms[0]]
        while stack:
            a = stack.pop()
            for u, v in zip(bu, bv, strict=True):
                for x, y in ((u, v), (v, u)):
                    if x == a and inside[y] and y not in reached:
                        reached.add(y)
                        stack.append(y)
        if len(reached) == len(atoms):
            out.add((mask, boundary))
    return out


@pytest.mark.parametrize("smiles", SMILES)
@pytest.mark.parametrize("k", [1, 2, 3])
def test_enumeration_matches_definition(smiles, k):
    n, bu, bv = edges(smiles)
    assert n <= 14, "brute force is exponential"
    lo, hi, cuts, cut_idx, over = enumerate_fragments(n, bu, bv, k, 1 << 15)
    assert not over and (hi == 0).all()
    got = [(int(m), int(c)) for m, c in zip(lo, cuts, strict=True)]
    assert len(got) == len(set(got)), "a fragment enumerated twice"
    assert set(got) == brute_force(n, bu, bv, k)
    for m, c, idx in zip(lo, cuts, cut_idx, strict=True):
        boundary = [b for b in range(len(bu)) if ((int(m) >> int(bu[b])) & 1) != ((int(m) >> int(bv[b])) & 1)]
        assert sorted(idx[:c].tolist()) == boundary and (idx[c:] == -1).all()


def is_edge_cut(n: int, bu: np.ndarray, bv: np.ndarray, removed: set[int]) -> bool:
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            a = parent[a]
        return a

    for b in range(len(bu)):
        if b not in removed:
            parent[find(int(bu[b]))] = find(int(bv[b]))
    comp = [find(a) for a in range(n)]
    roots = sorted(set(comp))
    for s in range(1, 1 << len(roots)):
        side = {r for i, r in enumerate(roots) if (s >> i) & 1}
        if {b for b in range(len(bu)) if (comp[bu[b]] in side) != (comp[bv[b]] in side)} == removed:
            return True
    return False


@pytest.mark.parametrize("smiles", SMILES)
def test_cut_labels_vanish_exactly_on_edge_cuts(smiles):
    n, bu, bv = edges(smiles)
    label = cut_labels(n, bu, bv)
    for r in (1, 2, 3):
        for bonds in itertools.combinations(range(len(bu)), r):
            x = np.uint64(0)
            for b in bonds:
                x ^= label[b]
            assert (x == 0) == is_edge_cut(n, bu, bv, set(bonds)), (smiles, bonds)


def test_overflow_keeps_the_limit():
    n, bu, bv = edges("OC1C2CC3CC1CC(C2)C3")
    full = enumerate_fragments(n, bu, bv, 3, 1 << 15)
    assert not full[4]
    for limit in (1, 7, len(full[0]) - 1):
        lo, _, _, _, over = enumerate_fragments(n, bu, bv, 3, limit)
        assert over and len(lo) == limit and (lo == full[0][:limit]).all()
    lo, _, _, _, over = enumerate_fragments(n, bu, bv, 3, len(full[0]))
    assert not over and (lo == full[0]).all()


def _naive_enumerate(n: int, bu: np.ndarray, bv: np.ndarray, max_k: int, max_fragments: int):
    m = len(bu)
    adj = _adjacency(n, bu, bv)
    label = cut_labels(n, bu, bv)
    label_py = [int(v) for v in label]
    ord_l = np.argsort(label, kind="mergesort")
    cut = np.zeros(max(max_k, 1), np.int64)
    cap = max_fragments
    out_lo = np.empty(cap, np.uint64)
    out_hi = np.empty(cap, np.uint64)
    out_cuts = np.empty(cap, np.int8)
    out_cut_idx = np.empty((cap, max(max_k, 1)), np.int16)
    count, over = _cut_components(n, adj, bu, bv, cut, 0, out_lo, out_hi, out_cuts, out_cut_idx, 0)
    side = np.zeros((m, 2, 2), np.uint64)
    n_bridges = 0
    while n_bridges < m and label_py[ord_l[n_bridges]] == 0:
        n_bridges += 1
    if max_k >= 2 and n_bridges > 0:
        for i in range(n_bridges):
            b = int(ord_l[i])
            u0, v0 = int(bu[b]), int(bv[b])
            adj[u0, v0 >> 6] &= ~(ONE << np.uint64(v0 & 63))
            adj[v0, u0 >> 6] &= ~(ONE << np.uint64(u0 & 63))
            side[b, 0, 0], side[b, 0, 1] = _flood(adj, u0)
            side[b, 1, 0], side[b, 1, 1] = _flood(adj, v0)
            adj[u0, v0 >> 6] |= ONE << np.uint64(v0 & 63)
            adj[v0, u0 >> 6] |= ONE << np.uint64(u0 & 63)
    if max_k >= 1 and m >= 1 and not over:
        for i in range(n_bridges):
            b = int(ord_l[i])
            if max_k >= 2:
                for s in range(2):
                    if count >= cap:
                        over = True
                        break
                    out_lo[count], out_hi[count], out_cuts[count] = side[b, s, 0], side[b, s, 1], 1
                    out_cut_idx[count, 0] = b
                    out_cut_idx[count, 1:] = -1
                    count += 1
                if over:
                    break
            else:
                cut[0] = b
                count, over = _cut_components(n, adj, bu, bv, cut, 1, out_lo, out_hi, out_cuts, out_cut_idx, count)
                if over:
                    break
    if max_k >= 2 and m >= 2 and not over:
        for a in range(n_bridges):
            if over:
                break
            b0 = int(ord_l[a])
            cut[0] = b0
            for c in range(a + 1, n_bridges):
                b1 = int(ord_l[c])
                cut[1] = b1
                c0, c1 = _bridge_component(cut, 2, bu, side)
                if c0 | c1:
                    if count >= cap:
                        over = True
                        break
                    out_lo[count], out_hi[count], out_cuts[count] = c0, c1, 2
                    out_cut_idx[count, 0] = b0
                    out_cut_idx[count, 1] = b1
                    out_cut_idx[count, 2:] = -1
                    count += 1
        i = n_bridges
        while i < m and not over:
            v = label_py[ord_l[i]]
            j = i + 1
            while j < m and label_py[ord_l[j]] == v:
                j += 1
            for a in range(i, j):
                if over:
                    break
                cut[0] = int(ord_l[a])
                for c in range(a + 1, j):
                    cut[1] = int(ord_l[c])
                    count, over = _cut_components(n, adj, bu, bv, cut, 2, out_lo, out_hi, out_cuts, out_cut_idx, count)
                    if over:
                        break
            i = j
    for k in range(3, min(max_k, m) + 1):
        if over:
            break
        for combo in itertools.combinations(range(m), k):
            x = 0
            for b in combo:
                x ^= label_py[b]
            if x != 0:
                continue
            for t, b in enumerate(combo):
                cut[t] = b
            if all(label_py[b] == 0 for b in combo):
                c0, c1 = _bridge_component(cut, k, bu, side)
                if c0 | c1:
                    if count >= cap:
                        over = True
                        break
                    out_lo[count], out_hi[count], out_cuts[count] = c0, c1, k
                    for t in range(out_cut_idx.shape[1]):
                        out_cut_idx[count, t] = combo[t] if t < k else -1
                    count += 1
            else:
                count, over = _cut_components(n, adj, bu, bv, cut, k, out_lo, out_hi, out_cuts, out_cut_idx, count)
                if over:
                    break
    return out_lo[:count], out_hi[:count], out_cuts[:count], out_cut_idx[:count], bool(over)


@pytest.mark.parametrize("smiles", COMPLEX_SMILES)
@pytest.mark.parametrize("max_k", [2, 3])
@pytest.mark.parametrize("cap", [0, 1, 17, 256, 8192])
def test_fast_3cut_matches_naive_reference(smiles, max_k, cap):
    n, bu, bv = edges(smiles)
    got = enumerate_fragments(n, bu, bv, max_k, cap)
    ref = _naive_enumerate(n, bu, bv, max_k, cap)
    for arr_got, arr_ref in zip(got[:4], ref[:4], strict=True):
        assert arr_got.dtype == arr_ref.dtype
        assert arr_got.shape == arr_ref.shape
        assert np.array_equal(arr_got, arr_ref)
    assert bool(got[4]) == bool(ref[4])


@pytest.mark.parametrize("smiles", ["C", "CC", "CCC", "OC1C2CC3CC1CC(C2)C3"])
@pytest.mark.parametrize("max_k", [0, 1, 4])
def test_fast_3cut_edge_k_and_tiny_graphs(smiles, max_k):
    n, bu, bv = edges(smiles)
    for cap in (0, 1, 19, 8192):
        got = enumerate_fragments(n, bu, bv, max_k, cap)
        ref = _naive_enumerate(n, bu, bv, max_k, cap)
        for arr_got, arr_ref in zip(got[:4], ref[:4], strict=True):
            assert arr_got.dtype == arr_ref.dtype
            assert arr_got.shape == arr_ref.shape
            assert np.array_equal(arr_got, arr_ref)
        assert bool(got[4]) == bool(ref[4])


def test_complex_smiles_covers_hi_word():
    n, bu, bv = edges(COMPLEX_SMILES[5])
    assert n > 64
    lo, hi, _, _, _ = enumerate_fragments(n, bu, bv, 3, 8192)
    assert (hi != 0).any() and ((lo == 0) & (hi != 0)).any()
