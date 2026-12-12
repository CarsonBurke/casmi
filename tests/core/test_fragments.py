"""Bond-cleavage fragment enumeration against its definition, by brute force over atom subsets."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from rdkit import Chem

from casmi.fragments import cut_labels, enumerate_fragments, mol_graph

# Chains, single, fused, spiro and bridged rings, and two disconnected components (a salt).
SMILES = ["CCOC(=O)CN", "c1ccccc1CO", "C1CCC2CCCCC2C1", "C1CCC12CCCC2", "C1CC2CCC1C2", "OC1C2CC3CC1CC(C2)C3",
          "CC(=O)[O-].[Na+]", "c1ccc2[nH]ccc2c1"]


def edges(smiles: str) -> tuple[int, np.ndarray, np.ndarray]:
    g = mol_graph(Chem.MolFromSmiles(smiles))
    return g.n_atoms, g.bonds[:, 0].astype(np.int64), g.bonds[:, 1].astype(np.int64)


def brute_force(n: int, bu: np.ndarray, bv: np.ndarray, k: int) -> set[tuple[int, int]]:
    """(atom mask, boundary size) of every connected atom subset whose boundary has at most k bonds."""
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
    for m, c, idx in zip(lo, cuts, cut_idx, strict=True):  # the recorded cut bonds are the boundary
        boundary = [b for b in range(len(bu)) if ((int(m) >> int(bu[b])) & 1) != ((int(m) >> int(bv[b])) & 1)]
        assert sorted(idx[:c].tolist()) == boundary and (idx[c:] == -1).all()


def is_edge_cut(n: int, bu: np.ndarray, bv: np.ndarray, removed: set[int]) -> bool:
    """Whether `removed` is exactly the set of bonds crossing some atom subset: the boundary of a union of
    the components left after removing it (tried for every union)."""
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
