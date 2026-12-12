"""Packed cut chemistry, exact cascade containment, and candidate collation."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.chem import ELEMENTS
from casmi.specworld.contracts import MolBatch
from casmi.specworld.data import SpecWorldMolCollator, merge_mol_batches
from casmi.specworld.fragment_geometry import FRAGMENT_GEOMETRY_FIELDS, FragmentBatchArrays, _complement, read_fragments
from casmi.specworld.model import _gather_candidates_molbatch


def _native_record():
    # Fragments 2 and 6 share a formula and atom mask. The high-word atom
    # distinguishes them from the other small fragments and survives lookup.
    n_atoms = 66
    members = (
        set(range(n_atoms)),
        {0},
        {0, 65},
        set(range(1, 65)),
        {0, 1, 65},
        {0, 1, 2, 65},
        {0, 65},
    )
    lo = np.array([sum(1 << a for a in row if a < 64) for row in members], np.uint64)
    hi = np.array([sum(1 << (a - 64) for a in row if a >= 64) for row in members], np.uint64)
    cuts = np.array([0, 1, 2, 2, 2, 3, 2], np.int8)
    cut_ids = np.array([[-1, -1, -1], [0, -1, -1], [0, 1, -1], [0, 1, -1],
                        [1, 2, -1], [0, 1, 2], [1, 2, -1]], np.int16)
    formula = np.array([20, 3, 19, 2, 15, 28, 19], np.int32)
    bond = np.array([[0, 65], [0, 1], [1, 65]], np.int16)
    feature = np.array([[4, 1, 1], [2, 1, 0], [1, 0, 1]], np.int8)
    counts = np.zeros((29, len(ELEMENTS)), np.int16)
    counts[:, 0] = np.arange(29)
    store = SimpleNamespace(
        fragments=lambda row: (lo, hi, cuts, cut_ids, formula),
        formula_table=lambda row: (counts, counts[:, 0].astype(np.float64) * 12),
        bond_arrays=lambda row: (bond, feature),
    )
    return store, members, cuts, cut_ids, formula, np.concatenate((bond, feature), axis=-1)


@pytest.mark.slow(reason="may populate the Numba cascade index compilation cache")
def test_native_cut_pairs_and_128_bit_cascade():
    store, members, cuts, cut_ids, formula, edge = _native_record()
    for limit in (2, 3):
        record = read_fragments(store, 0, 66, limit)
        keep = np.flatnonzero(cuts <= limit)
        retained = [members[i] for i in keep]
        assert [set(np.flatnonzero(row)) for row in record.mask] == retained
        np.testing.assert_array_equal(record.cuts, cuts[keep])
        np.testing.assert_array_equal(record.counts[:, 0], formula[keep])
        np.testing.assert_array_equal(record.mass, 12. * formula[keep])
        np.testing.assert_array_equal(record.formula, np.unique(formula[keep], return_inverse=True)[1])
        np.testing.assert_array_equal(record.formula[record.formula_representatives],
                                      np.arange(len(record.formula_representatives)))
        np.testing.assert_array_equal(record.mass[record.formula_representatives][record.formula], record.mass)
        selected = cut_ids[keep]
        np.testing.assert_array_equal(record.cut_edges[selected >= 0], edge[selected[selected >= 0]])
        assert (record.cut_edges[selected < 0, :2] == -1).all()

        for frag, atoms in enumerate(retained):
            eligible = [i for i, larger in enumerate(retained) if atoms < larger and record.cuts[i] <= record.cuts[frag]]
            nearest = sorted(eligible, key=lambda i: (len(retained[i]), record.cuts[i], i))[:4]
            assert [int(i) for i in record.parent[frag] if i >= 0] == nearest
            other = set(range(66)) - atoms
            assert record.complement[frag] == (retained.index(other) if other in retained else -1)


@pytest.mark.parametrize("n_atoms", [0, 64, 128])
def test_complements_at_packed_word_boundaries(n_atoms):
    full_lo = (1 << min(n_atoms, 64)) - 1
    full_hi = (1 << max(0, n_atoms - 64)) - 1
    lo = np.array([0, 0, full_lo], np.uint64)
    hi = np.array([0, 0, full_hi], np.uint64)
    expected = [2, 2, 0] if n_atoms else [0, 0, 0]
    np.testing.assert_array_equal(_complement(lo, hi, n_atoms), expected)


def test_prefetch_translates_global_rows_to_store_local_rows():
    visits = []
    stores = tuple(SimpleNamespace(atom_off=np.zeros(n + 1), atom_feat=np.zeros((0, 1)),
                                   read_ahead=visits.append) for n in (3, 4))
    SpecWorldMolCollator(stores).prefetch(np.array([6, 0, 4, 4, 2]))
    assert [rows.tolist() for rows in visits] == [[0, 2], [1, 3]]


def _molecule(record, width):
    a = record.mask.shape[1]
    geometry = FragmentBatchArrays(1, 1, width, a)
    geometry.write(0, 0, record)
    batch = MolBatch(
        torch.ones(1, 1, a, 1), torch.ones(1, 1, a, dtype=torch.bool),
        torch.zeros(1, 1, a, a, dtype=torch.long), torch.zeros(1, 1, a, 3, dtype=torch.long),
        torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 1, dtype=torch.long),
        **geometry.mol_fields(),
    )
    return batch, torch.from_numpy(geometry.counts)


@pytest.mark.slow(reason="may populate the Numba cascade index compilation cache")
def test_candidate_merge_and_gather_preserve_local_geometry():
    store, *_ = _native_record()
    left, lc = _molecule(read_fragments(store, 0, 66, 2), 7)
    right, rc = _molecule(read_fragments(store, 0, 66, 3), 8)
    merged, counts = merge_mol_batches(left, right, lc, rc)
    merged.validate()
    reversed_batch = _gather_candidates_molbatch(merged, torch.tensor([[1, 0]]))
    reversed_batch.validate()
    for name in FRAGMENT_GEOMETRY_FIELDS:
        assert torch.equal(getattr(reversed_batch, name)[:, 0], getattr(right, name)[:, 0])
        assert torch.equal(getattr(merged, name)[:, 0, :7], getattr(left, name)[:, 0])
    assert torch.equal(counts[:, 1], rc[:, 0])
    assert (merged.frag_parent[:, 0, 7] == -1).all()
    with pytest.raises(ValueError, match="geometry must be supplied together"):
        replace(merged, frag_cut_edges=None).validate()
