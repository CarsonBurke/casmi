import numpy as np
import pytest
from rdkit import Chem

from casmi.inverse import convergent_products as product
from casmi.inverse import convergent_verify as verify
from casmi.inverse import local_transduction as law
from casmi.structure.graph import drawn_graph
from scripts.discovery.rel_completion_raw_edits import inputs


def test_physical_address_space_keeps_original_prefix():
    old = np.array([7, 3, 5], np.uint64)
    offered = np.array([5, 8, 2, 7, 3, 8], np.uint64)
    order, all_keys = verify.slots(old, offered)
    assert np.array_equal(all_keys[order], offered)
    assert np.array_equal(all_keys[: len(old)], old)
    assert len(all_keys) == 5


def test_same_path_grouped_across_owners():
    req = dict(eq=np.array([0, 1, 1]), reused=np.array([2, -1]))
    draws = dict(request=np.arange(3), path=np.arange(4), move=np.array([8, 4, 4]))
    eq, move, physical = verify.actions(req, draws, np.array([0, 1, 1]), 1)
    assert (eq, move, physical) == (1, 4, 1)
    draws["move"][2] = 5
    with pytest.raises(ValueError, match="motion"):
        verify.actions(req, draws, np.array([0, 1, 1]), 1)


def test_replay_exact_chemistry_and_reject_wrong_digest():
    mol = drawn_graph(Chem.MolFromSmiles("CCC1C(=O)NC1"))
    atoms, bonds, state = mol
    codes, digests, moves = law.products(*inputs(mol), law.ALL)
    packed = np.array([product.encode(move) for move in moves], np.uint64)
    ix = np.zeros(len(moves), np.int64)
    args = (
        ix,
        verify.DELTA[moves[:, 0]],
        packed,
        digests,
        np.array([0, len(atoms)]),
        atoms,
        np.array([0, len(bonds)]),
        bonds,
        state,
    )
    widths, out = verify.codes(*args)
    assert np.array_equal(widths, codes[:, -1])
    assert np.array_equal(out, np.concatenate([code[: code[-1]] for code in codes]))
    digests[0] ^= np.uint64(1)
    with pytest.raises(ValueError, match="replay"):
        verify.codes(*args)
