"""A same-formula collision in Forward's molecule and fragment states."""

import numpy as np
import torch

from casmi.e2s.kpack import _pair_codes
from casmi.forward.data import N_BOND_CODES, NO_BOND, SPD_GLOBAL_IN, SPD_GLOBAL_OUT, SPD_SELF
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
from casmi.molstore import process_smiles


def _cage(smiles, walks):
    mol = process_smiles(smiles)
    assert mol.status == 0
    adj = np.zeros((10, 10), dtype=int)
    adj[tuple(mol.bonds.T)] = 1
    adj = adj + adj.T
    # Closed five-step walks per atom prove non-isomorphism and give a
    # permutation-equivariant feature that separates these graphs.
    np.testing.assert_array_equal(np.linalg.matrix_power(adj, 5).diagonal(), walks)

    codes = np.empty(100, np.uint8)
    _pair_codes(np.array([10]), np.array([0, 15]), mol.bonds, mol.bond_feat[:, 0], np.array([0]), codes)
    pair = torch.empty((1, 11, 11), dtype=torch.uint8)
    pair[0, 0, 0] = SPD_SELF * N_BOND_CODES + NO_BOND
    pair[0, 0, 1:] = SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND
    pair[0, 1:, 0] = SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND
    pair[0, 1:, 1:] = torch.from_numpy(codes.reshape(10, 10))

    # Align fragments by membership. Three cuts isolate only singletons
    # and their complements, so every cut sees equivalent endpoints.
    order = np.argsort(mol.frag_lo)
    sizes = np.bitwise_count(mol.frag_lo)
    np.testing.assert_array_equal(np.sort(sizes), [1] * 10 + [9] * 10 + [10])
    np.testing.assert_array_equal(mol.frag_cuts, np.where(sizes == 10, 0, 3))
    fragments = {
        key: torch.tensor(getattr(mol, key)[order].astype(np.int64))
        for key in ("frag_lo", "frag_hi", "frag_formula", "frag_cuts", "frag_cut_bonds")
    }
    bonds = torch.tensor(mol.bonds, dtype=torch.long)
    return dict(
        tok_feat=torch.tensor(np.pad(mol.atom_feat, ((1, 0), (0, 0))), dtype=torch.uint8),
        tok_kind=torch.tensor([1] + [2] * 10),
        pair_code=pair,
        mol_tok=torch.tensor([0]),
        tok_mol=torch.zeros(11, dtype=torch.long),
        mol_atoms=torch.tensor([10]),
        bond_tok=bonds + 1,
        bond_u=bonds[:, 0],
        bond_feat=torch.tensor(mol.bond_feat),
        chunk_row=torch.tensor([0]),
        frag_base=torch.ones(21, dtype=torch.long),
        frag_mol=torch.zeros(21, dtype=torch.long),
        formula_vec=torch.tensor(mol.formulas),
        **fragments,
    )


@torch.no_grad()
def test_prism_and_mobius_ladder_share_forward_states():
    prism = _cage("C12C3C4C5C1C1C5C4C3C12", walks=2)
    twisted = _cage("C12C3C4C5C6C2C3C4C5C16", walks=0)
    # Uniform atom states stay uniform at every layer. Each atom sees the
    # same multiset of attention biases and one shared global token.
    for batch in (prism, twisted):
        assert (batch["tok_feat"][1:] == prism["tok_feat"][1]).all()
        assert (batch["bond_feat"] == prism["bond_feat"][0]).all()
        rows = batch["pair_code"][0, 1:].sort().values
        assert (rows == prism["pair_code"][0, 1].sort().values).all()
    for key in ("frag_lo", "frag_formula", "formula_vec"):
        assert torch.equal(prism[key], twisted[key])

    cfg = PhysicsV5Config(
        d_model=32,
        n_layers=2,
        n_heads=4,
        zero_init=False,
        items_mode="v10_64",
        use_local_fg=True,
        use_nl_abs_sines=True,
    )
    model = ForwardPhysicsV5(cfg).eval()
    torch.testing.assert_close(model.fragment_states_with_fg(prism), model.fragment_states_with_fg(twisted))
