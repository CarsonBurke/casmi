import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.molstore import atom_features, bond_features
from scripts.iso_rag.topology_sidecar import EXACT_ARM, bind_witnesses, pack_exact, pack_sites, physical_shift


def candidates():
    return pl.DataFrame({
        "bag_id": [4, 4, 9], "row": [10, 12, 12], "key": ["mine", "other", "other"],
        "cell": [0, 1, 2], "ok": [True, False, True],
    })


def test_full_exact_comparator_preserves_native_indices_and_known_zero():
    features = pl.DataFrame({
        "bag_id": [9, 4], "row": [12, 10], "key": ["other", "mine"], EXACT_ARM: [0.0, None],
    })
    owners = np.array([[True, False], [False, False], [False, True]])
    measured = np.ones((2, 2), dtype=bool)
    bags = np.array([0, 0, 1])
    score, valid = pack_exact(features, candidates(), owners, measured, bags)
    np.testing.assert_array_equal(score, [0., 0., 0.])
    np.testing.assert_array_equal(valid, [False, False, True])

    with pytest.raises(ValueError, match="no measured exact-eligible"):
        pack_exact(features, candidates(), owners, ~measured, bags)
    changed = features.with_columns(pl.lit("wrong").alias("key"))
    with pytest.raises(ValueError, match="foreign native candidate"):
        pack_exact(changed, candidates(), owners, measured, bags)


def test_mcs_selection_checks_physical_slot_and_literal_candidate_key():
    roster = pl.DataFrame({"bag_id": [4], "row": [10], "rank": [1], "lib_row": [100], "donor_key": ["donor"]})
    donors = roster.drop("row").with_columns(pl.lit("C2H4").alias("donor_formula"))
    literal = np.zeros((3, 2), dtype=bool)
    present = np.ones((2, 2), dtype=bool)
    bags = np.array([0, 0, 1])
    joined = bind_witnesses(roster, donors, candidates(), literal, present, bags)
    assert joined["cell"].item() == 0

    literal[0, 1] = True
    with pytest.raises(ValueError, match="different literal"):
        bind_witnesses(roster, donors, candidates(), literal, present, bags)
    wrong_row = roster.with_columns(pl.lit(101, dtype=pl.Int64).alias("lib_row"))
    with pytest.raises(ValueError, match="physical candidate/donor rows"):
        bind_witnesses(wrong_row, donors, candidates(), literal, present, bags)


def test_mcs_mask_is_native_and_foreign_atom_order_fails():
    draw = "OC(=O)CCCC"
    graph_mol = Chem.MolFromSmiles(draw)

    class Graph:
        def __len__(self):
            return 1

        def atoms(self, row):
            return atom_features(graph_mol)

        def bond_arrays(self, row):
            return bond_features(graph_mol)

    selected = pl.DataFrame({
        "cell": [1], "rank": [0], "row": [0], "smiles": [draw], "ref_draw": ["OC(=O)CCC"],
    })
    core, edit, valid = pack_sites(selected, Graph(), 2, 2)
    assert valid[1, 0]
    assert core[1, 0, 0] & 1  # Carboxyl hydroxyl is unchanged at native atom 0.
    assert edit[1, 0, 0] & (1 << 6)  # The added terminal carbon is native atom 6.
    assert not valid[0].any()
    assert not (core & edit).any()

    changed = selected.with_columns(pl.lit("CCCCC(=O)O").alias("smiles"))
    with pytest.raises(ValueError, match="native atom order"):
        pack_sites(changed, Graph(), 2, 2)



def test_neutral_shift_uses_physical_carriers_and_holds_water_loss_apart():
    # Same-carrier positive shift, reversed cross-carrier shift, an in-source
    # dehydration difference, and a loss peak for different carriers.
    precursor = np.array([[120., 100.], [130., 170.], [120., 138.], [140., 101.]])
    carrier = np.array([[1., 1.], [1., 23.], [1., 1.], [23., 1.]])
    water = np.array([[0, 0], [0, 0], [0, 1], [0, 0]])
    adjusted = np.array([False, True, False, False])
    loss = np.ones(4, dtype=bool)
    tagged, delta = physical_shift(precursor, carrier, water, adjusted, loss)
    np.testing.assert_array_equal(tagged, [True, False, False, False])
    np.testing.assert_array_equal(delta, [20., -18., 0., 0.])

    adjusted[0] = True
    with pytest.raises(ValueError, match="same mass window"):
        physical_shift(precursor, carrier, water, adjusted, loss)
