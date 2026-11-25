import json

import numpy as np
import polars as pl
from rdkit import Chem

from casmi.isoformer.library import MAX_LIBRARY_DONORS, PAIR_FEATURES
from casmi.molstore import atom_features, bond_features
from scripts.iso_rag.topology_wide import BAG_CAP, BAG_PROBE_CAP, PAIR_CAP, certify_sites, midpoint_bags, nominate


def test_broad_nomination_spreads_donor_ranks_and_withholds_own_key():
    width = MAX_LIBRARY_DONORS
    size = 6
    bags = np.arange(100, 1100, 10, dtype=np.int64)
    candidate_keys = np.column_stack((np.repeat(bags, size), np.tile(np.arange(size), len(bags))))
    pairs = np.zeros((len(candidate_keys), width, PAIR_FEATURES), dtype=np.float32)
    pairs[:, :, 0] = np.tile([.9, .8, .7, .6, .5, .45], len(bags))[:, None]
    flash = np.ones((len(bags), width), dtype=np.float32)
    flash[:, -1] = 0
    present = np.ones((len(bags), width), dtype=bool)
    present[:, 0] = False
    literal = np.zeros((len(candidate_keys), width), dtype=bool)
    literal[::size, 1] = True
    ok = np.ones(len(candidate_keys), dtype=bool)
    ok[1::size] = False

    picked, report = nominate(bags, candidate_keys, ok, pairs, flash, present, literal)
    np.testing.assert_array_equal(picked, np.unique(picked, axis=0))
    assert len(midpoint_bags(0)) == 0
    np.testing.assert_array_equal(midpoint_bags(3), np.arange(3))
    assert len(report["sampled_bag_ids"]) == BAG_CAP
    assert json.loads(json.dumps(report))["sampled_native_candidates"] == BAG_CAP * size
    assert report["probe_count"] <= BAG_CAP * BAG_PROBE_CAP
    assert np.bincount(picked[:, 0]).max() == PAIR_CAP
    assert not literal[picked[:, 0], picked[:, 1]].any()
    assert ok[picked[:, 0]].all()
    np.testing.assert_array_equal(np.unique(picked[:, 1]), np.arange(1, width - 1))


def test_r25_mcs_certification_keeps_sorted_physical_slots_and_native_atom_order():
    draw = "OC(=O)CCCC"
    mol = Chem.MolFromSmiles(draw)

    class Graph:
        def __len__(self):
            return 1

        def atoms(self, row):
            return atom_features(mol)

        def bond_arrays(self, row):
            return bond_features(mol)

    selected = pl.DataFrame({
        "cell": [180000, 7, 7], "rank": [24, 11, 6], "row": [0, 0, 0],
        "smiles": [draw] * 3, "ref_draw": ["OC(=O)CCC", "OC(=O)CCC", "N"],
    })
    rows, keys, core, modified = certify_sites(selected, Graph())
    np.testing.assert_array_equal(keys, [[7, 11], [180000, 24]])
    assert rows["rank"].to_list() == [11, 24]
    assert (core[:, 0] & 1).all()
    assert (modified[:, 0] & (1 << 6)).all()
    assert not (core & modified).any()
