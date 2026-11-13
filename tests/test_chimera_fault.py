"""Physical route maps are checked against actual isotope/H parent molecules."""

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.cache import CSRCache
from casmi.chem import ELECTRON, MONOISOTOPIC, parse_adduct
from casmi.studies.chimera_fault import (
    PROTOCOL,
    adduct_eligible,
    adduct_id_eligible,
    cache_prefix,
    molecule_size,
    parent_atom_masses,
    permitted_routes,
    physical_smiles,
    route_atom_map,
    transfer_adducts_match,
    verify_cache_prefix,
)
from casmi.studies.chimera_reach import Substituent, capped_submol, combine


def route(seed_smiles, removed, root, anchor, new_smiles, attach=None):
    seed = Chem.MolFromSmiles(seed_smiles)
    keep = set(range(seed.GetNumAtoms())) - set(removed)
    core, mapping = capped_submol(seed, keep, (anchor,))
    attach = anchor if attach is None else attach
    group = (Substituent.from_mol(Chem.MolFromSmiles(new_smiles)) if new_smiles
             else Substituent("", (), 0., False, True))
    product = combine(core, (mapping[attach],), (group,))
    marked = Chem.Mol(core)
    marked.GetAtomWithIdx(mapping[attach]).SetAtomMapNum(1)
    mapped = Chem.Mol(product)
    inverse = {v: k for k, v in mapping.items()}
    for atom in mapped.GetAtoms():
        i = atom.GetIdx()
        atom.SetAtomMapNum(inverse[i] + 1 if i < core.GetNumAtoms() else 10000 + i - core.GetNumAtoms())
    seed_mass = parent_atom_masses(seed).sum() - Chem.GetFormalCharge(seed) * ELECTRON
    product_mass = parent_atom_masses(product).sum() - Chem.GetFormalCharge(product) * ELECTRON
    return {"seed_smiles": seed_smiles, "core_parent_atoms": sorted(keep), "removed_parent_atoms": sorted(removed),
            "cut_root_parent": root, "cut_anchor_parent": anchor, "attachment_parent": attach,
            "attachment_core": mapping[attach], "new_group_smiles": group.smiles,
            "core_smiles": physical_smiles(marked),
            "product_mapped_smiles": physical_smiles(mapped),
            "smiles": physical_smiles(product),
            "seed_mass": float(seed_mass), "product_mass_shift": float(product_mass - seed_mass)}


@pytest.mark.parametrize("new_group", ["", "C", "CC"])
def test_H_deletion_same_mass_and_nonzero_mass_swaps(new_group):
    r = route("COc1ccccc1", [0], 0, 1, new_group)
    actual = route_atom_map(r)
    assert len(actual["canonical_labels"]) == len(actual["product_atom_mass"])
    assert set(actual["canonical_labels"]) == {i + 1 for i in r["core_parent_atoms"]} | set(actual["new_labels"])
    assert np.isclose(actual["product_atom_mass"].sum() - actual["seed_atom_mass"].sum(), r["product_mass_shift"])


def test_M1_same_mass_positional_isomer_maps_H_changes_at_both_anchors():
    r = route("Cc1ccccc1O", [0], 0, 1, "C", attach=2)
    assert abs(r["product_mass_shift"]) < 1e-9
    assert r["smiles"] != r["seed_smiles"]
    route_atom_map(r)


def test_random_mapped_SMILES_reorder_preserves_exact_physical_mass_arrays():
    r = route("COc1ccccc1", [0], 0, 1, "CC")
    expected = route_atom_map(r)
    mapped = Chem.MolFromSmiles(r["product_mapped_smiles"])
    for _ in range(10):
        reordered = r | {"product_mapped_smiles": Chem.MolToSmiles(mapped, canonical=False, doRandom=True)}
        actual = route_atom_map(reordered)
        np.testing.assert_array_equal(actual["product_atom_mass"], expected["product_atom_mass"])
        assert sorted(actual["canonical_labels"]) == sorted(expected["canonical_labels"])


def test_parent_isotope_mass_is_preserved_and_wrong_atom_map_is_rejected():
    r = route("COc1ccc([13CH3])cc1", [0], 0, 1, "CC")
    actual = route_atom_map(r)
    assert any(x > 16 for x in actual["product_atom_mass"])
    wrong = r | {"product_mapped_smiles": r["product_mapped_smiles"].replace("13CH3", "CH3")}
    with pytest.raises(ValueError, match="isotope"):
        route_atom_map(wrong)


def test_atom_partitions_and_weld_locations_are_authoritative():
    r = route("COc1ccccc1", [0], 0, 1, "CC")
    with pytest.raises(ValueError, match="partition"):
        route_atom_map(r | {"removed_parent_atoms": []})
    with pytest.raises(ValueError, match="H changed|bonds differ"):
        route_atom_map(r | {"attachment_parent": 3})


def test_neutral_hydrogen_and_adduct_proton_electron_are_separate():
    adduct = parse_adduct("[M+H]+")
    assert np.isclose(adduct.ion_mz(100.), 100. + MONOISOTOPIC["H"] - ELECTRON)
    assert PROTOCOL["neutral_H_mass"] == MONOISOTOPIC["H"]
    assert adduct_eligible("[M+H]+")
    assert not adduct_eligible("[M+2H]2+")
    assert not adduct_eligible("[2M+H]+")
    assert transfer_adducts_match("[M-H]-", "[M-H]-")
    assert not transfer_adducts_match("[M+H]+", "[M-H]-")
    assert not transfer_adducts_match("[M+H]+", "[M+Na]+")
    assert adduct_id_eligible(0, [True])
    assert not adduct_id_eligible(-1, [True])
    assert not adduct_id_eligible(1, [True])


def test_cache_prefix_allows_append_but_detects_lineage_reset(tmp_path):
    cache = CSRCache(tmp_path, None, {})
    (tmp_path / "index").mkdir()
    first = tmp_path / "index/000000.parquet"
    pl.DataFrame({"smiles": ["C"], "row": [0]}).write_parquet(first)
    snapshot, index = cache_prefix(cache)
    assert snapshot["committed_rows"] == 1 and index.collect().height == 1
    pl.DataFrame({"smiles": ["CC"], "row": [1]}).write_parquet(tmp_path / "index/000001.parquet")
    verify_cache_prefix(cache, snapshot)
    pl.DataFrame({"smiles": ["CCC"], "row": [0]}).write_parquet(first)
    with pytest.raises(ValueError, match="changed bound"):
        verify_cache_prefix(cache, snapshot)


def test_policy_route_filter_cannot_give_M0_union_only_route():
    admitted = pl.DataFrame({"qid": [0], "smiles": ["CC"]})
    routes = pl.DataFrame({"qid": [0, 0, 0, 0], "smiles": ["CC", "CC", "CC", "CCC"],
                           "scope": ["c3_all"] * 4, "mechanism": ["M0", "M1", "M0", "M0"],
                           "seed_rank": [2, 1, 21, 1], "route_id": ["same", "walk", "late", "unadmitted"]})
    assert permitted_routes(admitted, routes.lazy(), "m0_299")["route_id"].to_list() == ["same"]
    assert set(permitted_routes(admitted, routes.lazy(), "m01_299")["route_id"]) == {"same", "walk"}
    with pytest.raises(ValueError, match="duplicate"):
        permitted_routes(admitted, pl.concat([routes, routes.head(1)]).lazy(), "m0_299")


def test_large_or_invalid_structures_remain_visible_in_inventory():
    assert molecule_size("C" * 129)[0] == 129
    assert molecule_size("not-smiles") == (0, 0)
