from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from casmi.inverse import observed_calibration_atlas as atlas


def atoms(formula):
    return chem.formula_vector(chem.parse_formula(formula))


@pytest.mark.slow(reason="Compiles exact bounded composition matching")
@pytest.mark.parametrize("name,product", [("[M+H]+", "C3H7O"), ("[M-H]-", "C3H5O")])
def test_complete_charge_balance_preserves_complement_and_deduplicates_scans(name, product):
    ion = chem.parse_adduct(name)
    truth = atoms("C3H8O2")
    proton = atoms(product)
    loss = atoms("H2O")
    measured = float(proton @ chem.ELEMENT_MASSES) - ion.charge * chem.ELECTRON
    pmz = ion.ion_mz(truth @ chem.ELEMENT_MASSES)
    batch = SimpleNamespace(
        _vocab=(name,),
        owners=np.arange(1),
        owner_offsets=np.array([0, 2]),
        peak_off=np.array([0, 3, 6]),
        precursor_mz=np.array([pmz, pmz]),
        adduct_id=np.zeros(2, np.int16),
        mz=np.tile([13.653, measured + 0.00005, pmz], 2),
    )
    b = atlas.collect(batch, truth[None])
    assert b.hits == 2 and len(b.key) == 2
    assert b.owner.tolist() == [0, 0]
    for key in b.key:
        assert key % 2 == (ion.charge > 0)
        expected = proton if key % 4 < 2 else loss
        assert np.array_equal(expected, b.formula[key // 4])


def test_fold_denies_same_formula_even_in_unrelated_family():
    family = np.array([2, 4, 2, 3, 8, 9, 10, 11, 12])
    identity = np.array([9, 8, 1, 2, 4, 9, 8, 0, 1])
    fold = np.array([1, 2, 1, 3, 3, 4, 4, 2, 4])
    event = np.array([0, 0, 0, 1, 0, 1, 0, 2, 0, 2])
    owner = np.array([0, 2, 2, 2, 3, 5, 6, 7, 8, 8])
    result = atlas.support(event, owner, identity, family, fold, 3)
    for i in range(5):
        allowed = ~np.isin(identity, identity[fold == i]) & ~np.isin(family, family[fold == i])
        for k in range(3):
            pos = owner[(event == k) & allowed[owner]]
            assert result[k, i] == min(np.unique(identity[pos]).size, np.unique(family[pos]).size)
    with pytest.raises(ValueError, match="family"):
        atlas.support(event, owner, identity, family, np.roll(fold, 1), 3)


def test_combined_minimum_requires_recurrent_formulas_and_families():
    counts = np.array([atoms("CH2O"), atoms("CO2")], np.uint8)
    b = atlas.Block(counts, np.arange(5), np.array([0, 0, 0, 0, 4]), 5)
    donors = np.arange(5)
    idx = atlas.combine([(0, b)], donors, donors, np.array([1, 2, 3, 4, 1]))
    assert idx["support"].tolist() == [[4, 3, 3, 3, 3]]
    assert np.array_equal(idx["formula"][0], counts[0])


def test_packed_donor_counts_match_uncompressed_counts():
    from scripts.discovery import observed_search_calibration_index as index

    a = np.array([atoms("CO2"), atoms("H2O"), atoms("CH2O")], np.uint8)
    blocks = [
        (0, atlas.Block(a, np.array([0, 0, 1, 1, 2, 3, 3]), np.array([0, 8, 0, 2, 0, 0, 4]), 7)),
        (4, atlas.Block(a[::-1], np.array([0, 1, 2, 2, 3]), np.array([8, 8, 2, 8, 2]), 5)),
    ]
    identity = np.array([1, 2, 3, 7, 7, 2, 5, 8])
    family = np.array([5, 6, 6, 7, 8, 9, 1, 2])
    fold = np.array([1, 2, 2, 3, 3, 1, 4, 1])
    exact = atlas.combine(blocks, identity, family, fold)
    compressed = index.reduced(blocks, identity, family, fold)
    for k in exact:
        assert np.array_equal(exact[k], compressed[k])
