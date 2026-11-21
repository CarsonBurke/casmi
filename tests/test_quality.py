import numpy as np
import pytest

from casmi.quality import explained_share, formula_vector

CAFFEINE = formula_vector("C8H10N4O2")  # [M+H]+ 195.0877
PRECURSOR = 195.0877


def test_share_weighs_explained_fragments_by_sqrt_intensity_and_ignores_the_precursor():
    # 138.0662 is C6H8N3O+ (caffeine's loss of CH3NCO); 150.5 is no subformula; the precursor is excluded.
    mz = np.array([138.0662, 150.5, PRECURSOR])
    share = explained_share(CAFFEINE, "[M+H]+", PRECURSOR, mz, np.array([400.0, 100.0, 1e6]))
    assert share == pytest.approx(20 / 30)


def test_share_is_undefined_where_the_measure_does_not_apply():
    mz, it = np.array([138.0662]), np.array([1.0])
    assert np.isnan(explained_share(CAFFEINE, "[2M+H]+", PRECURSOR, mz, it))
    assert np.isnan(explained_share(None, "[M+H]+", PRECURSOR, mz, it))
    assert np.isnan(explained_share(CAFFEINE, "[M+H]+", PRECURSOR, np.array([PRECURSOR]), it))
    assert formula_vector("C8H10N4O2Xe") is None


def test_a_permanent_charge_fragment_is_explained_at_the_subformula_minus_an_electron():
    from casmi.chem import ELECTRON, formula_mass

    # [M]+: fragments carry the fixed charge, so a subformula ion sits an electron below the neutral subformula.
    ion = formula_mass({"C": 6, "H": 7, "N": 3, "O": 1}) - ELECTRON
    precursor = formula_mass({"C": 8, "H": 10, "N": 4, "O": 2}) - ELECTRON
    assert explained_share(CAFFEINE, "[M]+", precursor, np.array([ion]), np.array([1.0])) == 1.0
