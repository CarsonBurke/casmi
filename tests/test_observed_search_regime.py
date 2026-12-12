import numpy as np

from casmi import chem
from scripts.discovery import observed_search_regime as regime


def test_rounded_and_cast_sensor():
    x = 123.4567
    rounded = np.float32(x).astype(float)
    assert regime.quantized(np.array([x, rounded, 123.45671234]), 4).tolist() == [True, True, False]


def test_carrier_and_isotope_opportunities_remain_distinct():
    truth = chem.formula_vector(chem.parse_formula("C9H13NO3"))[None].astype(np.int32)
    mass = float((truth @ chem.ELEMENT_MASSES)[0])
    pmz = chem.parse_adduct("[M+H]+").ion_mz(mass)
    sodium = chem.parse_adduct("[M+Na]+").ion_mz(mass)
    isotope = regime.search.isotope.DM_C13
    measured = np.array([pmz, pmz + isotope, sodium])
    owner = np.zeros(3, np.int32)
    valid = np.ones(1, bool)
    _, declared, distance, code = regime.resolve(measured, owner, owner, ("[M+H]+",), truth, valid)
    np.testing.assert_allclose(declared, pmz)
    assert np.max(distance) < 1.0e-8
    np.testing.assert_array_equal(code, [0, 2, 1])
