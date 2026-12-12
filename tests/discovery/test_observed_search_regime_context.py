import numpy as np

from casmi import chem
from scripts.discovery import observed_search_regime_context as context


def test_unique_energies_and_missing_owner():
    d = np.zeros((6, 13))
    d[:, 8] = [300.0, 300.0, 301.0, 300.0, 300.0, 301.0]
    d[:, 9] = [300.002, 0, 0, 300.001, 0, 0]
    x = context.compact([0, 4, 0, 2], np.array([1, 1, 2, 1, 1, 2]), np.array([3, 7, 8, 5, 1, 6]), d)
    assert x.counts.tolist() == [0, 2, 0, 2]
    assert x.owner.tolist() == [1, 1, 3, 3]
    assert x.adduct.tolist() == [1, 2, 1, 2]
    np.testing.assert_allclose(x.values[0, :5], [3, 5, 2 / 3, 0.0015, np.sqrt(2.5e-6)])


def test_carrier_convention():
    neutral = 314.159265
    for key, expected in (
        ("[M+H]+", neutral + chem.MONOISOTOPIC["H"] - chem.ELECTRON),
        ("[M-H]-", neutral - chem.MONOISOTOPIC["H"] + chem.ELECTRON),
        ("[M+Cl]-", neutral + chem.MONOISOTOPIC["Cl"] + chem.ELECTRON),
        ("[M+Na]+", neutral + chem.MONOISOTOPIC["Na"] - chem.ELECTRON),
        ("[M]+", neutral - chem.ELECTRON),
        ("[M]-", neutral + chem.ELECTRON),
        ("[M+2H]2+", (neutral + 2 * chem.MONOISOTOPIC["H"] - 2 * chem.ELECTRON) / 2),
    ):
        ion = chem.parse_adduct(key)
        assert abs(ion.ion_mz(neutral) - expected) < 1e-11
        assert abs(ion.neutral_mass(expected) - neutral) < 1e-11
