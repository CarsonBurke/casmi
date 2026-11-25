import numpy as np
import polars as pl

from casmi.chem import parse_adduct
from scripts.foundations.stage3_capacity import PPM, ion_windows, windows


def test_window_is_in_observed_ion_space_and_includes_boundaries():
    names = ["[M+Na]+", "[2M+H]+", "[M-2H]2-", "unknown"]
    neutral = 300.
    observed = [parse_adduct(name).ion_mz(neutral) for name in names[:3]]
    got = ion_windows(pl.DataFrame({"adduct": names, "precursor_mz": [*observed, 301.]}))
    for name, mz, lo, hi in zip(names[:3], observed, got["lo"][:3], got["hi"][:3], strict=True):
        ion = parse_adduct(name)
        assert np.isclose(ion.ion_mz(lo), mz * (1 - PPM * 1e-6), rtol=0., atol=1e-10)
        assert np.isclose(ion.ion_mz(hi), mz * (1 + PPM * 1e-6), rtol=0., atol=1e-10)
    assert np.isnan(got["lo"][-1])


def test_count_separates_true_formula_and_handles_no_indexed_truth():
    mass = np.array([100., 100.0001, 200.])
    size = np.array([5, 3, 12])
    group, rows = windows(mass, size, np.array([0, -1, 2]), np.array([100., 100., 199.]), np.array([100.0001, 100., 200.]))
    np.testing.assert_array_equal(group, [1, 1, 0])
    np.testing.assert_array_equal(rows, [3, 5, 0])
