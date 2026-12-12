from types import SimpleNamespace

import numpy as np

from scripts.forward_v3.distribution_pool import curve_agreement, slate_mass


def test_slate_mass_uses_each_acquisition_and_query_separately():
    bags = np.array([4, 4, 4, 4, 5])
    scans = np.array([1, 1, 2, 2, 1])
    cells = np.array([0, 1, 0, 1, 2])
    mass = np.exp([-1.0, -3.0, -2.0, -1.0, -6.0])
    pooled = slate_mass(bags, scans, mass, cells, np.array([2, 2, 1]), n_scans=3)
    np.testing.assert_allclose(pooled, [0., 0., 0.], atol=1e-14)


def test_ce_agreement_compares_slope_within_acquisition_and_ignores_missing_energy():
    spectra = SimpleNamespace(
        ce=np.array([[10., np.nan], [30., np.nan], [30., np.nan], [np.nan, np.nan]]),
        adduct_id=np.array([0, 0, 1, 0]),
        domain_id=np.zeros(4),
        lib_id=np.zeros(4),
    )
    scans = np.tile(np.arange(4), 2)
    cells = np.repeat(np.arange(2), 4)
    observed = np.tile([.8, .4, .1, .0], 2)
    predicted = np.array([.85, .45, .9, .8, .4, .8, .9, .8])
    values, coverage = curve_agreement(spectra, scans, cells, [4, 4], observed, predicted)
    np.testing.assert_allclose(values, [0., -.4], atol=1e-14)
    assert coverage == {"single_positive_scans": 3, "eligible_groups": 2, "eligible_rows": 2}
