import numpy as np

from casmi.generate.formula_competition import WIDTH, competition


def test_peaks_penalize_missing_support_and_attribute_only_unique_wins():
    # Two candidates share a weak secondary peak. The stronger ion changes
    # support between the original and permuted spectra.
    evidence = np.array([[8., 2.], [0., 2.], [0., 2.], [8., 2.]], dtype=np.float32)
    args = (np.array([0, 2, 4]), np.array([0, 2]), np.array([0, 2]), np.array([0, 2]),
            np.array([[.8, .2], [.8, .2]]), np.array([2, 2]))
    result = competition(evidence, *args)
    strong = .8 ** 2 / (.8 ** 2 + .2 ** 2)
    np.testing.assert_allclose(result[:, 0], [strong, 0.])
    np.testing.assert_allclose(result[:, 2 * WIDTH], [0., strong])
    assert result[0, 1] > 0
    assert result[1, 2] < 0
    assert result[1, 4] == result[1, 5] > 0
    assert not result[:, WIDTH : 2 * WIDTH].any()


def test_singleton_menu_has_no_rival_evidence():
    evidence = np.array([[8.]], dtype=np.float32)
    result = competition(evidence, np.array([0, 1]), np.array([0, 1]), np.array([0, 1]), np.array([0]),
                         np.array([[1.]]), np.array([1]))
    assert not result.any()
