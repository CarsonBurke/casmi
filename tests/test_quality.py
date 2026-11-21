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
