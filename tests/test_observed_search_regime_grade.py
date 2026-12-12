import numpy as np
import pytest

from scripts.discovery import observed_search_regime_grade as grade


def test_missing_branch_is_not_last_branch():
    slots = np.array([0, 1, -1])
    branches = np.array([[12.0, 0.75, 0.125], [0.1, 0.125, 0.875]])
    result = grade.responsibilities(slots, branches)
    assert result == dict(n=2, carrier=0.875, isotope=1.0, carrier_majority=1, isotope_majority=1)
    with pytest.raises(ValueError, match="invalid prior"):
        grade.responsibilities(slots, branches * 2)


def test_empty_owner_has_no_polarity():
    actual = grade.polarities(np.array([1, 0, 2, 1]), np.array([1, 0, 1, 0]), ("[M+H]+", "[M-H]-"))
    assert actual["positive_only"].tolist() == [False, False, False, True]
    assert actual["negative_only"].tolist() == [True, False, False, False]
    assert actual["mixed_sign"].tolist() == [False, False, True, False]
