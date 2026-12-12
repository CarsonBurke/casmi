import numpy as np
import pytest

from scripts.discovery.unified_inputs import sample


def test_eligibility_never_excludes_misses_and_sampling_is_order_independent():
    owners = np.array([11, 2000, 7, 29, 4, 17, 25])
    represented = (owners % 2) == 1
    ref = owners[sample(owners, represented, 3)]
    assert len(ref) == 5 and (np.diff(ref) > 0).all()
    assert {2000, 4} <= set(ref)
    ix = np.array([4, 1, 3, 2, 6, 0, 5])
    np.testing.assert_array_equal(owners[ix][sample(owners[ix], represented[ix], 3)], ref)
    with pytest.raises(ValueError):
        sample(owners, represented.astype(int), 3)
    with pytest.raises(ValueError):
        sample(owners, represented, 6)
    with pytest.raises(ValueError):
        sample(owners % 2, represented, 3)
