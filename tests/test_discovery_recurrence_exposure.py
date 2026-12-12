from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery.recurrence_exposure import contrasts, exposures


def test_presence_uses_interleaved_positions_and_fixed_boundaries():
    def observation(indices, offsets):
        return SimpleNamespace(
            owners=np.array([0, 1, 2]),
            owner_offsets=np.arange(4),
            scan=np.arange(3),
            indices=np.array(indices),
            indptr=np.array(offsets),
        )

    x = observation([7, 9, 19], [0, 1, 2, 3])
    y = observation([1, 7, 65536, 9, 67584, 19, 67583, 69631], [0, 3, 5, 8])
    np.testing.assert_array_equal(
        exposures(x, y), [[True, True, False], [False, False, True], [False, True, True]]
    )
    with pytest.raises(ValueError):
        exposures(y, x)


def test_constant_paired_change_by_cluster_and_unbalanced_counts():
    owners = np.repeat(np.arange(30), 3)
    delta = np.tile([-0.5, 0.25, 0.25], 30)
    flags = np.tile(np.eye(3, dtype=bool), (30, 1))
    result = contrasts(owners, flags, delta, draws=71)
    expected = np.array([-0.5, 0.25, 0.25, 0.25, -0.125, -0.125, -0.75, 0.375, 0.375])
    np.testing.assert_allclose(result, np.repeat(expected[:, None], 3, axis=1))
