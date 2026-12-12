import numpy as np
import polars as pl

from scripts.discovery.v13_scalar_minimal import current


def test_missing_is_not_a_leader_and_groups_do_not_mix():
    f = pl.DataFrame(
        dict(owner=[0, 0, 0, 1, 1], first=[1.0, 1.0, np.nan, 4.0, 5.0], second=[3.0, 2.0, 1.0, 1.0, 1.0])
    )
    v = current(f, ["first", "second"])
    np.testing.assert_allclose(v[:, 0, :], [[1, 0, 0.5], [1, 0, 0.5], [np.nan] * 3, [4, -1, 0.5], [5, 0, 1]])
    np.testing.assert_allclose(v[:, 1, 2], [1, 2 / 3, 1 / 3, 0.75, 0.75])
