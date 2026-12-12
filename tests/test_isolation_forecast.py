import numpy as np
import polars as pl
import pytest

from scripts.discovery.isolation_forecast import posterior
from scripts.discovery.isolation_forecast_grade import rewards


def test_opening_not_recurrence():
    frame = pl.DataFrame(
        dict(
            key=["A", "A", "B", "B"],
            year=[1990, 1991, 1991, 1991],
            doi=["a", "b", "b", "c"],
            plant=[False] * 4,
            genera=[[]] * 4,
            formula=["CHO"] * 4,
            lotus=[True] * 4,
        )
    )
    x = posterior(frame, 1991)
    np.testing.assert_allclose(np.exp(x["slow"].to_numpy()), [2 / 6, 2 / (4 + 4 / 3)])
    with pytest.raises(ValueError, match="out of period"):
        posterior(frame, 1990)


def test_tie_credit():
    frame = pl.DataFrame(dict(formula=["A", "A", "A", "B"], score=[1.0, 1.0, 0.0, 1.0]))
    v = rewards(frame, ["score"])[:, 0]
    np.testing.assert_allclose(v[:, 0], [0.75, 0.75, 1 / 3, 1])
    np.testing.assert_allclose(v[:, 1], [0.5, 0.5, 0, 1])
    np.testing.assert_allclose(v[:, 2], [np.log(2 + np.exp(-1))] * 2 + [np.log(2 * np.e + 1), 0])
