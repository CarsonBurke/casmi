import numpy as np
import polars as pl

from casmi.stage2_v5.features import FeatureSpec, drop_writer_features
from scripts.specworld.fit_clean_writer_formula import MONOTONE, SUFFIX, formula_features


def test_formula_relative_writer_evidence_and_dropout():
    rows = pl.DataFrame({
        "qid": [1, 1, 1, 1, 2],
        "formula": ["CH4", "CH4", "C2H6", "CH4", "CH4"],
        "from_clean_writer": [True, True, True, False, True],
        "writer_clean_source_rank": [1, 3, 2, None, 1],
        "writer_clean_canon": [-2.0, -8.0, -100.0, 0.0, -40.0],
        "writer_clean_pmi": [0.5, 2.5, -1.0, 18.0, float("inf")],
        "writer_clean_issued": [-10.0, -14.0, -37.0, -5.0, -50.0],
    })
    original = np.arange(5, dtype=np.float32)[:, None]
    base = FeatureSpec(("base",), (0,), "capped_prior", True, True)
    matrix, spec = formula_features(rows, original, base)
    assert spec.names == ("base", *SUFFIX)
    assert spec.monotone == (0, *MONOTONE)
    np.testing.assert_allclose(matrix[:, 1], [3, -3, 0, np.nan, 0])
    np.testing.assert_allclose(matrix[:, 2], [-1, 1, 0, np.nan, np.nan])
    np.testing.assert_allclose(matrix[:, 3], [2, -2, 0, np.nan, 0])
    np.testing.assert_allclose(matrix[:, 4], [np.log(2), np.log(4), np.log(3), np.nan, np.log(2)])
    np.testing.assert_array_equal(matrix[:, 5], [1, 1, 1, 0, 1])
    dropped = drop_writer_features(matrix, spec)
    np.testing.assert_array_equal(dropped[:, 0], original[:, 0])
    assert np.isnan(dropped[:, 1:]).all()
