"""The columnwise guard retains the original dense comparison's value semantics."""

import numpy as np
import polars as pl
import pytest

from casmi.studies.poe import assert_clearing_unchanged


def dense_guard(asis, cleared, names, is_true):
    left = asis.select(names).with_columns(pl.all().cast(pl.Float64)).fill_null(-1e300).fill_nan(-1e300).to_numpy()
    right = cleared.select(names).with_columns(pl.all().cast(pl.Float64)).fill_null(-1e300).fill_nan(-1e300).to_numpy()
    assert not (left != right)[~is_true.to_numpy()].any(), "clearing changed a non-truth row's features"


@pytest.mark.parametrize(("left", "right", "left_type", "right_type", "changed"), [
    (None, np.nan, pl.Float64, pl.Float64, False),
    (None, -1e300, pl.Float64, pl.Float64, False),
    (np.nan, -1e300, pl.Float64, pl.Float64, False),
    (-1e300, None, pl.Float64, pl.Float64, False),
    (None, 0., pl.Float64, pl.Float64, True),
    (np.nan, np.inf, pl.Float64, pl.Float64, True),
    (np.inf, np.inf, pl.Float64, pl.Float64, False),
    (-np.inf, -np.inf, pl.Float64, pl.Float64, False),
    (np.inf, -np.inf, pl.Float64, pl.Float64, True),
    (-0., 0., pl.Float64, pl.Float64, False),
    (True, 1., pl.Boolean, pl.Float64, False),
    (False, 0, pl.Boolean, pl.Int64, False),
    (True, 0., pl.Boolean, pl.Float64, True),
    (None, np.nan, pl.Boolean, pl.Float64, False),
    (2**53, 2**53 + 1, pl.UInt64, pl.UInt64, False),
    (2**53, 2**53 + 2, pl.UInt64, pl.UInt64, True),
    (np.nan, -1e300, pl.Float32, pl.Float64, False),
    ("1.0", True, pl.String, pl.Boolean, False),
])
def test_special_values_match_dense_guard(left, right, left_type, right_type, changed):
    asis = pl.DataFrame({"x": pl.Series([left], dtype=left_type)})
    cleared = pl.DataFrame({"x": pl.Series([right], dtype=right_type)})
    truth = pl.Series([False])
    for guard in (dense_guard, assert_clearing_unchanged):
        if changed:
            with pytest.raises(AssertionError, match="clearing changed a non-truth row"):
                guard(asis, cleared, ["x"], truth)
        else:
            guard(asis, cleared, ["x"], truth)


def test_true_only_changes_are_ignored_across_mixed_columns():
    asis = pl.DataFrame({"score": [None, np.nan, np.inf, -1e300],
                         "flag": pl.Series([True, False, None, False], dtype=pl.Boolean),
                         "count": pl.Series([2**53, 3, 4, 5], dtype=pl.UInt64)})
    cleared = pl.DataFrame({"score": [np.nan, -np.inf, 42., None], "flag": [1., 10., 27., 0.],
                            "count": pl.Series([2**53 + 1, 999, 888, 5], dtype=pl.UInt64)})
    truth = pl.Series([False, True, True, False])
    for guard in (dense_guard, assert_clearing_unchanged):
        guard(asis, cleared, asis.columns, truth)
        bad = cleared.with_columns(pl.when(pl.int_range(0, pl.len()) == 3).then(7.).otherwise(pl.col("score")).alias("score"))
        with pytest.raises(AssertionError):
            guard(asis, bad, asis.columns, truth)


def test_all_true_and_empty_tables_match_dense_guard():
    asis, cleared = pl.DataFrame({"x": [0., 1.]}), pl.DataFrame({"x": [3., 4.]})
    for guard in (dense_guard, assert_clearing_unchanged):
        guard(asis, cleared, ["x"], pl.Series([True, True]))
        guard(asis.head(0), cleared.head(0), ["x"], pl.Series([], dtype=pl.Boolean))


def test_strict_casts_still_check_truth_rows_after_an_earlier_difference():
    asis = pl.DataFrame({"changed": [1., 2.], "later": ["1", "2"]})
    cleared = pl.DataFrame({"changed": [9., 2.], "later": ["1", "not a number"]})
    truth = pl.Series([False, True])
    for guard in (dense_guard, assert_clearing_unchanged):
        with pytest.raises(pl.exceptions.InvalidOperationError):
            guard(asis, cleared, asis.columns, truth)


@pytest.mark.parametrize("bad_value", [False, True])
@pytest.mark.filterwarnings("ignore:Bitwise inversion .* on bool is deprecated:DeprecationWarning")
def test_nullable_truth_mask_is_rejected_after_strict_casts(bad_value):
    asis = pl.DataFrame({"x": ["1", "2"]})
    cleared = pl.DataFrame({"x": ["1", "bad" if bad_value else "2"]})
    truth = pl.Series([False, None], dtype=pl.Boolean)
    error = pl.exceptions.InvalidOperationError if bad_value else TypeError
    for guard in (dense_guard, assert_clearing_unchanged):
        with pytest.raises(error):
            guard(asis, cleared, ["x"], truth)


def test_columnwise_guard_never_converts_frames_or_series_to_numpy(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("guard attempted a NumPy conversion")

    asis = pl.DataFrame({"x": [None, 1.], "flag": [True, False]})
    cleared = pl.DataFrame({"x": [np.nan, 2.], "flag": [True, True]})
    monkeypatch.setattr(pl.DataFrame, "to_numpy", forbidden)
    monkeypatch.setattr(pl.Series, "to_numpy", forbidden)
    assert_clearing_unchanged(asis, cleared, asis.columns, pl.Series([False, True]))
