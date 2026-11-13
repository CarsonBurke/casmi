"""Fixed-gate profile numerical definitions and no missingness-leak export contract."""

import numpy as np
import polars as pl
import pytest

from casmi.studies.gate_profile import COLUMNS, EPS, neutralize, prepare, profile, standalone


def test_profile_matches_stable_definition_and_squared_weight_normalization():
    d = np.array([-np.inf, -100, -2, 0, 3, 100], dtype=np.float32)
    w = np.array([0.1, 0.05, 0.2, 0.3, 0.15, 0.2])
    got = profile(d, w, np.array([0, 0]), np.array([0, 0]), np.array([6, 0]))
    ll = np.logaddexp(np.log(EPS[:, None]), np.log1p(-EPS[:, None]) + d)
    np.testing.assert_allclose(got[0, :5], ll @ w)
    np.testing.assert_allclose(got[0, 5], (ll[0] - ll[4]) @ w)
    np.testing.assert_allclose(got[0, 6], w @ np.exp(np.log(0.75) + d - ll[2]) / w.sum())
    np.testing.assert_allclose(got[0, 7], ll[2] @ (w * w) * w.sum() / (w * w).sum())
    assert np.isnan(got[1]).all()


def test_neutralize_centers_supported_rows_and_fills_unknown_at_query_mean():
    raw = pl.DataFrame({"qid": [0, 0, 0, 1], "ik14": ["a", "b", "c", "d"],
                        **{c: [1.0, None, 3.0, 2.0] for c in COLUMNS}})
    out, bad = neutralize(raw, pl.Series([True, False, True, True]))
    assert bad == [0]
    assert out.select(COLUMNS).rows() == [(-1.0,) * len(COLUMNS), (0.0,) * len(COLUMNS),
                                          (1.0,) * len(COLUMNS), (0.0,) * len(COLUMNS)]
    strict, _ = neutralize(raw, pl.Series([True, False, True, True]), strict=True)
    assert strict.select(COLUMNS).rows() == [(0.0,) * len(COLUMNS)] * 3 + [(2.0,) * len(COLUMNS)]


def test_prepare_rejects_duplicate_keys_and_misaligned_peak_layouts():
    s = pl.DataFrame({"qid": [0], "ik14": ["a"]}, schema={"qid": pl.UInt32, "ik14": pl.String})
    c = s.with_columns(peak_off=pl.lit(0), n_peaks=pl.lit(2))
    q = pl.DataFrame({"qid": [0], "peak_off": [0], "n_peaks": [1]})
    with pytest.raises(ValueError, match="counts differ"):
        prepare(s, c, q)
    with pytest.raises(ValueError, match="repeats a key"):
        prepare(s, pl.concat([c, c]), q)


def test_standalone_uses_expected_ties_and_includes_singletons():
    t = pl.DataFrame({"qid": [0, 0, 1, 2], "formula": ["A", "A", "B", "C"],
                      "is_true": [True, False, True, False], "x": [1.0, 1.0, 3.0, 4.0]})
    meta = pl.DataFrame({"qid": [0, 1, 2], "pool": ["np"] * 3, "cls": ["C1"] * 3})
    out = standalone(t, ["x"], meta)["x"]["all"]
    assert out["n"] == 2
    assert out["rr25"] == pytest.approx((0.75 + 1) / 2)
    assert out["top1"] == pytest.approx((0.5 + 1) / 2)
