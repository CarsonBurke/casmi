import numpy as np
import polars as pl

from casmi.aligned.f0_centre import F0_FIELDS, f0_channel
from scripts.rerank.f0_centre import fit_centres, formula_family
from scripts.rerank.f0_centre_read import slots


def test_centres_shrink_as_readable_background_decreases():
    groups = pl.DataFrame({
        "sid": [1, 1, 2, 3], "formula": ["C2H6O", "C2H6O", "C3H8O", "C4H10O"], "adduct_id": [0] * 4,
        "spectrum_row": [0, 1, 0, 1],
    })
    scores = groups.select("sid", "spectrum_row").with_columns(f0_ll=pl.Series([-2.0, -4.0, -1.0, None]))
    result = fit_centres(groups, scores).sort("sid")
    assert formula_family("C2H6O") == formula_family("C3H8O")
    assert result["n_read"].to_list() == [2, 1, 0]
    np.testing.assert_allclose(result["centre"], [-2.5, -5 / 3, -2.0])


def test_f0_channel_retains_raw_on_uncovered_centre(tmp_path):
    keys = pl.DataFrame({"qid": [1, 2], "drawing_id": [7, 4]})
    feature = keys.head(1).with_columns(**{f: pl.lit(v) for f, v in zip(F0_FIELDS, [-2., 0., 0., 0., 0.], strict=True)})
    path = tmp_path / "features.parquet"
    feature.write_parquet(path)
    np.testing.assert_array_equal(f0_channel(path, keys).x, [[-2., 0., 0., 0., 0., 1.], [0.] * 6])
    np.testing.assert_array_equal(f0_channel(path, keys, centred=False).x, f0_channel(path, keys).x)


def test_frontier_rerank_respects_w1_formula_slots():
    listed = pl.DataFrame({"qid": [1] * 4, "drawing_id": [8, 3, 4, 9], "formula": ["A", "B", "A", "A"],
                           "w1": [-1, -2, -3, -4]})
    features = pl.DataFrame({"qid": [1] * 3, "drawing_id": [8, 4, 9], "f0_raw": [1., 2., 6.],
                             "f0_centre": [0., 3., 0.], "f0_centre_views": [1., 1., .5]})
    result = slots(listed, features)
    assert result["raw"].to_list() == [-3, -2, -1, -4]
    assert result["centred"].to_list() == [-1, -2, -3, -4]
    tied = slots(listed, features.with_columns(f0_raw=pl.lit(1.0)))
    assert tied["raw"].to_list() == [-1, -2, -3, -4]
