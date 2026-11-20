import numpy as np
import polars as pl

from casmi.aligned.f0_centre import F0_FIELDS, f0_channel
from scripts.rerank.f0_centre import fit_centres, formula_family, with_frontier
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
    left = np.exp([-2., -4.]).mean()
    right = np.exp(-1.)
    prior = (left + right) / 2
    expected = np.log([(2 * left + 2 * prior) / 4, (right + 2 * prior) / 3, prior])
    np.testing.assert_allclose(fit_centres(groups, scores, beta=1.).sort("sid")["centre"], expected)


def test_every_judge_arm_sees_frontier_even_without_f0(tmp_path):
    keys = pl.DataFrame({"qid": [1, 2, 2], "drawing_id": [7, 4, 5]})
    score = keys.head(1).with_columns(**{
        f: pl.lit(v) for f, v in zip(F0_FIELDS[:-1], [-2., -3., 1., 3., 1.], strict=True)
    })
    choice = keys.head(2)
    path = tmp_path / "features.parquet"
    with_frontier(keys, score, choice).write_parquet(path)
    centred = f0_channel(path, keys).x.numpy()
    raw = f0_channel(path, keys, centred=False).x.numpy()
    baseline = f0_channel(path, keys, frontier_only=True).x.numpy()
    for arm in (centred, raw, baseline):
        np.testing.assert_array_equal(arm[:, 5], [1., 1., 0.])
    np.testing.assert_array_equal(centred[1], [0., 0., 0., 0., 0., 1., 0., 1.])
    np.testing.assert_array_equal(raw[0], [-2., 0., 1., 3., 1., 1., 1., 1.])
    np.testing.assert_array_equal(baseline[0], [0., 0., 0., 0., 0., 1., 0., 1.])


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
