import polars as pl

from scripts.modifinder_align.read import _spearman


def test_swap_correlation_requires_variation_in_both_lanes():
    common = pl.DataFrame({
        "qid": [1] * 11 + [2] * 3,
        "site": [float(i) for i in range(11)] + [1., 2., 3.],
        "perm_site": [0.] * 11 + [3., 2., 1.],
    })
    result = _spearman(common, "site")
    assert result["queries_with_finite_rows"] == 2
    assert result["usable_queries"] == 1
    assert abs(result["median_rho"] + 1.) < 1.e-12
