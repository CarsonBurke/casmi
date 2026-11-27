import polars as pl

from scripts.forward_v3.distribution_report import LL, ll_plus, with_combined


def test_constant_readout_keeps_native_scores_and_unsupported_rows():
    frame = pl.DataFrame({"bag_id": [0, 0, 0, 1, 1, 1], LL: [-3., -8., None, -3., -8., None],
                          "feature": [0., 0., None, 2., 1., None]})
    actual = with_combined(frame, ("feature",))[ll_plus("feature")].to_list()
    assert actual == [-3., -8., None, 1.5, -1.5, None]
