import numpy as np
import polars as pl
import pytest

from scripts.kaggle import board_forecast


def test_forecast_weights_change_using_chemistry_cells(monkeypatch):
    panel = pl.DataFrame(
        [(i, p, a) for i, (p, a) in enumerate(board_forecast.CELL_KEYS)],
        schema=["qid", "pool", "absent"],
        orient="row",
    )
    ranks = panel.select("qid").with_columns(
        pl.lit(0.0).alias("control_rr"),
        pl.Series("candidate_rr", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )

    def sample(_reads, _cell, n, _rng, *, include_floor):
        assert not include_floor
        return {
            "loglik": np.zeros(n),
            "derived": {
                "w_pub": np.full(n, 0.8),
                "w_np": np.full(n, 0.1),
                "e_w_e180": np.full(n, 0.1),
                "a": np.full(n, 0.25),
            },
        }

    monkeypatch.setattr(board_forecast, "cells", lambda _rows: ())
    monkeypatch.setattr(board_forecast, "sample", sample)
    report, weights = board_forecast.forecast(panel, ranks, 0.518, resamples=1, draws=600)
    assert weights["weight"].sum() == pytest.approx(1.0)
    assert weights["weight"][0] == pytest.approx(0.20)
    assert report["unweighted_dev_delta"] == pytest.approx(1 / 6)
    assert report["chemistry_weighted_dev_delta_p05_p50_p95"] == pytest.approx([0.20] * 3)
    assert report["board_delta_at_historical_transfer"]["0.25"] == pytest.approx(1 / 24)
    with pytest.raises(ValueError, match="roster"):
        board_forecast.forecast(panel, ranks.head(5), 0.518)
