import numpy as np
import polars as pl
import pytest

from scripts.kaggle.board_forecast import CELL_KEYS
from scripts.kaggle.protocol_panel import BANDS, BLOCKS, evaluate, mixtures


def test_host_median_and_reference_mix_have_distinct_weights():
    visible = np.array([0.75, 0.25, 0])
    proxy, host, vertices = mixtures(np.arange(1, 7, dtype=float), visible)
    assert proxy.reshape(2, 3).sum(axis=0) == pytest.approx(visible)
    assert host.reshape(2, 3).sum(axis=1) == pytest.approx([0.18, 0.82])
    assert host.reshape(2, 3)[:, 0].sum() == pytest.approx(0.5)
    assert vertices.shape == (18, 6)
    assert vertices.sum(axis=1) == pytest.approx(np.ones(18))


def test_positive_visible_replay_cannot_hide_a_mass_reversal():
    panel = pl.DataFrame([
        {"pool": pool, "absent": absent, "c1": c1, "band": band, "family": family,
         "instrument": ["timstof"], "weight": 1.0}
        for pool, absent in CELL_KEYS for c1, band in BLOCKS for family in range(12)
    ]).with_row_index("qid")
    ranks = panel.select("qid", control_rr=pl.lit(0.4), candidate_rr=pl.lit(0.5))
    visible = np.array([0.9, 0.1, 0])
    assert evaluate(panel, ranks, visible, draws=128)["panel_gate_pass"]
    null = ranks.with_columns(candidate_rr=pl.lit(0.4))
    assert not evaluate(panel, null, visible, draws=128)["panel_gate_pass"]
    reversal = ranks.join(panel.select("qid", "band"), on="qid").with_columns(
        candidate_rr=pl.when(pl.col("band") == BANDS[2]).then(0.3).otherwise(0.5)
    )
    result = evaluate(panel, reversal, visible, draws=128)
    assert result["placeholder_scenario_ci95"][0] > 0
    assert result["mixture_ci95_envelope"][0] < 0
    assert not result["panel_gate_pass"]
