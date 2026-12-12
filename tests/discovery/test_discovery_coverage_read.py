import numpy as np
import polars as pl
import pytest

from scripts.discovery.assembly_union import merge
from scripts.discovery.coverage_read import compare, issue, signed


def test_issue_charges_empty_and_checks_frozen_control(tmp_path):
    frame = pl.DataFrame([merge([[], [], [], []]), merge([["x"], [], [], ["a", "x"]])])
    assert issue(frame) == [[None] * 25, ["a", "x"] + [None] * 23]
    with pytest.raises(ValueError, match="union drift"):
        issue(frame.with_columns(union=pl.col("parent")))
    path = tmp_path / "source"
    path.write_text("changed")
    with pytest.raises(ValueError, match="signature"):
        signed(path, "stale")


def test_exchange_and_cluster_draws():
    old = np.array([0.0, 0.5, 0.25, 0.0])
    new = np.array([0.25, 0.0, 0.5, 0.0])
    mask = np.ones(4, bool)
    groups = np.array([0, 0, 1, 1])
    draws = np.array([[2, 0], [0, 2]])
    result = compare(old, new, mask, np.array([1, 1, 0, 0]), mask, draws, groups)
    assert result["won"] == result["lost"] == result["shared"] == 1
    assert result["remaining"] == 2
    assert result["won_rr"] + result["lost_rr"] + result["shared_rr"] == result["delta"] == 0
    assert result["rr_ci"] == pytest.approx([-0.11875, 0.11875])
    assert result["reach_ci"] == [0, 0]
