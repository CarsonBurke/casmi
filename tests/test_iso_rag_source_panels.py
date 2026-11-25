from pathlib import Path

import polars as pl
import pytest

from casmi import receipt
from scripts.iso_rag.source_panels import PanelInputs, rank_dispositions


def test_ranking_dispositions_keep_latest_reach_separate():
    frame = pl.DataFrame({
        "nomination_reached": [True, True, True, True],
        "ranking_reached": [False, True, True, True],
        "ranking_truth_scored": [False, False, True, True],
        "ranking_expected_rr25": [0., 0., 0., .02],
    })
    result = rank_dispositions(frame)
    assert result["rank_disposition"].to_list() == [
        "omitted_from_ranked_slate", "truth_unscored", "truth_scored_outside_top25", "expected_top25_credit",
    ]
    assert result["nomination_reached"].all()
    with pytest.raises(ValueError, match="inconsistent filed ranking"):
        rank_dispositions(frame.with_columns(pl.lit(True).alias("ranking_truth_scored")))


def test_panel_table_requires_frozen_file_bytes(tmp_path):
    file = tmp_path / "bags.parquet"
    pl.DataFrame({"qid": [1]}).write_parquet(file)
    manifest = {"outputs": {file.name: receipt.file_digest(file) | {"path": str(file)}}}
    assert PanelInputs(tmp_path).table(Path("."), manifest, file.name)["qid"].item() == 1

    pl.DataFrame({"qid": [2]}).write_parquet(file)
    with pytest.raises(ValueError, match="panel audit input changed"):
        PanelInputs(tmp_path).table(Path("."), manifest, file.name)
