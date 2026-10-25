"""Metric contracts for the frozen ranking callback; no model CPU inference."""
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.forward.ranking import CELLS, query_ranks, ranking_metrics


def fixture():
    queries = pl.DataFrame({"qid": range(4), "cell": CELLS, "metric_key": ["truth"] * 4})
    candidates = pl.DataFrame({"qid": [0, 0, 0, 1, 2, 3],
                               "metric_key": ["decoy", "decoy", "truth", "other", "truth", "truth"]})
    scores = np.array([3., 2., 1., 1., np.nan, 1.])
    return queries, candidates, scores


def test_missing_invalid_and_duplicate_candidates():
    queries, candidates, scores = fixture()
    result = ranking_metrics(queries, candidates, scores)
    assert result["ranking/npC2/mrr25"] == .5  # duplicate decoy occupies one rank
    assert result["ranking/npC3/missing_truth"] == 1
    assert result["ranking/pubC2/unusable_truth"] == 1
    assert result["ranking/pubC3/top1"] == 1
    assert result["ranking_macro_mrr25"] == .375
    assert result["ranking_macro_top1"] == .25
    assert result["ranking/nonfinite_candidates"] == 1
    assert query_ranks(queries, candidates, scores)["rr25"].to_list() == [.5, 0., 0., 1.]


def test_ties_use_fixed_candidate_order_and_cutoff_25():
    queries, candidates, scores = fixture()
    scores[0] = scores[2]  # decoy precedes truth
    assert ranking_metrics(queries, candidates, scores)["ranking/npC2/mrr25"] == .5
    extra = pl.DataFrame({"qid": [0] * 25, "metric_key": [f"d{i}" for i in range(25)]})
    candidates = pl.concat([extra, candidates])
    scores = np.r_[np.full(25, 10.), scores]
    assert ranking_metrics(queries, candidates, scores)["ranking/npC2/mrr25"] == 0


def test_empty_cell_and_misaligned_scores_fail():
    queries, candidates, scores = fixture()
    with pytest.raises(ValueError, match="length mismatch"):
        ranking_metrics(queries, candidates, scores[:-1])
    with pytest.raises(ValueError, match="cell pubC3 is empty"):
        ranking_metrics(queries.head(3), candidates, scores)


def test_paired_summary_uses_equal_cells_and_checks_identities():
    # Scripts are source-tree entry points, not an installed package. Loading the
    # file also works with the pytest console entry point, whose sys.path does
    # not include the repository root.
    path = Path(__file__).parents[1] / "scripts/fcp/summarize.py"
    spec = importlib.util.spec_from_file_location("fcp_summarize", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    summarize = module.summarize

    rows = []
    for i, cell in enumerate(CELLS):
        for j in range(1 if i < 2 else 3):
            rows.append({"qid": i * 10 + j, "cell": cell, "rr25": 0., "top1": 0.,
                         "missing_truth": False, "unusable_truth": False, "invalid_truth": False})
    control = pl.DataFrame(rows)
    query = control.with_columns(pl.when(pl.col("cell") == "npC2").then(1.).otherwise(0.).alias("rr25"))
    result = summarize(control, query, replicates=32)
    assert result["aggregates"]["macro"]["mrr25"]["delta"] == .25
    assert result["aggregates"]["macro"]["mrr25"]["paired_90pct_interval"] == [.25, .25]
    assert result["continuation_gate"]["passes"]
    assert result["per_cell"]["npC2"]["rescues"] == 1
    with pytest.raises(ValueError, match="identities"):
        summarize(control, query.with_columns((pl.col("qid") + 1).alias("qid")), replicates=32)
