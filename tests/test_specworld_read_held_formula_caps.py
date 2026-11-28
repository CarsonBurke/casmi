import polars as pl
import pytest

from casmi import receipt
from scripts.specworld import read_held_formula_caps as readout


def test_reports_proposal_depth_on_full_query_denominator():
    queries = pl.DataFrame({"qid": [4, 9, 11], "truth_key": ["A", "B", "C"],
                            "cls": ["C1", "C2", "C3"], "pool": ["np", "pub", "pub"]})
    rows = pl.DataFrame({"qid": [4, 9, *([9] * 16)], "metric_key": ["A", "B", *map(str, range(16))],
                         "source_rank": [1, 17, *range(1, 17)]})
    result = readout._caps(queries, rows, 32).filter(pl.col("cls") == "all")
    assert result.select("cap", "queries", "reached").rows() == [(16, 3, 1), (32, 3, 2)]
    assert result["mrr25"].to_list() == pytest.approx([1 / 3, (1 + 1 / 17) / 3])
    with pytest.raises(ValueError, match="contiguous"):
        readout._caps(queries, rows.filter(pl.col("metric_key") != "0"), 32)


def test_fixed_controls_use_exact_same_cap_and_denominator(tmp_path, monkeypatch):
    queries = pl.DataFrame({"qid": [1, 2], "truth_key": ["A", "B"], "family": ["a", "b"]})
    rows = pl.DataFrame({"qid": [1, 2], "metric_key": ["A", "B"], "source_rank": [1, 3]})
    root = tmp_path / readout.ROOT
    stock = root / "matched-formula-stack/held/h1-k128/slate"
    legacy = root / readout.PARTS["h1"][1] / "score"
    stock.mkdir(parents=True)
    legacy.mkdir(parents=True)
    rows.write_parquet(stock / "slate.parquet")
    rows.filter(pl.col("qid") == 2).with_columns(source_rank=pl.lit(1)).write_parquet(legacy / "nominations.parquet")
    stock_digest = receipt.file_digest(stock / "slate.parquet")
    legacy_digest = receipt.file_digest(legacy / "nominations.parquet")
    receipt.write(stock / "manifest.json", {"panel": "h1-k128", "policy": readout.POLICY, "limit": 3, "queries": 2,
                                             "outputs": {"slate.parquet": stock_digest}})
    receipt.write(legacy / "nomination.json", {"limit": 3, "queries": 2, "nominations": legacy_digest})
    monkeypatch.setitem(readout.FIXED_CONTROLS, "h1-k128",
                        ("h1", receipt.file_digest(stock / "manifest.json")["sha256"]))
    monkeypatch.setitem(readout.NOMINATION_SHA, "h1", receipt.file_digest(legacy / "nomination.json")["sha256"])
    candidate = rows.filter(pl.col("source_rank") <= 2)
    paired = readout._fixed_hedge_report(tmp_path, "h1-k128", queries, candidate, 2)
    metrics = paired["report"]["plain"]["metrics"]
    assert metrics["candidate_recall"]["estimate"] == metrics["old_picker_top3_recall"]["estimate"] == .5
    assert metrics["legacy_first_formula_gained_truth"]["estimate"] == .5
    assert metrics["legacy_first_formula_lost_truth"]["estimate"] == .5
