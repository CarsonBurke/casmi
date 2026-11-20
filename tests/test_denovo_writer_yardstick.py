import polars as pl

from scripts.denovo.writer_yardstick import evaluate, remove_deleted_stock


def test_c3_mask_and_independent_ranks_with_incomplete_rivals():
    panel = pl.DataFrame({"qid": [1, 2, 3], "key": ["truth", "truth", "truth"], "cls": ["C3", "C2", "C3"]})
    cols = ["qid", "metric_key", "drawing", "f0"]
    stock = pl.DataFrame([
        (1, "truth", "other_formula_alias", 100.), (1, "aaa", "stock", 4.),
        (1, "zzz", "stock", None), (2, "truth", "stock", 1.), (2, "aaa", "stock", 4.),
    ], schema=cols, orient="row")
    writes = pl.DataFrame([
        (1, "truth", "actual_write", 4.), (2, "truth", "writer_alt", 5.), (3, "truth", "unknown", None),
    ], schema=cols, orient="row")
    stock = remove_deleted_stock(stock, panel)
    assert stock.filter(pl.col("metric_key") == "truth")["qid"].to_list() == [2]
    result = evaluate(panel, stock, writes)
    assert result["reach512"].to_list() == [True, True, True]
    assert result["writer_rank_best"].to_list() == [1, 1, None]
    assert result["mixed_rank_best"].to_list() == [2, 2, None]
    assert result["mixed_rank_worst"].to_list() == [3, 2, None]
    assert result["mixed_top25_worst"].to_list() == [True, True, False]


def test_external_arm_counts_only_signed_draws_and_complete_f_views(tmp_path):
    import json
    from hashlib import sha256

    import pytest

    from scripts.denovo.td_decode import digest
    from scripts.denovo.writer_yardstick import read_external

    arm = tmp_path / "arm"
    arm.mkdir()
    panel = pl.DataFrame({"qid": [1, 2]})
    panel.write_parquet(tmp_path / "panel.parquet")
    panel.write_parquet(tmp_path / "stock.parquet")
    panel.with_columns(expected_views=pl.lit(2)).write_parquet(tmp_path / "bags.parquet")
    panel.with_columns(draws=pl.Series([512, 0])).write_parquet(arm / "draws.parquet")
    drawing = sha256(b"CO").hexdigest()
    writes = pl.DataFrame({"qid": [1], "metric_key": ["A"], "drawing": [drawing], "smiles": ["CO"],
                           "formula": ["CH4O"], "proposal_rank": [1]})
    writes.write_parquet(arm / "writes.parquet")
    f = writes.select("qid", "drawing", "metric_key").with_columns(
        f0=pl.lit(2.), n_views=pl.lit(2), n_scored=pl.lit(1),
    )
    f.write_parquet(arm / "f0.parquet")
    manifest = {
        "draw_budget": 512, "judge_binding_sha256": "judge", "panel_sha256": digest(tmp_path / "panel.parquet"),
        "stock_sha256": digest(tmp_path / "stock.parquet"), "bags_sha256": digest(tmp_path / "bags.parquet"),
        "exact_key_mask_applied": True, "judge_used_in_generation": False, "generator_checkpoint_sha256": "writer",
        "files": {name: digest(arm / name) for name in ("draws.parquet", "writes.parquet", "f0.parquet")},
    }
    binding = arm / "binding.json"
    binding.write_text(json.dumps(manifest))
    assert read_external(panel, tmp_path, arm, "judge")["f0"].to_list() == [None]
    f.with_columns(n_scored=pl.lit(2)).write_parquet(arm / "f0.parquet")
    with pytest.raises(ValueError, match="do not match"):
        read_external(panel, tmp_path, arm, "judge")
    manifest["files"]["f0.parquet"] = digest(arm / "f0.parquet")
    binding.write_text(json.dumps(manifest))
    assert read_external(panel, tmp_path, arm, "judge")["f0"].to_list() == [2.]
