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


def test_known_first_anchor_keeps_gross_and_displacement_in_the_correct_direction():
    import pytest

    from scripts.denovo.writer_yardstick import known_first_components

    components = known_first_components(.023, .013, .010)
    assert components["gross_C3_writing_credit"] == .023
    assert components["present_truth_displacement"] == .013
    assert components["w1_minus_known_first"] == pytest.approx(.010)
    assert components["known_first_minus_w1"] == pytest.approx(-.010)
    assert components["residual_w1_minus_known_first"] == pytest.approx(0.)


def test_writer_transport_applies_the_same_mix_to_credit_and_present_truth_loss():
    import pytest

    from scripts.denovo.writer_yardstick import offline_components, transport_deltas

    rows = pl.DataFrame({
        "qid": [1, 2, 3], "cls": ["C3", "C2", "C2"], "band": ["below_0.7"] * 3,
        "judge_weight": [.4, .3, .3], "pool": ["pub"] * 3,
        "stock_rr_best": [0., 1., .5], "stock_rr_worst": [0., 1., .5],
        "mixed_rr_best": [.5, .5, .5], "mixed_rr_worst": [.5, .5, .5],
    })
    reference = rows.select(
        "qid", mixed_rr_best=pl.col("stock_rr_best"), mixed_rr_worst=pl.col("stock_rr_worst"),
    )
    calibration = {"scenarios": [{
        "mix": "fixture", "assumed_hidden_absent_share": .4, "w1_effective_weight": .2,
        "w0_effective_weight": .3, "transfer_valid_under_attenuation": True,
    }]}
    standalone = offline_components(rows)
    assert standalone["gross_C3_writing_credit_by_band"]["below_0.7"]["lower"] == .5
    assert standalone["present_truth_displacement"]["upper"] == .25
    projections = transport_deltas(rows, reference, calibration)
    assert projections["primary_public_C3_below_0.7"]["uniform_C3_writer_rr_delta"]["lower"] == .5
    contrast = projections["below_0.7"]["conditional_transport"][0]
    assert contrast["present_truth_displacement"]["upper"] == .15
    assert contrast["under_known_first_transfer"]["gross_C3_writer_credit_delta"]["lower"] == .10
    assert contrast["under_known_first_transfer"]["net_rr_delta"]["lower"] == pytest.approx(-.05)
    assert contrast["under_W0_transfer"]["net_rr_delta"]["upper"] == pytest.approx(0.)



def test_zero_native_weight_source_contributes_only_to_uniform_read():
    from scripts.denovo.writer_yardstick import decision_cell

    e180 = pl.DataFrame({"judge_weight": [0., 0.], "hit": [True, False]})
    read = decision_cell(e180, ("hit",))
    assert read["uniform"]["hit"] == .5
    assert read["native_conditional"]["hit"] is None
    assert read["native_full_contribution"]["hit"] == 0.
    assert read["native_ESS"] is None
