"""Expanded-list evaluation preserves controls and separates support from ranking."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.studies.chimera_evaluate import (
    append_candidates,
    apply_readout_tables,
    bindings,
    fit_command,
    ranking_cohorts,
    retain_provenance,
    support_report,
    support_table,
    truth_registry,
    validate_readout_receipt,
    verify_bindings,
)
from casmi.studies.refactor_eval import ROUTE_DROP


def key(s):
    return s.ljust(14, "X")


@pytest.fixture
def data():
    short = pl.DataFrame({
        "qid": [0, 0, 1, 2, 3], "ik14": [key(s) for s in ("a", "b", "T1", "T2", "T3")],
        "smiles": ["C", "CC", "CCC", "CCCC", "CCCCC"], "formula": ["A", "A", "B", "C", "D"],
        "mono": [100., 100., 200., 300., 400.], "query_mass": [100., 100., 200., 300., 400.],
        "generated": [False, False, True, False, False], "edit_kind": [None, None, "attach", None, None],
        "is_true": [False, False, True, True, True], "fwd_ll": [1., 2., 3., 4., 5.],
        "fwd_readout": [1., 2., 3., 4., 5.], "rank_score": [1., 2., 3., 4., 5.],
        "rank_score_non_np": [1., 2., 3., 4., 5.],
    }, schema_overrides={"qid": pl.UInt32})
    new = pl.DataFrame({
        "qid": [0, 0, 1], "ik14": [key(s) for s in ("T0", "new0", "new1")],
        "smiles": ["CO", "CN", "CCO"], "formula": ["A", "A", "B"],
        "mono": [100., 100., 200.], "query_mass": [100., 100., 200.],
        "generated": [True, True, True], "edit_kind": [None, None, None], "fwd_ll": [2., 1., 4.],
    }, schema_overrides={"qid": pl.UInt32, "edit_kind": pl.String})
    ids = new.select("qid", "ik14").with_columns(pl.Series("metric_key", [key(s) for s in ("T0", "N0", "N1")]))
    truth = pl.DataFrame({
        "qid": [0, 1, 2, 3], "pool": ["np", "pub", "pub", "np"],
        "cls": ["C3", "C3", "C2", "C1"], "truth_ik14": [key(f"T{i}") for i in range(4)],
        "truth_key": [key(f"T{i}") for i in range(4)],
    }, schema_overrides={"qid": pl.UInt32})
    admitted = new.select("qid", "ik14", "smiles", "formula", "mono", "query_mass")
    old_ids = pl.DataFrame(schema={"qid": pl.UInt32, "ik14": pl.String, "metric_key": pl.String})
    q = truth.select("qid", "pool", "cls").with_columns(wh=pl.Series([.2, .2, .4, .2]), nbin=pl.lit("test"))
    return short, new, ids, truth, admitted, old_ids, q


def test_append_preserves_original_values_and_labels_only_generated_rows(data):
    short, new, ids, truth, admitted, old_ids, q = data
    expanded, labelled = append_candidates(short, new, ids, truth, admitted, old_ids)
    assert expanded.schema == short.schema
    assert expanded.head(short.height).equals(short)
    appended = expanded.tail(new.height)
    assert appended["is_true"].to_list() == [True, False, False]
    assert appended["rank_score"].to_list() == [-np.inf] * new.height
    assert appended["rank_score_non_np"].to_list() == [-np.inf] * new.height
    assert appended["fwd_readout"].null_count() == new.height
    assert labelled["metric_key"].to_list() == ids["metric_key"].to_list()
    info = support_table(short, expanded, truth, q)
    report = support_report(info)
    assert report["all_queries"]["old_metric_recall"] == .75
    assert report["all_queries"]["expanded_metric_recall"] == 1.
    assert report["eligible_C3"]["newly_reached"] == 1
    assert report["oracle_mrr"]["delta"] == pytest.approx(.2)


def test_only_previously_admitted_representations_can_be_added(data):
    short, new, ids, truth, admitted, old_ids, _ = data
    changed = new.with_columns(pl.when(pl.col("ik14") == key("T0")).then(pl.lit("wrong"))
                               .otherwise(pl.col("smiles")).alias("smiles"))
    with pytest.raises(ValueError, match="representation"):
        append_candidates(short, changed, ids, truth, admitted, old_ids)
    with pytest.raises(ValueError, match="not actually admitted"):
        append_candidates(short, new, ids, truth, admitted.head(2), old_ids)
    with pytest.raises(ValueError, match="owned"):
        append_candidates(short, new.with_columns(is_true=pl.lit(False)), ids, truth, admitted, old_ids)
    for column in ("smiles", "formula", "mono", "query_mass"):
        with pytest.raises(ValueError, match="core structure"):
            append_candidates(short, new.with_columns(pl.lit(None, dtype=new.schema[column]).alias(column)),
                              ids, truth, admitted, old_ids)


def test_identity_hygiene_rejects_duplicate_and_overlapping_metric_keys(data):
    short, new, ids, truth, admitted, old_ids, _ = data
    duplicate = ids.with_columns(pl.when(pl.col("qid") == 0).then(pl.lit(key("T0")))
                                .otherwise(pl.col("metric_key")).alias("metric_key"))
    with pytest.raises(ValueError, match="duplicate"):
        append_candidates(short, new, duplicate, truth, admitted, old_ids)
    overlap = pl.DataFrame({"qid": [0], "ik14": [key("a")], "metric_key": [key("N0")]},
                           schema_overrides={"qid": pl.UInt32})
    with pytest.raises(ValueError, match="old metric"):
        append_candidates(short, new, ids, truth, admitted, overlap)
    with pytest.raises(ValueError, match="14-character"):
        append_candidates(short, new, ids.with_columns(pl.col("metric_key").str.slice(0, 13)),
                          truth, admitted, old_ids)
    with pytest.raises(ValueError, match="null"):
        append_candidates(short, new, ids.with_columns(metric_key=pl.lit(None, pl.String)),
                          truth, admitted, old_ids)


def test_supported_truth_duplicate_is_an_error_not_a_label_driven_filter(data):
    short, new, ids, truth, admitted, old_ids, _ = data
    duplicate = ids.with_columns(pl.when(pl.col("qid") == 1).then(pl.lit(key("T1")))
                                .otherwise(pl.col("metric_key")).alias("metric_key"))
    with pytest.raises(ValueError, match="supported old truth"):
        append_candidates(short, new, duplicate, truth, admitted, old_ids)
    stale_old = pl.DataFrame({"qid": [1], "ik14": [key("T1")], "metric_key": [key("not_truth")]},
                             schema_overrides={"qid": pl.UInt32})
    with pytest.raises(ValueError, match="frozen truth labels"):
        append_candidates(short, new, ids, truth, admitted, stale_old)


def test_schema_mass_and_conditional_policy_are_enforced(data):
    short, new, ids, truth, admitted, old_ids, _ = data
    with pytest.raises(ValueError, match="schema mismatch"):
        append_candidates(short, new.drop("fwd_ll"), ids, truth, admitted, old_ids)
    policy = truth.with_columns(pl.when(pl.col("qid") == 0).then(pl.lit("C2"))
                               .otherwise(pl.col("cls")).alias("cls"))
    with pytest.raises(ValueError, match="all-C3"):
        append_candidates(short, new, ids, policy, admitted, old_ids)
    bad_mass = new.with_columns(query_mass=pl.col("query_mass") + 1.)
    bad_admit = admitted.with_columns(query_mass=pl.col("query_mass") + 1.)
    with pytest.raises(ValueError, match="different query mass"):
        append_candidates(short, bad_mass, ids, truth, bad_admit, old_ids)


def test_all_four_recipes_drop_readout_and_only_route_free_drops_routes(tmp_path):
    for arm in ("control", "treatment"):
        for protocol in ("full", "route_free"):
            command = fit_command(arm, protocol, tmp_path)
            assert "--resume" in command
            assert command[command.index("--smooth") + 1] == "0.03"
            assert "fwd_readout" in command
            assert (set(ROUTE_DROP) <= set(command)) == (protocol == "route_free")
            path = Path(command[command.index("--shortlist") + 1])
            assert (path == tmp_path / "expanded_short.parquet") == (arm == "treatment")
    custom = tmp_path / "different_control.parquet"
    command = fit_command("control", "full", tmp_path, custom)
    assert command[command.index("--shortlist") + 1] == str(custom)


def test_reach_and_ranking_outcomes_keep_failed_newly_reached_queries(data):
    short, new, ids, truth, admitted, old_ids, q = data
    expanded, _ = append_candidates(short, new, ids, truth, admitted, old_ids)
    info = support_table(short, expanded, truth, q)
    assert info["qid"].to_list() == [0, 1, 2, 3]
    control, arm = np.array([0., .5, .5, 1.]), np.array([0., .25, .5, 1.])
    result = ranking_cohorts(info, arm, control)
    assert result["C3_newly_reached"]["n"] == 1
    assert result["C3_newly_reached"]["arm_mrr"] == 0.
    assert result["C3_old_truth_present"]["worsened"] == 1
    assert result["all"]["headline_contribution"] == pytest.approx(-.05)
    assert result["all"]["gross_headline_loss"] == pytest.approx(.05)
    with pytest.raises(ValueError, match="sorted OOF"):
        ranking_cohorts(info.reverse(), arm, control)


def test_truth_registry_checks_persisted_identity_before_labelling():
    q = pl.DataFrame({"qid": [0], "pool": ["pub"], "cls": ["C3"],
                      "smiles": ["CCO"], "key": ["LFQSCWFLJHTTHZ"]}, schema_overrides={"qid": pl.UInt32})
    registry = truth_registry(q)
    assert registry["truth_key"].item() == "LFQSCWFLJHTTHZ"
    with pytest.raises(ValueError, match="persisted query keys"):
        truth_registry(q.with_columns(key=pl.lit("wrong")))


def test_same_shaped_stale_oof_and_metadata_are_rejected(tmp_path):
    oof, meta = tmp_path / "oof.npy", tmp_path / "folds.parquet"
    np.save(oof, np.array([.5, 1.]))
    pl.DataFrame({"qid": [0, 1], "fold": [0, 1]}).write_parquet(meta)
    original = bindings((oof, meta))
    verify_bindings(original)
    np.save(oof, np.array([1., .5]))
    with pytest.raises(ValueError, match="changed since"):
        verify_bindings(original)
    np.save(oof, np.array([.5, 1.]))
    pl.DataFrame({"qid": [0, 1], "fold": [1, 0]}).write_parquet(meta)
    with pytest.raises(ValueError, match="changed since"):
        verify_bindings(original)


def test_support_denominator_cannot_silently_shrink_or_change_classes(data):
    short, new, ids, truth, admitted, old_ids, q = data
    expanded, _ = append_candidates(short, new, ids, truth, admitted, old_ids)
    with pytest.raises(ValueError, match="query coverage"):
        support_table(short, expanded, truth.head(3), q)
    changed = truth.with_columns(pl.when(pl.col("qid") == 0).then(pl.lit("C2"))
                                 .otherwise(pl.col("cls")).alias("cls"))
    with pytest.raises(ValueError, match="metadata differ"):
        support_table(short, expanded, changed, q)


def test_seed_budget_provenance_survives_identity_cleanup_without_becoming_a_feature(data):
    short, new, ids, truth, admitted, old_ids, _ = data
    expanded, registered = append_candidates(short, new, ids, truth, admitted, old_ids)
    provenance = ids.with_columns(policy=pl.lit("same_anchor299"), seed_rank=pl.Series([1, 10, 20]))
    labelled = retain_provenance(registered, provenance.reverse())
    assert labelled["seed_rank"].to_list() == [1, 10, 20]
    assert labelled["is_true"].to_list() == [True, False, False]
    assert "seed_rank" not in expanded.columns and "policy" not in expanded.columns
    with pytest.raises(ValueError, match="lack generation provenance"):
        retain_provenance(registered, provenance.head(2))
    with pytest.raises(ValueError, match="differs from frozen provenance"):
        retain_provenance(registered, provenance.with_columns(seed_rank=pl.lit(21)))
    with pytest.raises(ValueError, match="differs from frozen provenance"):
        retain_provenance(registered, provenance.with_columns(metric_key=pl.lit(key("wrong"))))


def readout_tables(short, expanded):
    control = short.select("qid", "ik14", "fwd_readout").with_columns(
        pl.when(pl.col("qid") < 2).then(pl.col("fwd_readout") + .01).otherwise(pl.col("fwd_readout")))
    treatment = expanded.with_row_index("row").select(
        "qid", "ik14", pl.when(pl.col("row") >= short.height).then(pl.col("fwd_ll"))
        .when(pl.col("qid") < 2).then(pl.col("fwd_readout") + .02).otherwise(pl.col("fwd_readout")).alias("fwd_readout"))
    return control, treatment


def test_full_readout_only_replaces_allowed_scores_and_records_control_shift(data):
    short, new, ids, truth, admitted, old_ids, q = data
    expanded, _ = append_candidates(short, new, ids, truth, admitted, old_ids)
    control, treatment = readout_tables(short, expanded)
    c, t, report = apply_readout_tables(short, expanded, control.reverse(), treatment.reverse(), q)
    assert c.drop("fwd_readout").equals(short.drop("fwd_readout"))
    assert t.drop("fwd_readout").equals(expanded.drop("fwd_readout"))
    assert c.filter(pl.col("qid") >= 2).equals(short.filter(pl.col("qid") >= 2))
    assert report["control_C3_vs_stored_readout"]["mean_delta"] == pytest.approx(.01)
    assert report["treatment_old_C3_vs_control_readout"]["mean_delta"] == pytest.approx(.01)
    assert report["new_readout_nonnull"] == 3


def test_full_readout_rejects_incomplete_keys_other_columns_and_score_corruption(data):
    short, new, ids, truth, admitted, old_ids, q = data
    expanded, _ = append_candidates(short, new, ids, truth, admitted, old_ids)
    control, treatment = readout_tables(short, expanded)
    with pytest.raises(ValueError, match="exactly cover"):
        apply_readout_tables(short, expanded, control.head(3), treatment, q)
    with pytest.raises(ValueError, match="null or duplicate"):
        apply_readout_tables(short, expanded, pl.concat([control, control.head(1)]), treatment, q)
    with pytest.raises(ValueError, match="only keys"):
        apply_readout_tables(short, expanded, control.with_columns(is_true=pl.lit(False)), treatment, q)
    with pytest.raises(ValueError, match="only keys"):
        apply_readout_tables(short, expanded, control.with_columns(pl.col("fwd_readout").cast(pl.Float32)), treatment, q)
    corrupt = control.with_columns(pl.when(pl.col("qid") == 2).then(pl.lit(10.))
                                   .otherwise(pl.col("fwd_readout")).alias("fwd_readout"))
    with pytest.raises(ValueError, match="non-C3 value"):
        apply_readout_tables(short, expanded, corrupt, treatment, q)
    with pytest.raises(ValueError, match="non-finite"):
        apply_readout_tables(short, expanded, control.with_columns(fwd_readout=pl.lit(float("nan"))), treatment, q)


def test_full_readout_preserves_null_masks_and_requires_physical_new_availability(data):
    short, new, ids, truth, admitted, old_ids, q = data
    short = short.with_columns(pl.when(pl.col("qid") == 1).then(None).otherwise(pl.col("fwd_readout")).alias("fwd_readout"))
    new = new.with_columns(pl.when(pl.col("ik14") == key("new1")).then(None).otherwise(pl.col("fwd_ll")).alias("fwd_ll"))
    expanded, _ = append_candidates(short, new, ids, truth, admitted, old_ids)
    control, treatment = readout_tables(short, expanded)
    _, _, report = apply_readout_tables(short, expanded, control, treatment, q)
    assert report["new_readout_null"] == 1
    with pytest.raises(ValueError, match="original null mask"):
        apply_readout_tables(short, expanded, control.with_columns(pl.col("fwd_readout").fill_null(0.)), treatment, q)
    bad_new = treatment.with_columns(pl.when(pl.col("ik14") == key("T0")).then(None)
                                     .otherwise(pl.col("fwd_readout")).alias("fwd_readout"))
    with pytest.raises(ValueError, match="availability"):
        apply_readout_tables(short, expanded, control, bad_new, q)


def test_restored_readout_fit_tags_and_features_are_isolated(tmp_path):
    for arm in ("control", "treatment"):
        for protocol in ("full", "route_free"):
            base = fit_command(arm, protocol, tmp_path)
            restored = fit_command(arm, protocol, tmp_path, restored=True)
            assert "fwd_readout" not in restored
            assert restored[restored.index("--tag") + 1] != base[base.index("--tag") + 1]
            assert restored[restored.index("--shortlist") + 1] == str(
                tmp_path / ("control_readout_short.parquet" if arm == "control" else "expanded_readout_short.parquet"))
            if protocol == "route_free":
                assert restored[restored.index("--drop") + 1:] == ROUTE_DROP
            else:
                assert "--drop" not in restored


def test_full_readout_producer_receipt_binds_global_folds_precision_and_exact_outputs(tmp_path, monkeypatch):
    from casmi.studies import chimera_evaluate as evaluator

    short, expanded, folds, control, treatment = [tmp_path / f"{name}.parquet"
                                                 for name in ("old", "expanded", "folds", "control", "treatment")]
    for path in (short, expanded, folds, control, treatment):
        path.write_bytes(path.name.encode())
    monkeypatch.setattr(evaluator, "FOLDS", folds)
    receipt = {"complete": True, "precision": "cuda_bfloat16_mlp_float32_reductions", "compiled": True,
               "fold_policy": "saved_head_k_on_original_global_fold_k", "global_queries": 4,
               "fold_mismatches": 0, "old_nulls_preserved": True, "non_C3_unchanged": True,
               "bindings": bindings((short, expanded, folds)), "outputs": bindings((control, treatment))}
    path = tmp_path / "heads.json"
    path.write_text(json.dumps(receipt))
    validate_readout_receipt(path, short, expanded, control, treatment, 4)
    with pytest.raises(ValueError, match="required outputs"):
        validate_readout_receipt(path, short, expanded, control, tmp_path / "wrong.parquet", 4)
    receipt["compiled"] = False
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="precision/fold/null policy"):
        validate_readout_receipt(path, short, expanded, control, treatment, 4)
    receipt["compiled"] = True
    path.write_text(json.dumps(receipt))
    folds.write_bytes(b"changed global fold alignment")
    with pytest.raises(ValueError, match="changed since"):
        validate_readout_receipt(path, short, expanded, control, treatment, 4)
