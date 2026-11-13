import copy
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi import poe as serving
from casmi.studies import poe as oracle


def fixture():
    rng = np.random.default_rng(33)
    n = 40
    data = {"qid": np.repeat(np.arange(10), 4), "ik14": [f"key{i}" for i in range(n)],
            "is_true": np.arange(n) % 4 == 1, "formula": ["C1", "C1", "C2", "C2"] * 10,
            "mono": np.full(n, 100.), "query_mass": np.full(n, 100.0001)}
    for name in oracle.EVIDENCE:
        data[name] = rng.normal(size=n)
    for name in oracle.LOG_COUNTS:
        data[name] = rng.integers(0, 20, n)
    for name in oracle.PLAIN:
        data[name] = rng.normal(size=n)
    for name in oracle.FLAGS:
        data[name] = rng.random(n) > .5
    data.update(edit_kind=["attach", "delete", None, "attach"] * 10,
                guided_kind=["swap", None, "swap", "keep"] * 10)
    t = pl.DataFrame(data).with_columns(
        pl.when(pl.int_range(0, pl.len()) == 3).then(None).otherwise(pl.col("inv_mean")).alias("inv_mean"),
        pl.when(pl.int_range(0, pl.len()) == 5).then(float("nan")).otherwise(pl.col("fwd_ll")).alias("fwd_ll"),
        pl.when(pl.int_range(0, pl.len()) == 1).then(None).otherwise(pl.col("generated")).alias("generated"))
    kinds = {name: sorted(t[name].drop_nulls().unique().to_list()) for name in oracle.KINDS}
    feats = oracle.features(t, oracle.EVIDENCE)
    flags = [name for name in feats.columns if feats.schema[name] == pl.Boolean and name != "is_true"]
    cont = [name for name in feats.columns if name not in flags + ["qid", "is_true"]]
    return t, kinds, feats, cont, flags


def manifest_for(t, kinds, feats, cont, flags):
    rng = np.random.default_rng(9)
    models = []
    for fold in range(5):
        stats = {}
        for name in cont:
            x = feats[name].cast(pl.Float64).fill_nan(None).drop_nulls().to_numpy()
            stats[name] = [float(x.mean()), float(x.std()) or 1.] if len(x) else [0., 1.]
        models.append({"fold": fold, "stats": stats,
                       "theta": rng.normal(size=len(cont) * oracle.KNOTS + len(flags)).tolist()})
    return {"format": serving.FORMAT, "version": 1, "model_count": 5, "aggregation": "arithmetic_mean_scores",
            "runtime_source_sha256": serving.file_hash(Path(serving.__file__)),
            "continuous": cont, "flags": flags, "kind_vocab": kinds,
            "raw_schema": serving.requirements(cont, flags, oracle.EVIDENCE, kinds),
            "recipe": {"knots": 17, "clip": 5., "unknown_category": "all_zero_one_hot", "evidence": oracle.EVIDENCE,
                       "normalization": "query_sample_sd; training_rows_population_sd; null_or_nan_training_mean; float32_fraction"},
            "folds": models, "validation": {"exact_fold_scores": True, "exact_oof_rr": True},
            "provenance": {"bindings": {"/nonexistent/SHORT.parquet": "unused-at-inference"}}}


@pytest.mark.parametrize("drop", [[], ["generated", "guided", "edit_kind", "guided_kind", "seed_", "n_routes"]])
def test_retained_feature_math_and_all_five_fold_scores_are_exact(drop):
    t, kinds, feats, cont, flags = fixture()
    cont = [name for name in cont if not any(name.startswith(prefix) for prefix in drop)]
    flags = [name for name in flags if not any(name.startswith(prefix) for prefix in drop)]
    actual = serving.feature_frame(t, cont, flags, oracle.EVIDENCE, kinds)
    assert actual.equals(feats.select(cont + flags))
    manifest = manifest_for(t, kinds, feats, cont, flags)
    model = serving.PoERanker(manifest)
    input_table = t.select(list(model.schema)).reverse()  # No labels or unused raw columns.
    expected_mean = np.zeros(t.height)
    for k, item in enumerate(manifest["folds"]):
        design = oracle.Design(feats, cont, flags, item["stats"])
        expected = oracle.score_rows(np.asarray(item["theta"]), design.idx, design.frac, design.flags,
                                     np.arange(t.height), design.flag_off)
        actual = model.score_candidates(input_table, fold=k)
        assert actual.select("qid", "ik14").equals(input_table.select("qid", "ik14"))
        np.testing.assert_array_equal(actual["poe_score"].to_numpy()[::-1], expected)
        expected_mean += expected
    np.testing.assert_array_equal(model.score_candidates(input_table)["poe_score"].to_numpy()[::-1], expected_mean / 5)


def test_no_ground_truth_or_study_paths_required_and_arbitrary_query_ids(tmp_path):
    t, kinds, feats, cont, flags = fixture()
    manifest = manifest_for(t, kinds, feats, cont, flags)
    out = tmp_path / serving.ARTIFACT_NAME
    out.write_text(json.dumps(manifest))
    model = serving.load_ranker(tmp_path)
    table = t.select(list(model.schema)).with_columns(pl.col("qid").cast(pl.String).str.pad_start(3, "q"))
    actual = model.score_candidates(table, fold=0)
    assert actual.height == t.height
    assert actual["qid"].dtype == pl.String


def test_fixed_vocabulary_unknown_categories_and_missing_retained_flags():
    t, kinds, feats, cont, flags = fixture()
    cont, flags = ["inv_mean.z"], ["edit_kind=attach", "generated"]
    model = serving.PoERanker(manifest_for(t, kinds, feats, cont, flags))
    assert set(model.schema) == {"qid", "ik14", "inv_mean", "edit_kind", "generated"}
    table = t.head(4).select(list(model.schema)).with_columns(pl.lit("unseen-category").alias("edit_kind"))
    computed = serving.feature_frame(table, cont, flags, model.evidence, model.kinds)
    assert not computed["edit_kind=attach"].any()
    with pytest.raises(ValueError, match="required.*generated"):
        model.score_candidates(table.drop("generated"))


def test_unsigned_mass_inputs_cannot_wrap_subtraction():
    table = pl.DataFrame({"mono": pl.Series([100, 102], dtype=pl.UInt32),
                          "query_mass": pl.Series([101, 101], dtype=pl.UInt32)})
    kinds = {"edit_kind": [], "guided_kind": []}
    got = serving.feature_frame(table, ["ppm", "abs_ppm"], [], [], kinds)
    expected = serving.feature_frame(table.cast(pl.Float64), ["ppm", "abs_ppm"], [], [], kinds)
    assert got.equals(expected)
    assert got["ppm"][0] < 0 and got["ppm"][1] > 0


def test_early_validation_defers_missing_producers_without_sort_or_copy(monkeypatch):
    t, kinds, feats, _, _ = fixture()
    model = serving.PoERanker(manifest_for(t, kinds, feats, ["inv_mean.z"], ["generated"]))
    raw = t.select("qid", "ik14", "generated").reverse()

    def forbidden(*args, **kwargs):
        raise AssertionError("validation must not reorder or materialize the candidate table")

    monkeypatch.setattr(pl.DataFrame, "sort", forbidden)
    monkeypatch.setattr(pl.DataFrame, "with_row_index", forbidden)
    monkeypatch.setattr(pl.DataFrame, "to_numpy", forbidden)
    assert model.validate_candidates(raw, pending_columns=("inv_mean",)) is None
    assert model.validate_candidates(raw, pending_columns=iter(("inv_mean",))) is None
    assert raw["ik14"].to_list() == t["ik14"].reverse().to_list()


@pytest.mark.parametrize("defect", ["dtype", "null_key", "duplicate", "pending_present_dtype", "unknown_pending", "reserved", "deferred_key"])
def test_early_validation_rejects_bad_present_inputs_and_pending_names(defect):
    t, kinds, feats, _, _ = fixture()
    model = serving.PoERanker(manifest_for(t, kinds, feats, ["inv_mean.z"], ["generated"]))
    raw = t.select(model.required_columns)
    pending = ()
    if defect == "dtype":
        raw = raw.with_columns(pl.col("generated").cast(pl.Int32))
    elif defect == "null_key":
        raw = raw.with_columns(pl.lit(None, dtype=pl.Int64).alias("qid"))
    elif defect == "duplicate":
        raw = pl.concat([raw, raw.head(1)])
    elif defect == "pending_present_dtype":
        pending = ("inv_mean",)
        raw = raw.with_columns(pl.col("inv_mean").cast(pl.String))
    elif defect == "unknown_pending":
        pending = ("absent_from_manifest",)
    elif defect == "reserved":
        raw = raw.with_columns(pl.lit(0).alias("__poe_row"))
    else:
        pending = ("qid",)
    with pytest.raises(ValueError):
        model.validate_candidates(raw, pending_columns=pending)


@pytest.mark.parametrize("fold", [-1, 5, 1.0, True, "0"])
def test_invalid_fold_indices_rejected(fold):
    t, kinds, feats, cont, flags = fixture()
    model = serving.PoERanker(manifest_for(t, kinds, feats, cont, flags))
    with pytest.raises(ValueError, match="fold"):
        model.score_candidates(t, fold=fold)


@pytest.mark.parametrize("defect", ["source", "dimension", "nan_theta", "zero_scale", "fold_order", "schema", "validation"])
def test_corrupt_artifacts_rejected(defect):
    t, kinds, feats, cont, flags = fixture()
    manifest = copy.deepcopy(manifest_for(t, kinds, feats, cont, flags))
    if defect == "source":
        manifest["runtime_source_sha256"] = "bad"
    elif defect == "dimension":
        manifest["folds"][0]["theta"].pop()
    elif defect == "nan_theta":
        manifest["folds"][0]["theta"][0] = float("nan")
    elif defect == "zero_scale":
        manifest["folds"][0]["stats"][cont[0]][1] = 0.
    elif defect == "fold_order":
        manifest["folds"].reverse()
    elif defect == "schema":
        manifest["raw_schema"].pop("generated")
    else:
        manifest["validation"]["exact_fold_scores"] = False
    with pytest.raises(ValueError):
        serving.PoERanker(manifest)


def test_export_reconstructs_original_stats_scores_and_cleared_rr_without_fit(tmp_path, monkeypatch):
    from casmi.rank import as_non_np
    from casmi.studies.poe_score_replay import train_stats

    t, _, _, _, _ = fixture()
    t = t.sort("qid", "ik14")
    table_path, query_path, fold_path = (tmp_path / name for name in ("candidates.parquet", "queries.parquet", "folds.parquet"))
    t.write_parquet(table_path)
    q = pl.DataFrame({"qid": np.arange(10), "fold": np.arange(10) % 5, "wh": [0., *range(1, 10)]})
    q.select("qid", "wh").write_parquet(query_path)
    q.select("qid", "fold").write_parquet(fold_path)
    combined = tmp_path / "combined.parquet"
    q.write_parquet(combined)
    monkeypatch.setattr(oracle, "QUERIES", query_path)
    monkeypatch.setattr(oracle, "FOLDS", fold_path)
    cont, flags = ["inv_mean.z", "np_likeness", "fwd_ll.pct"], ["generated", "edit_kind=attach", "inv_mean.missing"]
    meta = {"shortlist": str(table_path), "continuous": cont, "flags": flags, "extra": [], "drop": [], "only": [], "ridge": .001}
    (tmp_path / "toy.json").write_text(json.dumps(meta))
    feats, cleared = oracle.features(t, oracle.EVIDENCE), oracle.features(as_non_np(t), oracle.EVIDENCE)
    rng, rr = np.random.default_rng(4), np.zeros(q.height)
    for k in range(5):
        trainq = q.filter((pl.col("fold") != k) & (pl.col("wh") > 0))["qid"].to_numpy()
        stats = train_stats(feats, cont, np.isin(t["qid"].to_numpy(), trainq))
        a, c = oracle.Design(feats, cont, flags, stats), oracle.Design(cleared, cont, flags, stats)
        theta = rng.normal(size=len(cont) * oracle.KNOTS + len(flags))
        np.save(tmp_path / f"toy_theta_0.03_f{k}.npy", theta)
        held = oracle.Lists(t["qid"].to_numpy(), t["is_true"].to_numpy(), q.filter(pl.col("fold") == k)["qid"].to_numpy())
        s = oracle.score_rows(theta, a.idx, a.frac, a.flags, held.rows, a.flag_off)
        sc = s.copy()
        sc[held.true_flat] = oracle.score_rows(theta, c.idx, c.frac, c.flags, held.true_rows, c.flag_off)
        rr[held.qids] = ((1-oracle.NON_NP_SHARE) * oracle.expected_tie_rr(held.pad(s), held)
                        + oracle.NON_NP_SHARE * oracle.expected_tie_rr(held.pad(sc), held))
    np.save(tmp_path / "toy_oof_0.03.npy", rr)

    def forbidden(*args, **kwargs):
        raise AssertionError("export must never optimize")

    monkeypatch.setattr(oracle.Combiner, "fit", forbidden)
    artifact_dir = tmp_path / "portable"
    manifest = serving.export_artifact(tmp_path, "toy", table_path, combined, artifact_dir)
    assert manifest["validation"]["exact_fold_scores"]
    assert manifest["validation"]["exact_oof_rr"]
    assert not manifest["validation"]["serving_mean_oof_validated"]
    model = serving.load_ranker(artifact_dir)
    assert model.path == (artifact_dir / serving.ARTIFACT_NAME).resolve()
    assert model.required_columns == list(model.schema)
    assert model.recipe["ridge"] == .001
    # Moving/deleting every training input cannot affect portable inference.
    table_path.unlink()
    query_path.unlink()
    fold_path.unlink()
    assert model.score_candidates(t.drop("is_true"), fold=0).height == t.height
    q.with_columns(pl.when(pl.col("qid") == 0).then(1.).otherwise(pl.col("wh")).alias("wh")).write_parquet(combined)
    t.write_parquet(table_path)
    q.select("qid", "wh").write_parquet(query_path)
    q.select("qid", "fold").write_parquet(fold_path)
    with pytest.raises(ValueError, match="original fitted protocol"):
        serving.export_artifact(tmp_path, "toy", table_path, combined, tmp_path / "bad")
