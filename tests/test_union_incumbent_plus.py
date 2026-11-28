import numpy as np
import polars as pl
import pytest

from casmi.specworld.union_metrics import query_outcomes
from casmi.stage2_v5.features import FeatureSpec, build_features, fit_spread_floors
from casmi.stage2_v5.union_features import UNION_FEATURE_NAMES, augment_features
from scripts.frontier_autopsy.ranking import Layout
from scripts.specworld.fit_union_incumbent_plus import (
    ARCHIVE_EMPTY_KEY,
    RECIPE,
    _attach_target,
    _key_scores,
    _paired_reads,
    _shortcut_controls,
)
from scripts.stage2_v5 import export_bundle, train_eval


def _panel():
    queries = pl.DataFrame({"qid": range(5), "family": range(5), "fold_family": range(5), "truth_key": ["T"] * 5})
    rows = pl.DataFrame([
        {"qid": qid, "ik14": str(i), "key": key, "formula": "CH2O", "metric_key": key,
         "is_true": i == 0, "writer": 1.0 - i, "generated": i == 0, "guided": False, "in_pubchem": False,
         "in_coconut": i == 0, "in_lotus": False, "in_library": False,
         "physics_v5": i + qid, "substructure_ll": -i, "substructure_rank": i + 2,
         "formula_logp": -.2, "formula_rank": 2, "from_incumbent": i < 2,
         "from_v7": i > 0, "from_legacy_formula": i == 2}
        for qid in range(5) for i, key in enumerate(("T", "X", "Y"))
    ])
    return rows, queries


def test_union_suffix_preserves_missing_and_relative_formula_odds():
    rows, _ = _panel()
    rows = rows.head(3).with_columns(
        pl.Series("physics_v5", [6.0, 2.0, None]), pl.Series("formula_logp", [-.3, -2.8, None]),
    )
    base = np.arange(3, dtype=np.float32).reshape(3, 1)
    out, spec = augment_features(rows, base, FeatureSpec(("legacy",), (0,), "capped_prior", True, True))
    assert spec.names[1:] == UNION_FEATURE_NAMES
    np.testing.assert_array_equal(out[:, :1], base)
    np.testing.assert_allclose(out[:, 1], [1., -1., np.nan])
    np.testing.assert_allclose(out[:, 2], [1., .5, np.nan])
    np.testing.assert_allclose(out[:, spec.names.index("union_formula_logp")], [0., -2.5, np.nan])
    np.testing.assert_allclose(out[:, -3:].mean(axis=0), 0.0, atol=1e-7)
    with pytest.raises(ValueError, match="must be positive"):
        augment_features(rows.with_columns(pl.lit(0).alias("formula_rank")), base, FeatureSpec(
            ("legacy",), (0,), "capped_prior", True, True,
        ))


@pytest.mark.parametrize("full", [False, True])
def test_incumbent_training_copies_keep_native_suffix(monkeypatch, full):
    rows, queries = _panel()

    def expected(active):
        floors = fit_spread_floors(rows, queries, active, include_s1=True)
        X, spec = build_features(rows, queries, floors, arm="capped_prior", include_s1=True, include_shelf_flag=True)
        return augment_features(rows, X, spec)[0][np.repeat(active, 3)]

    calls = []

    def fake_fit(X, y, groups, spec, **kwargs):
        active = np.ones(5, dtype=bool)
        if not full:
            active[len(calls)] = False
        calls.append(1)
        original = expected(active)
        count = len(original)
        np.testing.assert_array_equal(X[:count], original)
        assert list(y) == [1, 0, 0] * (count // 3) * 4
        np.testing.assert_array_equal(groups, np.full(count // 3 * 4, 3))
        np.testing.assert_array_equal(kwargs["weights_train"], np.repeat([.275, .275, .225, .225], count))
        writer = spec.names.index("writer_z")
        coconut = spec.names.index("in_coconut")
        assert np.isfinite(X[:count, writer]).all()
        assert np.isnan(X[count:2 * count, writer]).all()
        assert not X[2 * count:, coconut].any()
        for part in np.split(X, 4):
            np.testing.assert_array_equal(part[:, -len(UNION_FEATURE_NAMES):], original[:, -len(UNION_FEATURE_NAMES):])

        class Booster:
            def predict(self, frame):
                return frame[:, -3].astype(np.float64)

            def feature_importance(self, importance_type):
                return np.zeros(len(spec.names))

        return Booster()

    module = export_bundle if full else train_eval
    monkeypatch.setattr(module, "_fit_one_booster", fake_fit)
    fitter = module.fit_full_booster if full else module.fit_oof_panel
    fitter(rows, queries, **RECIPE, threads=1, extra_features=augment_features)
    assert len(calls) == (1 if full else 5)


def test_exact_key_read_keeps_old_twins_and_refuses_c3_catalogue_credit():
    rows, queries = _panel()
    rows = rows.head(3).drop("is_true").with_columns(pl.lit(False).alias("in_coconut"), pl.lit(True).alias("in_hmdb"))
    mask = pl.DataFrame({"qid": [0], "metric_key": ["T"]})
    admitted = _attach_target(rows, queries, mask)
    assert admitted["is_true"].to_list() == [True, False, False]
    wrong = rows.with_columns((pl.col("metric_key") == "T").alias("in_pubchem"))
    with pytest.raises(ValueError, match="independent generated route"):
        _attach_target(wrong, queries, mask)
    twin = pl.concat([admitted, admitted.head(1).with_columns(pl.lit("T2").alias("ik14"))])
    keyed = _key_scores(twin.with_columns(pl.Series("score", [0.1, 0.2, 0.3, 0.8])))
    assert keyed.filter(metric_key="T")["score"].item() == 0.8


def test_unnamed_archive_drawings_keep_one_rival_slot():
    q = pl.DataFrame({"qid": [0], "truth_key": ["T"]})
    rows = pl.DataFrame({"qid": [0, 0, 0], "ik14": ["a", "b", "c"], "metric_key": ["", "", "T"],
                         "is_true": [False, False, True], "score": [1.0, .8, .5]}).with_columns(
                             key=pl.col("metric_key"),
                         )
    scores = _key_scores(rows)
    assert set(scores["metric_key"]) == {ARCHIVE_EMPTY_KEY, "T"}
    assert query_outcomes(q, scores)["rr"].item() == Layout.from_rows(rows, q).rr(rows["score"].to_numpy())[0] == .5


def test_paired_read_splits_fixed_shelf_ranking_and_newly_proposed_truth(tmp_path):
    q = pl.DataFrame({"qid": [0, 1, 2], "truth_key": ["T"] * 3, "incumbent_rr": [.5, 0., 1.],
                      "cls": ["C1", "C2", "C3"], "family": [10, 11, 12], "pool": ["np"] * 3})
    base = pl.DataFrame({"qid": [0, 0, 1, 2], "metric_key": ["X", "T", "X", "T"], "score": [2., 1., 1., 1.]})
    old = base.with_columns(pl.when((pl.col("qid") == 0) & (pl.col("metric_key") == "T")).then(3.)
                            .otherwise("score").alias("score"))
    ext = pl.concat([old, pl.DataFrame({"qid": [1], "metric_key": ["T"], "score": [3.]})])
    fixture, _ = _panel()
    fixture = (fixture.join(ext.select("qid", "metric_key"), on=["qid", "metric_key"], how="semi")
               .with_columns(pl.when(pl.col("qid") == 1).then(None).otherwise(pl.col("physics_v5")).alias("physics_v5")))
    path = tmp_path / "features.parquet"
    fixture.write_parquet(path)
    weights = q.select("qid", "pool", weight=pl.lit(1 / 3), absent=pl.lit(False))
    result = _paired_reads(q, weights, base, old, ext, _shortcut_controls(path))
    mrr = result["full_intervention"]["plain"]["metrics"]
    assert mrr["archive_proposal_delta_mrr25"]["estimate"] == pytest.approx(1 / 3)
    assert mrr["archive_ranking_delta_mrr25"]["estimate"] == pytest.approx(1 / 6)
    assert mrr["old_shelf_new_features_ranking_delta_mrr25"]["estimate"] == 0.0
