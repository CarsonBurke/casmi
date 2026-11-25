import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch.c3_formula_fit_read import (
    CHEMISTRY_RATIOS,
    FEATURES,
    KEY,
    _error_weights,
    _feature_sets,
    _label,
    _learn,
    _mixture,
    _posterior,
    _reserve,
    _score,
    _selection_metric,
    _views,
)


def test_selection_respects_issued_ties_and_counts_uncovered_queries():
    groups = np.array([6, 1])
    labels = np.array([0, 0, 0, 0, 0, 1, 1], dtype=np.uint8)
    result = _selection_metric(groups, labels, all_queries=4)
    scores = np.zeros(len(labels))
    assert result(scores, None) == ("formula_recall_at_5", .25, True)
    scores[0] = -1
    assert result(scores, None)[1] == .5


def test_error_balance_assigns_equal_weights_within_a_band():
    rows = pl.DataFrame({"abs_ppm": [.1, .2, .1, 3., 8., 19.], "label": [1, 1, 1, 1, 1, 0]})
    weights, counts = _error_weights(rows)
    assert counts == [3, 0, 1, 1]
    np.testing.assert_allclose(weights, [7 / 9, 7 / 9, 7 / 9, 4 / 3, 4 / 3])
    assert weights.sum() == 5


def test_mixture_supports_mass_and_fragment_models_on_the_same_menu():
    p = np.array([[.9, .1], [.5, .5], [.1, .9]])
    np.testing.assert_array_equal(_mixture(p, 0., 0.), p[0])
    np.testing.assert_allclose(_mixture(p, .5, .25), [.55, .45])


def test_fitting_uses_one_positive_per_covered_query_and_calibrated_ranks():
    frame = pl.DataFrame({
        "pool": ["fit"] * 1400 + ["select"] * 80,
        "qid": np.repeat(np.arange(185), 8),
        "formula": [f"F{i}" for i in range(8)] * 185,
        "abs_ppm": list(range(8)) * 185,
        "ms2_signal": ([0.] * 7 + [1.]) * 185,
    })
    labels = frame.select("pool", "qid").unique().with_columns(formula=pl.lit("F7"))
    # The first bag's truth is absent from its naturally proposed menu.
    labels = labels.with_columns(formula=pl.when(pl.col("qid") == 0).then(pl.lit("other")).otherwise("formula"))
    train = _label(frame, labels, "fit")
    select = _label(frame, labels, "select")
    assert train.height == 174 * 8
    model, summary = _learn(train, select, ("ms2_signal",), 10, 1)
    assert summary["selection_recall_at_5"] == 1.
    scores = _score(select, model, "fitted", ("ms2_signal",), summary["temperature"], 1)
    assert set(scores.filter(rank=1)["formula"]) == {"F7"}
    np.testing.assert_allclose(scores.group_by("qid").agg(pl.col("posterior").sum())["posterior"], 1.)


def test_conditional_probability_is_stable_and_reserve_changes_only_order():
    logits = np.array([200., 199., -100., 111.])
    probability = _posterior(logits, np.array([2, 1, 1]), 1.)
    np.testing.assert_allclose(probability, [0.7310585786, 0.2689414214, 1., 1.])
    ranked = pl.DataFrame({
        "pool": ["z_np", "z_np"],
        "qid": [1, 1],
        "formula": ["CH4", "CH3"],
        "arm": ["fitted", "fitted"],
        "score": logits[:2],
        "posterior": probability[:2],
        "rank": [1, 2],
    })
    reserve = _reserve(ranked, pl.DataFrame({"pool": ["z_np"], "qid": [1], "issued_formula": ["CH3"]}))
    assert pl.concat([ranked, reserve]).height == 4
    assert reserve["formula"].to_list() == ["CH3", "CH4"]
    np.testing.assert_allclose(reserve["posterior"], probability[[1, 0]])


def test_foreign_comparison_rejects_changed_static_features(tmp_path):
    roster = pl.DataFrame({"pool": ["z_np", "z_other"], "qid": [0, 1], "matched": [1, 0]})
    rows = pl.DataFrame({
        "pool": roster["pool"],
        "qid": roster["qid"],
        "formula": ["CH4", "CH3"],
        **{col: [1., 2.] for col in FEATURES},
        **{col: [1., 2.] for col in CHEMISTRY_RATIOS},
        "ms2_signal": [3., 3.],
        "ms2_error_common": [0.1, 0.2],
        "ms2_drift_gain": [0.5, -0.5],
        "source_name": ["never", "included"],
        "menu_identity": [100, 100],
    })
    chosen = _feature_sets(rows.schema)
    assert "source_name" not in chosen["full"]
    assert "menu_identity" not in chosen["full"]
    assert "ms2_error_common" not in chosen["no_residual"]
    assert "ms2_drift_gain" not in chosen["no_residual"]
    assert "abs_ppm" not in chosen["no_residual"]
    assert all(set(CHEMISTRY_RATIOS) <= set(columns) for columns in chosen.values())
    with pytest.raises(ValueError, match="numeric mass, composition and spectral features"):
        _feature_sets(rows.drop("chem_dbe").schema)

    def seal(frames):
        for name, frame in frames.items():
            frame.write_parquet(tmp_path / f"features-{name}.parquet")
        return {"outputs": {p.name: receipt.file_digest(p) for p in tmp_path.iterdir()}}

    matched = rows.head(1)
    perm = matched.with_columns(ms2_signal=pl.lit(44.))
    views = {"right": rows, "right_matched": matched, "perm": perm}
    _, _, pairs = _views(tmp_path, seal(views), roster)
    assert pairs["perm"]["ms2_signal"].to_list() == [44.]
    _, right, _ = _views(tmp_path, seal(views), roster)
    assert right.select(KEY).height == 2
    views["perm"] = perm.with_columns(signed_ppm=pl.lit(0.))
    with pytest.raises(ValueError, match="static input"):
        _views(tmp_path, seal(views), roster)
