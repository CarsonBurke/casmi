import numpy as np
import polars as pl
import pytest

from scripts.four_engine_regime.route import aggregates, family_oof, fixed_replay, route_order


def test_exact_route_budget_and_ties():
    out = route_order(np.array([.2, .9, .9, .3]), np.array([9, 8, 5, 6]), 1)
    np.testing.assert_array_equal(out, [False, False, True, False])
    with pytest.raises(ValueError, match="unique"):
        route_order(np.array([.2, .9]), np.array([4, 4]), 1)


def test_family_holdout_owns_its_training_means_and_labels():
    x = np.arange(45., dtype=float).reshape(15, 3)
    x[4, 2] = np.nan
    fold = np.repeat(np.arange(5), 3)
    label = np.arange(15) % 2 == 0
    strict = np.ones(15, bool)
    baseline, audits = family_oof(x, label, fold, strict)
    changed = label.copy()
    changed[fold == 3] = ~changed[fold == 3]
    new, _ = family_oof(x, changed, fold, strict)
    np.testing.assert_array_equal(new[fold == 3], baseline[fold == 3])
    assert np.any(new[fold != 3] != baseline[fold != 3])
    assert all(a["test"] == 3 and a["train"] == 12 for a in audits)


def test_metrics_respect_canonical_rivals_and_label_boundary():
    rows = pl.DataFrame({
        "qid": [1, 1, 1], "ik14": ["A", "B", "C"], "key": ["same", "same", "other"],
        "e2e": [4., 3.9, 0.], "treecross": [0., 0., 3.],
        "forward": [0., 0., 3.], "writer": [None, None, None],
    }).with_columns(pl.col("writer").cast(pl.Float64))
    values = aggregates(rows).row(0, named=True)
    assert values["e2e_margin"] == 2.
    assert values["core_three_disagreement"] == 2 / 3
    assert values["all_four_disagreement"] is None
    with pytest.raises(ValueError, match="identity coordinates only"):
        aggregates(rows.with_columns(is_true=pl.lit(False)))


def test_archive_fallback_is_exact_and_unobserved_present_cannot_gain():
    bags = pl.DataFrame({
        "qid": [1, 2, 3], "guarded": [True] * 3, "truth_key": ["T"] * 3,
        "has_parent": [True, False, True], "admit": [True] * 3,
        "legacy_2q": [.2, 0., .2], "issue_key": [None, "T", "F"],
        "cohort": [None, "parent_absent", "present_ctrl"],
    })
    rows = [
        (qid, key, key, float(6 - j), key == "T")
        for qid, keys in ((1, ("A", "B", "C", "D", "T", "E")),
                          (2, ("A", "B", "C", "D", "E")),
                          (3, ("A", "B", "C", "D", "T", "E")))
        for j, key in enumerate(keys)
    ]
    shelf = pl.DataFrame(rows,
        schema={"qid": pl.Int64, "ik14": pl.String, "key": pl.String, "legacy_2q": pl.Float64, "is_true": pl.Boolean},
        orient="row",
    )
    replay, _ = fixed_replay(bags, shelf)
    np.testing.assert_allclose(replay["exact"], [.2, .2, 1 / 6])
    np.testing.assert_allclose(replay["lower"], [1 / 6, .2, 1 / 6])
    np.testing.assert_allclose(replay["upper"], [.2, .2, 1 / 6])
    np.testing.assert_array_equal(replay["unseen"], [True, False, False])
