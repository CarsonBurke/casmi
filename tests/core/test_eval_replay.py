"""Negative controls for the fixed-slate judge and release-family backtest."""

import hashlib
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from casmi.eval.replay import Judge, paired
from casmi.eval.transfer import History, backtest, checked


@pytest.fixture
def slate():
    panel = pl.DataFrame({"uid": ["a", "b"], "truth_key": ["T", "U"]})
    rows = pl.DataFrame(
        {
            "uid": ["a", "a", "a", "a", "a", "b"],
            "metric_key": ["t1", "t2", "r1", "r2", "s", "t2"],
            "mk": ["T", "T", "R", "R", "S", "T"],
        }
    )
    return panel, rows


def test_bind_uses_raw_ledger_but_scores_canonical_keys_and_counts_misses(slate):
    panel, rows = slate
    judge = Judge.build(panel, rows.reverse())
    scores = rows.select("uid", "metric_key").with_columns(
        first=pl.Series([0, 1, 3, 2, 1, 9]),
        second=pl.Series([5, 1, 3, 2, 1, 9]),
        # A prediction file cannot replace the judge's canonical keys or labels.
        mk=pl.lit("U"),
        is_true=pl.lit(True),
    )
    rr = judge.bind(scores, ["first", "second"])
    # One distinct rival above the best T drawing, then a tie for ranks 2 and 3.
    np.testing.assert_allclose(rr["first"], [(1 / 2 + 1 / 3) / 2, 0])
    np.testing.assert_allclose(rr["second"], [1, 0])


def test_tie_crossing_cutoff_only_earns_credit_inside_top_25():
    panel = pl.DataFrame({"uid": ["a"], "truth_key": ["T"]})
    keys = [f"r{i}" for i in range(25)] + ["T"]
    rows = pl.DataFrame({"uid": ["a"] * len(keys), "metric_key": keys, "mk": keys})
    scores = rows.with_columns(
        tied=pl.Series([2.0] * 24 + [1.000005, 1.0]), below=pl.Series([2.0] * 25 + [1.0])
    )
    rr = Judge.build(panel, rows).bind(scores, ["tied", "below"])
    np.testing.assert_allclose(rr["tied"], [1 / 50])
    np.testing.assert_array_equal(rr["below"], [0])


def test_reject_incomplete_or_ambiguous_census(slate):
    panel, rows = slate
    with pytest.raises(ValueError, match="query roster"):
        Judge.build(panel, rows.filter(pl.col("uid") == "a"))
    with pytest.raises(ValueError, match="ambiguous roster"):
        Judge.build(pl.concat([panel, panel.head(1)]), rows)
    with pytest.raises(ValueError, match="duplicate source"):
        Judge.build(panel, pl.concat([rows, rows.head(1)]))
    with pytest.raises(ValueError, match="missing candidate"):
        Judge.build(panel, rows.with_columns(mk=pl.lit(None)))


def test_binding_rejects_omissions_duplicates_and_alias_substitution(slate):
    panel, rows = slate
    judge = Judge.build(panel, rows)
    scores = rows.with_columns(score=pl.lit(1.0))
    for bad in (
        scores.slice(1),
        pl.concat([scores.slice(1), scores.slice(1, 1)]),
        scores.with_columns(pl.col("metric_key").replace({"t1": "T"})),
        scores.with_columns(pl.col("uid").replace({"b": "a"})),
    ):
        with pytest.raises(ValueError, match="different candidates"):
            judge.bind(bad, ["score"])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, None])
def test_reject_invalid_score_even_for_absent_truth(slate, bad):
    panel, rows = slate
    scores = rows.with_columns(score=pl.Series([1.0] * 5 + [bad]))
    with pytest.raises(ValueError, match="invalid score"):
        Judge.build(panel, rows).bind(scores, ["score"])


def test_bootstrap_repeats_whole_families_and_renormalizes_each_cell_before_mixing():
    # Each family contributes to both regimes, with unequal numbers of queries.
    families = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4])
    regime = np.array(["m", "m", "c", "u", "m", "c", "c", "m", "c", "u", "m", "c", "m", "c"])
    cells = {"v13_C1C2": regime == "m", "c3": regime == "c", "v13_C3": regime != "m"}
    rr = {
        "A": np.array([1, 0, 0, 1, 1, 0, 0.5, 0, 1, 0, 0, 1 / 3, 1, 0.5]),
        "B": np.array([0, 0.5, 1, 0, 0, 0, 1, 1, 1, 1, 0.25, 0.5, 0.5, 1]),
        "C": np.zeros(len(families)),
    }
    contrasts = [("A", "B"), ("B", "C")]
    draws = 256
    actual = paired(families, cells, rr, contrasts, draws=draws)
    assert actual["n_families"] == 5
    assert actual["counts"] == {"v13_C1C2": 6, "c3": 6, "v13_C3": 8}

    # Brute-force oracle expands each draw to query rows before scoring either arm.
    counts = np.random.default_rng(20261211).multinomial(5, [0.2] * 5, size=draws)
    full = np.arange(len(families))
    samples = [np.repeat(full, n[families]) for n in counts]

    def mix(values, selected, c3):
        members = selected[cells["v13_C1C2"][selected]]
        generated = selected[cells[c3][selected]]
        return 0.85 * values[members].mean() + 0.15 * values[generated].mean()

    for metric, c3 in [("exact", "c3"), ("v13cond", "v13_C3")]:
        for name, scores in rr.items():
            assert actual["scores"][metric][name] == pytest.approx(mix(scores, full, c3))
        for a, b in contrasts:
            rec = actual["contrasts"][f"{a} - {b}"][metric]
            delta = rr[a] - rr[b]
            assert rec["delta"] == pytest.approx(mix(delta, full, c3))
            distribution = [mix(delta, rows, c3) for rows in samples]
            np.testing.assert_allclose(rec["ci95"], np.quantile(distribution, [0.025, 0.975]))
            if metric == "exact":
                np.testing.assert_allclose(rec["simultaneous95"], np.quantile(distribution, [0.0125, 0.9875]))
    exact = actual["contrasts"]["A - B"]["exact"]
    assert not np.allclose(exact["ci95"], exact["simultaneous95"])


@pytest.mark.parametrize("width", [0, 1, 4])
def test_held_predictions_do_not_depend_on_any_outcome_in_the_held_family(width):
    systems = History(
        ("old", "writer1", "writer2", "modern1", "modern2"),
        np.array(["old", "writer", "writer", "modern", "modern"]),
        np.array([0.35, 0.42, 0.47, 0.45, 0.55]),
        np.arange(20, dtype=float).reshape(5, 4)[:, :width] / 20,
    )
    changed = replace(systems, public=np.array([0.35, 0.42, 0.47, 0.02, 0.01]))
    before, after = backtest(systems), backtest(changed)
    for name in ("modern1", "modern2"):
        assert before["held_predictions"][name] == after["held_predictions"][name]
    assert before["first18_to_modern"] != after["first18_to_modern"]


def test_decision_calibration_excludes_both_endpoints_together():
    # Older releases have positive slope. Either frontier endpoint on its own
    # reverses the fit, making two separately held predictions look perfect.
    systems = History(
        ("old1", "old2", "writer1", "modern1"),
        np.array(["old", "old", "writer", "modern"]),
        np.array([0.49, 0.51, 0.9, 0.1]),
        np.array([[0.49], [0.51], [0.2], [0.8]]),
    )
    report = backtest(systems)
    pred = report["held_predictions"]
    assert pred["writer1"] > pred["modern1"]
    decisions = report["decisions"]["frontier"]
    for cutoff in ("0.0", "0.01", "0.025"):
        assert decisions[cutoff] == pytest.approx({"n": 1, "correct": 0, "regret": 0.8})
    # The no-change baseline assigns half credit and half the observed gap.
    constant = backtest(replace(systems, x=np.empty((4, 0))))
    assert constant["decisions"]["frontier"]["0.0"] == pytest.approx({"n": 1, "correct": 0.5, "regret": 0.4})


def test_reject_same_length_archive_change(tmp_path):
    path = tmp_path / "table.json"
    path.write_bytes(b"{}")
    expected = hashlib.sha256(b"{}").hexdigest()
    assert checked(path, expected) == path
    path.write_bytes(b"[]")
    with pytest.raises(ValueError, match="protocol input changed"):
        checked(path, expected)


def test_interactions_resample_the_same_owners_across_prior_states():
    families = np.arange(100)
    x = np.linspace(0.0, 0.6, 100)
    scores = {"A": x + 0.2, "B": x, "A0": 0.8 - x, "B0": 0.7 - x}
    cells = dict.fromkeys(["v13_C1C2", "v13_C3", "c3"], np.ones(len(x), bool))
    result = paired(families, cells, scores, [], draws=80, interactions=(("A", "B", "A0", "B0"),))
    contrast = result["contrasts"]["(A - B) - (A0 - B0)"]["exact"]
    np.testing.assert_allclose(contrast["simultaneous95"], [0.1, 0.1])


def test_independent_estimator_rejects_empty_keys(slate):
    panel, rows = slate
    with pytest.raises(ValueError, match="empty identity"):
        Judge.build(panel, rows.with_columns(mk=pl.lit("")))
