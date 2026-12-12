"""Adversarial controls for the leave-domain selector, using no archival outcomes."""

import numpy as np
import polars as pl
import pytest

from scripts.posterior.domains import AXES, _decisions, acquisition_axes, benchmark, choose, family_union


def test_union_tracks_every_alias_transitively():
    w1 = np.array([77, 77, 39, 40, 40, 41])
    links = [0, 2, 2, 4]
    identities = family_union(w1, links, ["x", "x", "y", "y"])
    assert len(set(identities[:5])) == 1
    assert identities[0] != identities[-1]


def test_precomputed_classes_and_labels_are_ignored_by_domain_builder():
    q = pl.DataFrame(dict(qid=[0, 1], mol_id=[70, 45], spectra=[[2, 1], [0]], cls=["C2", "C3"]))
    s = pl.DataFrame(
        dict(
            mol_id=[45, 70, 70],
            mode=["negative", "positive", "negative"],
            lib=["gnps", "riken", "riken"],
            domain=["timstof", "qtof", "orbitrap"],
            precursor_mz=[100, 540, 560],
        )
    )
    axes = acquisition_axes(q, s)
    assert axes.columns == list(AXES)
    assert axes.row(0) == ("riken", "other", "negative+positive", "multiple", "high")
    assert axes.equals(acquisition_axes(q.with_columns(cls=pl.lit("C1"), truth_key=pl.lit("answer")), s))
    with pytest.raises(ValueError, match="owners differ"):
        acquisition_axes(q, s.reverse())
    with pytest.raises(ValueError, match="repeated scan"):
        acquisition_axes(q.with_columns(spectra=pl.Series([[1, 1], [0]])), s)


def test_weighted_minimax_selects_a_near_winner_when_pooled_is_lopsided():
    group = np.array([0, 0, 1, 2])
    weights = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 8.0]])
    y = np.array([[1.0, 0.6]] * 3 + [[0.0, 0.65]])
    result, means = choose(y, np.array(["X", "X", "X", "Y"]), group, weights)
    np.testing.assert_array_equal(result["pooled"], [0, 1])
    np.testing.assert_array_equal(result["minimax"], [1, 1])
    np.testing.assert_allclose(means, np.array([[0.75, 0.6125], [3 / 11, 7 / 11]]))


@pytest.fixture
def challenge():
    # The fourth family's observations cross the domain boundary.
    qid = np.arange(12)
    family = [0, 0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7]
    labels = ["X"] * 6 + ["Y"] * 6
    frame = pl.DataFrame({"qid": qid, "family": family, **dict.fromkeys(AXES, labels)})
    scores = pl.DataFrame(
        {"qid": qid, "base": [0.0] * 5 + [1.0] * 3 + [0.0] * 4, "other": [1.0] * 5 + [0.0] * 3 + [1.0] * 4}
    )
    return frame, scores


def test_target_family_mutation_cannot_change_own_choice_or_source_means(challenge):
    frame, scores = challenge
    shifted = scores.with_columns(
        pl.when(pl.col("qid") < 7).then(1 - pl.col("base")).otherwise(pl.col("base")).alias("base"),
        pl.when(pl.col("qid") < 7).then(1 - pl.col("other")).otherwise(pl.col("other")).alias("other"),
    )
    initial, changed = [
        benchmark(frame, s, "base", draws=20)["axes"]["library"]["targets"]["X"] for s in (scores, shifted)
    ]
    assert initial["source"] == changed["source"]
    assert initial["target"] != changed["target"]
    assert initial["n_train"] == 5 and initial["n_target"] == 6 and initial["n_purged"] == 1
    for method in ["pooled", "minimax"]:
        assert initial[method]["arm"] == changed[method]["arm"] == "other"


def test_frozen_slices_and_references_cannot_change_actions(challenge):
    frame, scores = challenge
    observed = benchmark(frame, scores, "base", draws=50)
    refs = {"perfect": np.ones(12)}
    cells = {"zero": np.zeros(12, bool), "nontrivial": np.arange(12) % 2 == 0}
    annotated = benchmark(frame, scores, "base", refs=refs, slices=cells, draws=50)
    for axis in AXES:
        block = annotated["axes"][axis]
        assert block["targets"] == observed["axes"][axis]["targets"]
        assert block["support"]["zero"] == {"n": 0}
        label = block["support"]["nontrivial"]["pooled"]
        assert label["references"]["perfect"]["estimate"] == pytest.approx(label["score"]["estimate"] - 1)


def test_family_purge_precedes_panel_subsetting(challenge):
    frame, scores = challenge
    frame = frame.with_columns(
        historical=pl.Series(np.arange(12) < 8), remainder=pl.Series(np.arange(12) >= 8)
    )
    report = benchmark(frame, scores, "base", panel_transfer=True, draws=40)
    out = report["axes"]["old_panel"]["targets"]["remainder"]
    assert out["n_train"] == 8 and out["n_target"] == 4
    assert out["source"] == {"base": 3 / 8, "other": 5 / 8}


def test_refuse_incomplete_and_permuted_score_tables(challenge):
    frame, scores = challenge
    with pytest.raises(ValueError, match="owner IDs"):
        benchmark(frame, scores.reverse(), "base", draws=10)
    with pytest.raises(ValueError, match="invalid or missing RR"):
        benchmark(frame, scores.with_columns(base=pl.lit(float("nan"))), "base", draws=10)
    with pytest.raises(ValueError, match="invalid or missing RR"):
        benchmark(frame, scores.with_columns(base=pl.lit(1.1)), "base", draws=10)


def test_pairwise_regret_is_cost_of_selecting_in_the_wrong_direction():
    # A and B have <.01 source separation. C is preferred over both and then loses to A.
    info = _decisions(np.array([0.5, 0.505, 0.6]), np.array([0.7, 0.1, 0.2]))
    assert info["n_decisions"] == 2 and info["reversed"] == 1
    assert info["mean_regret"] == pytest.approx(0.25)
