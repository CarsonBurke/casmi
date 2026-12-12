import numpy as np
import pytest

from scripts.v34 import slate_controls as probe
from scripts.v34 import slate_controls_auc as auc


def test_summaries_use_counts_and_unordered_overlaps_only():
    start = np.array([0, 3, 4])
    channel = np.array([2, 0, 1, 1, 0, 0])
    generated = np.array([1, 0, 1, 0, 1, 1], bool)
    intersection = np.array([1, 2, 3, 7])
    union = np.array([4, 6, 4, 10])
    x = probe.summarize(start, channel, generated, intersection, union)
    assert set(x) == {"width", "proposer", "route", "geometry"}
    np.testing.assert_array_equal(x["width"][:, 0], [3, 1, 2])
    np.testing.assert_array_equal(x["proposer"], [[1, 1, 1], [0, 1, 0], [2, 0, 0]])
    np.testing.assert_array_equal(x["route"][0], [1, 0, 0, 1, 0, 1])
    np.testing.assert_array_equal(x["geometry"][1], np.zeros(6))
    np.testing.assert_allclose(x["geometry"][0, :4], [4 / 9, np.std([0.25, 1 / 3, 0.75]), 0.75, 1 / 3])
    np.testing.assert_allclose(x["geometry"][2], [0.7, 0, 0.7, 1, 10, 0])
    order, pairs = [2, 0, 1, 3, 5, 4], [1, 2, 0, 3]
    other = probe.summarize(start, channel[order], generated[order], intersection[pairs], union[pairs])
    for key in x:
        np.testing.assert_array_equal(x[key], other[key])


def test_bad_slots_and_incomplete_geometry_rejected():
    start, channel, generated = np.array([0]), np.array([2, 0]), np.array([1, 0], bool)
    pair = np.array([1])
    for values in (
        (start, channel, generated, pair, pair[:0]),
        (start, channel, generated, pair, pair * 0),
        (start, channel, ~generated, pair, pair),
        (start, channel + 1, generated, pair, pair),
        (np.array([0, 0]), channel, generated, pair, pair),
    ):
        with pytest.raises(ValueError):
            probe.summarize(*values)


def test_family_purge_and_block_rotations():
    family = np.array([1, 1, 2, 3, 4, 5])
    axis = np.array([0, 1, 2, 1, 2, 0])
    for _, train, test in probe.partitions(family, axis):
        assert not np.intersect1d(family[train], family[test]).size
        assert not np.any(train & test)
    _, training, _ = next(probe.partitions(family, axis))
    np.testing.assert_array_equal(training, [0, 0, 1, 1, 1, 0])
    strata = np.array([1, 1, 2, 2, 2, 3])
    perm = probe.rotated(strata)
    np.testing.assert_array_equal(strata, strata[perm])
    np.testing.assert_array_equal(np.sort(perm), np.arange(len(strata)))
    np.testing.assert_array_equal(perm == np.arange(len(strata)), [0, 0, 0, 0, 0, 1])


def test_concordance_matches_weighted_literal_ties_and_cross_source_exclusion():
    target = np.array([1, 0, 1, 0, 1, 0, 0], bool)
    family = np.array([2, 2, 4, 5, 6, 7, 8])
    strata = np.array([1, 1, 1, 1, 2, 2, 3])
    scores = np.array([1, 1, 0, 0, 9, 8, -1])
    weights = auc.family_draws(family, 40)
    np.testing.assert_array_equal(weights[0], weights[1])
    pos, neg = np.array([0, 2]), np.array([1, 3])
    expected = sum(
        (float(scores[i] > scores[j]) + 0.5 * (scores[i] == scores[j])) * weights[i] * weights[j]
        for i in pos
        for j in neg
    )
    np.testing.assert_array_equal(auc.concordance(pos, neg, scores, weights), expected)
    obs = auc.compare(target, strata, {"joint": scores, "placebo": np.zeros_like(scores)}, weights)
    assert obs["pairs"] == 5
    assert obs["unsupported_owners"] == 1
    assert obs["auc"]["joint"]["value"] == 0.6
    assert obs["auc"]["placebo"]["ci95"] == [0.5, 0.5]
    assert obs["joint_minus_placebo"]["value"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="no within-fit"):
        auc.compare(target, target, {"joint": scores, "placebo": scores}, weights)


def test_holdout_mask_changes_cannot_change_its_predictions(monkeypatch):
    monkeypatch.setattr(probe, "MODEL", dict(probe.MODEL, max_iter=2, min_samples_leaf=2))
    i = np.arange(72)
    axis = i % 3
    x = {"joint": np.column_stack((i % 6, i % 2))}
    target = i % 2 == 0
    base, splits = probe.crossfit(x, target, i, axis, axis)
    changed, _ = probe.crossfit(x, target ^ (axis == 0), i, axis, axis)
    assert len(splits) == 3
    for name, score in base.items():
        assert np.isfinite(score).all()
        np.testing.assert_array_equal(score[axis == 0], changed[name][axis == 0])


def test_judge_deletion_marginalizes_over_candidate_keys():
    from scripts.v34.slate_controls_routes import counterfactuals

    def f(x):
        return (x[:, 0] + 2 * x[:, 3]) ** 2

    counts = np.array([[2, 1, 3, 1, 0, 5], [1, 0, 2, 3, 0, 2]])
    hit = np.eye(6, dtype=int)[[1, 5]]
    comparisons = counterfactuals(f, counts, hit)
    for i in range(len(counts)):
        routes = np.repeat(np.arange(6), counts[i])
        alternatives = f(counts[i] - np.eye(6, dtype=int)[routes])
        expected = alternatives[routes // 2 == np.argmax(hit[i]) // 2]
        assert comparisons["same_proposer"][i] == pytest.approx(expected.mean())
        assert comparisons["uniform"][i] == pytest.approx(alternatives.mean())
    np.testing.assert_array_equal(comparisons["answer"], f(counts - hit))
    with pytest.raises(ValueError):
        counterfactuals(f, counts, hit * 0)
    with pytest.raises(ValueError):
        counterfactuals(f, counts, hit * 2)


def test_replay_keeps_first_measurement_and_rejects_changed_evidence(tmp_path):
    import hashlib

    output = tmp_path / "grade.json"
    sha = hashlib.sha256(b'{"score": 1}').hexdigest()
    probe.record(output, dict(score=1, process=2), sha)
    previous = output.read_bytes()
    probe.record(output, dict(score=1, process=3), sha)
    assert output.read_bytes() == previous
    with pytest.raises(ValueError, match="evidence changed"):
        probe.record(output, dict(score=0), sha)
    output.write_text('{"score": 2}')
    with pytest.raises(ValueError, match="evidence changed"):
        probe.record(output, dict(score=1), sha)
