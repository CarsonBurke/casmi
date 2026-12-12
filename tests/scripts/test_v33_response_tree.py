"""Small physical and adversarial controls for the single-scan tree."""

import numpy as np
import polars as pl
import pytest

from scripts.v33.response_tree import augment, margin, split
from scripts.v33.response_tree_features import design


def example():
    # Two nonempty scans separated by an empty train scan.
    x = np.zeros((5, 2, 78), np.float32)
    x[0, 0, [0, 2, 60]] = np.log1p([2, 1, 3])
    x[1, 0, [0, 2]] = np.log1p([2, 2])
    x[1, 1, [0, 5]] = np.log1p([1, 1])
    x[2, 1, [20, 22]] = np.log1p([1, 1])
    x[3, 0, [40, 42]] = np.log1p([1, 1])
    x[4, 1, [0, 5]] = np.log1p([1, 1])
    q = np.zeros((5, 8), np.float32)
    q[:, 4] = np.log([0.5, 0.25, 0.25, 0.1, 0.9]) / 4
    q[:, 0] = [0.1, 0.2, 0.6, 0.3, 0.4]
    return x, q, np.array([0, 3, 3, 5])


def test_opportunities_use_candidate_support_and_within_scan_relative_intensity():
    x, q, off = example()
    data = design(x, q, off, [0])
    assert len(data.names) == len(set(data.names)) == len(data.parity)
    f = dict(zip(data.names, data.values[0], strict=True))
    # Ion 0 has two paths, one of which is a no-loss path.
    assert f["unique_weight_d01_no_loss"] == pytest.approx(0.5 / 2)
    # Ion 1 supports both structures through different channels.
    assert f["shared_weight_d01_no_loss"] == pytest.approx(0.25)
    assert f["shared_weight_d01_water"] == pytest.approx(-0.25)
    assert f["wins_weight_any_count"] == pytest.approx(0.5 - 0.25)
    assert f["wins_tilt_any_count"] == pytest.approx((4 - 1) / 6)
    assert f["ambiguity_any_count"] == pytest.approx(1 / 3)
    q[:3, 4] -= 0.05
    np.testing.assert_allclose(data.values, design(x, q, off, [0]).values, atol=1e-6)


def test_permutation_and_omitted_companion():
    x, q, off = example()
    orig = design(x, q, off, [0, 2])
    ix = [2, 0, 1, 4, 3]
    other = design(x[ix], q[ix], off, [2, 0], chunk=1)
    np.testing.assert_allclose(orig.values, other.values[::-1], atol=1e-7)
    x[3:] = np.nan
    q[3:] = np.nan
    np.testing.assert_array_equal(design(x, q, off, [0]).values, orig.values[:1])
    with pytest.raises(ValueError, match="nonfinite"):
        design(x, q, off, [2])
    with pytest.raises(ValueError, match="empty"):
        design(x, q, off, [1])


def test_swap_augmentation_and_ties_preserve_sign_even_for_biased_tree():
    x, q, off = example()
    d = design(x, q, off, [0, 2])
    rev = design(x[:, ::-1], q, off, [0, 2])
    np.testing.assert_array_equal(d.swapped(), rev.values)
    fit_x, fit_y = augment(d, np.array([False, True]))
    np.testing.assert_array_equal(fit_x, np.vstack((d.values, rev.values)))
    np.testing.assert_array_equal(fit_y, [0, 1, 1, 0])

    class BiasedModel:
        def predict(self, a, raw_score, num_threads):
            assert raw_score
            return 3.5 + (a[:, d.names.index("wins_weight_any_count")] > 0)

    model = BiasedModel()
    score = margin(model, d)
    assert np.any(score)
    np.testing.assert_array_equal(score, -margin(model, rev))
    x[:, 1] = x[:, 0]
    np.testing.assert_array_equal(margin(model, design(x, q, off, [0, 2])), 0)


@pytest.mark.parametrize("key", ["formula", "component"])
def test_local_split_rejects_overlap(key):
    p = pl.DataFrame({"formula": ["A", "B"], "component": ["c1", "c2"], "fold": [1, 0]})
    np.testing.assert_equal(split(p), [False, True])
    with pytest.raises(ValueError, match="leakage"):
        split(p.with_columns(pl.lit("same").alias(key)))


def test_judge_half_ties_and_cluster_size_weighting():
    from scripts.v33.response_tree_grade import comparison

    # Large group contributes three ties for X, small group two correct directions.
    ref = np.zeros((4, 2))
    trial = np.asarray([[0, -1]] * 3 + [[1, -1]])
    result = comparison(trial, ref, np.array(["A", "A", "A", "B"]), draws=256)
    assert result["components"] == 2
    assert result["net_correct_directions"] == 2.5
    assert result["tree"]["single"] == 0.8125
    assert result["tree"]["ties"] == 0.375
    assert result["ci95"]["single"] == [0.25, 0.5]


def test_judge_detects_changed_margin_or_axis(tmp_path):
    from scripts.v33 import response_judge as judge
    from scripts.v33.response_tree import digest, publish
    from scripts.v33.response_tree_grade import frozen

    model = tmp_path / "model.txt"
    model.write_text("stub")
    record = {"model": digest(model), "projection": judge.PROJECTION, "pairs": judge.PAIRS}
    fit_hash = publish(tmp_path / "fit.json", record)
    tape = tmp_path / "margins.npy"
    a = np.ones((1, 2), np.float32)
    np.save(tape, a)
    sha = publish(tmp_path / "receipt.json", {"margins": digest(tape), "fit": fit_hash, "roster": "order1"})
    np.testing.assert_array_equal(frozen(tmp_path, sha, "order1"), a)
    with pytest.raises(ValueError, match="axis"):
        frozen(tmp_path, sha, "order2")
    np.save(tape, -a)
    with pytest.raises(ValueError, match="protocol input changed"):
        frozen(tmp_path, sha, "order1")
