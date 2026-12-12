import numpy as np
import pytest

from scripts.discovery import unified_conditional as policy


def projected(x, y, p):
    return policy.conditional(policy.normalize(x)[0], policy.normalize(y)[0], p)


def test_conserves_mass_and_cancels_search_offsets():
    x = np.array([1.0, 2.0, 4.0])
    y = np.array([13.0, 13.0, -4000.0])
    q = projected(x, y, 0.15)
    np.testing.assert_allclose(q, projected(x + 2200, y - 1500, 0.15))
    assert np.exp(q[:3]).sum() == pytest.approx(0.85)
    assert np.exp(q[3:]).sum() == pytest.approx(0.15)
    assert np.diff(q[:2])[0] == pytest.approx(1.0)
    assert policy.grade.rank(q, np.array([0, 0, 0, 1, 0, 0], bool))[1] == 1
    assert np.argmax(q) == 2


def test_empty_and_duplicate_cases():
    np.testing.assert_allclose(projected([1.0, 2.0], [], 0.4), policy.normalize([1.0, 2.0])[0])
    with pytest.raises(ValueError):
        projected([], [1], 0.1)
    with pytest.raises(ValueError):
        projected([2], [np.nan], 0.1)
    with pytest.raises(ValueError):
        projected([1], [1], 1)
    q = projected(np.zeros(25), np.zeros(25), 0.5)
    mask = np.arange(50) == 49
    counts = policy.grade.rank(q, mask)
    assert counts == (0, 49)
    assert policy.grade.credit(np.array(counts))[2] == 0.5


def test_constant_fixed_policy_threshold():
    draw = np.array([[-0.15, 0.1], [-0.1, 0.1], [0.0, 0.1], [-0.15, 0.0]])
    out = policy.endpoints(draw[0], draw)
    assert out["point"] == pytest.approx(0.6)
    assert out["zero_absent_draws"] == 1
    assert out["ci95"][0] < 0.1 < 0.9 < out["ci95"][1]


def test_exact_mix_and_anchoring():
    n = 100
    missed = np.arange(n) % 5 == 0
    counts = np.zeros((n, 3, 2), np.int32)
    counts[missed, 0, 0] = 25
    new = np.zeros((n, 2, 2), np.int32)
    new[~missed, 0, 0] = 1
    report = policy.summarize(
        dict(missing=missed, counts=counts, family=np.arange(n)),
        new,
        np.zeros((n, 4)),
        policy.grade.credit(counts[:, 0]),
    )
    assert report["illustrative"]["delta"][0] == pytest.approx(0.15)
    assert report["population"]["delta"][0] == pytest.approx(1.5 * 446 / 18038 - 0.5)
    assert report["population"]["break_even"]["point"] == pytest.approx(1 / 3)


def test_head_advantage_excludes_offsets_preserves_equal_probability_ties():
    from scripts.discovery import unified_conditional_ceiling as oracle

    x = np.tile([0.25, 0.5, 0.75, 1.0], 50)
    positives = np.tile([True, True, False, False], 50)
    cuts = oracle.separation(
        np.stack((x, -x, np.ones_like(x)), 1), positives, ~positives, np.arange(len(x)) // 4, draws=100
    )
    np.testing.assert_allclose(cuts["auc"], [0, 1, 0.5])
    np.testing.assert_allclose(cuts["ci95"], [[0, 0], [1, 1], [0.5, 0.5]])
    f, g = oracle.features(np.array([11.0, 11.0]), np.array([2.0, 2.0]))
    assert f == 0 and g == -9
    advantage, gap = oracle.features(np.array([0.0, 0.0]), np.array([0.0]))
    assert np.exp(advantage) == pytest.approx(2.0) and gap == 0
