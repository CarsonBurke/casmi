import numpy as np
import pytest
from scipy.optimize import check_grad

from scripts.discovery import leader_channel_utility as utility


def test_mixed_summary_is_shift_independent_and_neutral_on_singletons():
    owner = np.array([0, 0, 0, 1, 1, 2])
    generated = np.array([False, False, True, True, True, False])
    raw = np.array([1.0, 0.0, -1.0, 2.0, -8.0, 6.0])
    physical = np.arange(18).reshape(-1, 3) / 18
    a = utility.summarize(owner, generated, raw, physical)
    b = utility.summarize(owner, generated, raw + 8, physical)
    assert a.mixed.tolist() == [True, False, False]
    np.testing.assert_allclose(a.confidence, b.confidence)
    np.testing.assert_allclose(a.odds, b.odds)
    np.testing.assert_allclose(a.odds[0], utility.policy.head_odds(raw[:3], generated[:3]))
    assert not a.inverse[1:].any() and not a.confidence[1:].any()
    np.testing.assert_allclose(
        a.inverse[0], 4 * np.r_[physical[2] - physical[0], physical[2, 0] - physical[1, 0]]
    )
    np.testing.assert_array_equal(a.slots[0, :, 0], [0, 2])


@pytest.mark.parametrize("generated_answer", [True, False])
def test_crossing_cost_is_exact_rr_loss_including_rank_25(generated_answer):
    generated = np.arange(62) >= 31
    owner = np.zeros(len(generated), dtype=int)
    raw = -np.tile(np.arange(31), 2).astype(float)
    heads = utility.summarize(owner, generated, raw, np.zeros((len(owner), 3)))
    target = np.array([int(generated_answer)])
    for i in (1, 4, 24, 25, 26):
        truth = (generated == generated_answer) & (raw == -(i - 1))
        p = utility.rivals(heads.slots, raw, truth, target)
        for multiplier in (-27.3, -2.2, 0.5, 1.1, 27.3):
            score = raw + generated * multiplier
            rank = 1 + (score > score[truth]).sum()
            expected = (1 / i if i <= 25 else 0) - (1 / rank if rank <= 25 else 0)
            actual = p.cost[p.gap + p.sign * multiplier < 0].sum()
            assert actual == pytest.approx(expected)
            assert len(p.cost) == max(26 - i, 0)


def test_utility_gradient_and_direction():
    p = utility.Crossings(
        owner=np.array([0, 0, 1, 1]),
        sign=np.array([1, 1, -1, -1]),
        gap=np.array([-1.3, 1.7, -3.4, 0.1]),
        cost=np.array([0.5, 0.2, 0.5, 0.1]),
    )
    x = np.array([[1.0, 0.1, 1.0], [1.0, -0.1, -1.0]])
    initial = np.array([0.0, 0.4, 0.7])
    args = (x, p, p.cost)
    assert (
        check_grad(
            lambda b: utility.objective(b, *args)[0], lambda b: utility.objective(b, *args)[1], initial
        )
        < 1.0e-6
    )
    model = utility.fit(("delta",), x[:, 1], x[:, 2:], np.array([1, 0]), p)
    assert model.coef[2] > 0
    assert model.coef[1] >= 0
