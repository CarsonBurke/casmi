"""Synthetic ranks only. No archives or hidden data."""

import numpy as np
import pytest

from scripts.discovery import target_premise as t


def exact(reach, score, head, generated=0.0):
    m = np.array([reach, score, head, generated])
    return t.Population(m, m)


def test_all_errors_at_rank_two():
    # 40% rank 1, 30% rank 2, 30% omitted. The rank-two-only profile
    # saturates the upper possible tail credit, so the moments identify it.
    pop = exact(0.7, 0.55, 0.4)
    score, p = pop.game(1)
    assert score == pytest.approx(0.7)
    assert p[0] == pytest.approx(1)
    assert pop.required(0.65, 0) == pytest.approx(2 / 3)
    assert pop.required(0.7, 0.1) == pytest.approx(1 + 0.96 * 0.04 / 0.15)
    assert pop.game(1, 0.8, 0.1)[0] == pytest.approx(0.55 + 0.8 * 0.15 - 0.96 * 0.04)


def test_equal_regret_for_every_tail_rank_identifies_the_game_value():
    # Equal weighted losses provide a witness against any k-rival strategy.
    # Uniform sampling realizes the same value for every possible histogram.
    x = np.zeros_like(t.RR)
    x[0] = 0.3
    x[1:25] = 0.02 / (1 - t.RR[1:25])
    p = exact(*(t.MOMENTS @ x))
    for k in (1, 9, 24):
        score, menu = p.game(k)
        assert score == pytest.approx(t.RR @ x + k * 0.02)
        assert menu.sum() == pytest.approx(k)
    assert p.minimum(t.GEN.astype(float)) == pytest.approx(0)


def test_uniform_interval_sampler_exact_budget_and_margins():
    want = np.zeros(t.K)
    want[:7] = [0.75, 0.5, 1, 0, 0.25, 0.25, 0.25]
    agendas = [t.menu(want, i / 4) for i in range(4)]
    assert all(len(np.unique(a)) == 3 for a in agendas)
    got = np.bincount(np.concatenate(agendas) - 2, minlength=t.K) / 4
    np.testing.assert_array_equal(got, want)
    with pytest.raises(ValueError, match="budget"):
        t.menu(want * 0.5, 0)


def test_impossible_moments_and_empty_tail():
    with pytest.raises(ValueError, match="infeasible"):
        exact(0.9, 0.6, 0.1)
    with pytest.raises(ValueError, match="infeasible"):
        exact(0.9, 0.5, 0.1, 0.55)
    with pytest.raises(ValueError, match="tail"):
        exact(0.2, 0.2, 0.2).required(0.6, 0)


def test_route_credit_does_not_fix_tail_mass():
    p = exact(0.8, 0.6, 0.4, 0.2)
    assert p.span((1 - t.RR) * t.GEN) == pytest.approx([0.0, 0.2])
    assert p.span((1 - t.RR) * ~t.GEN) == pytest.approx([0.0, 0.2])


def test_band_worst_score_preserves_joint_moments():
    # Worst recovery occurs at the minimum reachable tail and minimum RR.
    # Replacing the denominator by its own minimum would overstate it.
    p = t.Population(np.array([0.70, 0.50, 0.40, 0.0]), np.array([0.80, 0.55, 0.40, 0.0]))
    assert p.required(0.65, 0) == pytest.approx(0.75)
    assert p.game(24, 0.75)[0] == pytest.approx(0.65)


def test_direct_histogram_respects_ties_at_cutoff_and_misses():
    # First owner ties at ranks 25 and 26. Second has no correct candidate.
    # Third has a correct key without a score. Last ties for first.
    truth = np.zeros(30, bool)
    truth[[25, 27, 28]] = True
    generated = np.zeros(30, bool)
    generated[25] = True
    fixed = dict(
        start=np.array([0, 26, 27, 28]),
        truth=truth,
        weight=np.array([0.4, 0.2, 0.1, 0.3]),
        score=np.r_[np.ones(24), 0, 0, 1, np.nan, 0.5, 0.500001],
        generated=generated,
        prior_rr=np.array([0.02, 0, 0, 0.75]),
    )
    x = np.zeros_like(t.RR)
    x[[0, 1, -1]] = [0.15, 0.15, 0.2]
    np.testing.assert_allclose(t.direct_mass(fixed)[0], x)
    fixed["prior_rr"][0] = 1 / 25
    with pytest.raises(AssertionError):
        t.direct_mass(fixed)


def test_archive_ties_and_cutoff():
    from scripts.discovery.target_premise_shift import decode_rr

    positions = decode_rr([0, 1.0, 0.75, 0.02])
    np.testing.assert_allclose(positions[:, :2], [[0, 0], [1, 0], [0.5, 0.5], [0, 0]])
    assert positions[-1, -1] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="non-unique"):
        decode_rr([0.9999])


def test_arbitrary_mixture_shift():
    from scripts.discovery.target_premise_shift import min_tv

    # Two possible local distributions, each concentrated at one rank.
    # The mean credit target can be reproduced by mixing the extremes.
    x = np.eye(t.K)[[0, -1]]
    assert min_tv(x, 0.25, 0.25)["min_tv"] == pytest.approx(0)
    assert min_tv(x[:1], 0.23, 0.27)["min_tv"] == pytest.approx(0.5)
    assert exact(0.8, 0.5, 0.4).tail_means() == pytest.approx([0.25, 0.25])


def test_whole_law_with_unobserved_answers():
    # The rank-two-only point has 40% head, 30% tail, 30% missed.
    pop = exact(0.7, 0.55, 0.4)
    head, tail, _ = np.eye(25)[:3]
    assert pop.full_tv([head, tail])["min_tv"] == pytest.approx(0.3)
    assert pop.full_tv([head, tail, np.zeros_like(head)])["min_tv"] == pytest.approx(0)
    with pytest.raises(ValueError, match="overfull"):
        pop.full_tv([head + tail])
