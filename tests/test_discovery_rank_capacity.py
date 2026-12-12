"""Exact small contradiction, packing and score-sweep fixtures."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from casmi import metric
from scripts.discovery import rank_capacity as cap
from scripts.discovery import rank_capacity_read as read
from scripts.discovery.rank_capacity_witness import line


def test_positive_circuit_is_exact_in_original_coordinates():
    # Separate every owner, but one linear head cannot satisfy all three.
    x = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    d = cap.Differences(x, np.array([0, 2, 4]), np.array([1, 3, 5]), signs=())
    assert all(d.feasible(np.array([j])) for j in range(3))
    proof = d.circuit(np.arange(3))
    assert proof is not None and not d.feasible(np.arange(3))
    assert d.breaks(proof, 0, 1)
    ids, w = proof
    assert len(ids) == 3 and len(set(w)) == 1


def test_reject_numerical_zero_that_is_not_exact():
    # The two rounded differences look opposite, but subtracting the
    # original observations as dyadics leaves a nonzero second component.
    x = np.array([[1.0, 1.0], [0.0, 0.0], [0.0, 2.0**-70], [1.0, 1.0]])
    d = cap.Differences(x, np.array([0, 2]), np.array([1, 3]), signs=())
    np.testing.assert_array_equal(d.search[0], -d.search[1])
    assert d.certify(np.arange(2)) is None
    assert d.circuit(np.arange(2)) is None


def test_monotone_and_alias_cases_are_separate():
    x = np.array([[2.0, 0.25], [3.0, 0.25], [0.0, 0.0], [0.0, 0.0]])
    d = cap.Differences(x, np.array([0, 2]), np.array([1, 3]), signs=(0,))
    assert d.feasible(np.array([0]))
    assert d.circuit(np.array([0]), signed=True) is not None
    assert not d.feasible(np.array([0]), signed=True)
    flags = read.local(d, np.array([0, 1]), 2)
    np.testing.assert_array_equal(flags["signed"], [-1, 0])
    np.testing.assert_array_equal(flags["free"], [1, 0])
    np.testing.assert_array_equal(d.alias, [False, True])


def test_determinant_verifier_handles_large_integers_and_row_swaps():
    t = 10**87 + 17
    rows = [[0, 2 * t, 2 * t], [t, 0, -t], [-t, -t, 0]]
    w = cap.positive_null(rows, [0, 1])
    assert w is not None and w[1] == w[2] == 2 * w[0]
    rows[-1][-1] += 1
    assert cap.positive_null(rows, [0, 1]) is None


def test_high_dimensional_exact_support():
    rng = np.random.default_rng(21)
    a = rng.integers(-5000, 5000, (29, 29)).astype(float) * 2**-13
    x = np.vstack((a, -a.sum(0), np.zeros(29)))
    d = cap.Differences(x, np.arange(30), np.full(30, 30))
    assert d.certify(np.arange(30)) is not None
    assert d.circuit(np.arange(30)) is not None


def test_multiple_edges_do_not_overcharge_one_owner():
    owner = np.array([0, 0, 0, 1, 2, 3])
    sets = [np.array([0, 3]), np.array([1, 4]), np.array([2, 5])]
    weights = [Fraction(1, 4)] * 4
    got = cap.packed_loss(sets, owner, weights)
    assert 0 < got <= cap.tie_loss(3) / 4
    assert cap.min_failures(sets, owner) == 1
    assert float(got) == pytest.approx(float(cap.tie_loss(3) / 4), abs=1e-6)
    assert cap.tie_loss(1) == Fraction(1, 4)
    lo = min(
        sum(weights[q] * cap.tie_loss(np.count_nonzero(mask & (owner == q))) for q in range(4))
        for mask in map(np.array, product([False, True], repeat=len(owner)))
        if all(mask[s].any() for s in sets)
    )
    assert got <= lo


def test_integral_round_up_of_fractional_owner_cover():
    sets = [np.array([0, 1]), np.array([0, 2]), np.array([1, 2])]
    owner = np.arange(3)
    assert cap.min_failures(sets, owner) == 2
    assert cap.packed_loss(sets, owner, [Fraction(1, 3)] * 3) == Fraction(1, 8)


def test_tie_aware_cell_search_respects_cutoff_and_simultaneous_events():
    # The first group crosses a 25-way tie and the second loses its lead
    # at t=0.4. The best interior is just before that second change.
    owner = np.repeat([0, 1], [26, 2])
    s = np.r_[0.0, np.zeros(25), 0.4, 0.0]
    d = np.r_[1.0, np.zeros(25), 0.0, 1.0]
    truth = np.zeros(len(s), bool)
    truth[[0, 26]] = True
    start = np.array([0, 26])
    a = start[owner[~truth]]
    b = np.flatnonzero(~truth)
    step = line(s, d, a, b, owner, np.array([0.8, 0.2]), -1.0, 1.0)
    assert 1e-5 < step < 0.4 - 1e-5
    np.testing.assert_allclose(metric.grouped_rr(start, truth, s + step * d), 1.0)


def test_coordinate_proposal_agrees_with_dense_probe():
    rng = np.random.default_rng(51)
    owner = np.repeat(np.arange(7), 4)
    start = np.arange(0, len(owner), 4)
    b = np.flatnonzero(np.arange(len(owner)) % 4)
    a = start[owner[b]]
    s, d = rng.normal(size=(2, len(owner)))
    w = np.full(7, 1 / 7.0)
    t = line(s, d, a, b, owner, w, -3.0, 3.0)
    probes = np.r_[t, np.linspace(-3.0, 3.0, 2001)]
    z = s[:, None] + d[:, None] * probes
    better, tied = metric.place(z[b], z[a])
    score = w @ metric.expected_rr(better.reshape(7, 3, -1).sum(1), tied.reshape(7, 3, -1).sum(1))
    assert score[0] >= score.max() - 1e-12
