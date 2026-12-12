"""Exhaustive synthetic oracle for the prospective panel's label-free bounds."""

import itertools
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from casmi.metric import grouped_rr
from scripts.discovery import panel_opportunity as audit


def _issue(rows, fallback):
    # A sufficient in-memory menu for the arithmetic. There are no labels,
    # acquisition files, stratum data or IDs to access.
    return SimpleNamespace(
        start=np.r_[0, np.cumsum([len(row[0]) for row in rows])],
        keys=np.array([chr(65 + i) * 14 for row in rows for i in range(len(row[0]))]),
        fallback=np.array(fallback),
        sha="c" * 64,
        **{
            name: np.concatenate([np.asarray(row[j], dtype=float) for row in rows])
            for j, name in enumerate(audit.SCORES)
        },
    )


def _oracle(scores):
    """Repeat the complete slate and call the standard judge once per hypothetical key."""
    n = len(scores)
    if not n:
        return np.empty(0)
    return grouped_rr(
        np.arange(0, n * n, n),
        np.eye(n, dtype=bool).ravel(),
        np.tile(scores, n),
        keys=np.tile([str(i) for i in range(n)], n),
    )


def _options(issued):
    for i, j in itertools.pairwise(issued.start):
        yield np.vstack(
            [np.column_stack([_oracle(getattr(issued, k)[i:j]) for k in audit.SCORES]), np.zeros(4)]
        )


def _menu():
    empty = ([],) * 4
    unchanged = ([3, 2], [3, 2], [0, 2], [0, 2])
    return _issue(
        [
            empty,
            ([4, 1, 2], [2, 1, 4], [3, 3, 4], [4, 3, 3]),
            empty,
            unchanged,
            ([2, 4], [4, 2], [0, -2], [-2, 0]),
            empty,
        ],
        [True, False, True, True, False, True],
    )


def _check(interval, values):
    np.testing.assert_allclose(
        [interval["lower"], interval["upper"]], [values.min(), values.max()], rtol=0, atol=2e-14
    )


def test_exhaustive_all_common_answers_and_fixed_count_assignments():
    issue = _menu()
    bounds = audit._bounds(issue)
    possible = list(_options(issue))
    # Exhaust every owner answer (including each miss) and every assignment of
    # two absent owners. Each answer vector is shared across both mixtures.
    rr = np.asarray(list(itertools.product(*possible)))
    changes = rr[:, :, 1::2] - rr[:, :, ::2]
    np.testing.assert_array_equal(bounds.lower, changes.min(0))
    np.testing.assert_array_equal(bounds.upper, changes.max(0))
    arbitrary = np.array([[1.7, -0.25, 0.1, -0.1], [0.4, -2, 1.25, -1.1]])
    all_means = []
    for pair in itertools.combinations(range(rr.shape[1]), 2):
        mask = np.isin(np.arange(rr.shape[1]), pair)
        means = np.stack(
            [(1 - w) * rr[:, ~mask].mean(1) + w * rr[:, mask].mean(1) for w in (0.15, 0.39)], axis=1
        )
        _check_report(bounds.aggregate(mask), means)
        _check(bounds.contrast(arbitrary, absent=mask), (means * arbitrary).sum((1, 2)))
        all_means.append(means)
    pooled = np.concatenate(all_means)
    report = bounds.blind(2)
    _check_report(report, pooled)
    _check(bounds.contrast(arbitrary, n_absent=2), (pooled * arbitrary).sum((1, 2)))
    assert report["owners"] == 6 and report["empty"] == 3 and report["fallback"] == 4
    assert report["movable"] == {"full": 2, "cleared": 2}
    assert report["keys_repeated_across_owners"] == 2
    assert not report["allow_promotion"] and not report["allow_evaluation"]
    assert "A" * 14 not in json.dumps(report, allow_nan=False)


def _check_report(summary, means):
    gains = means[:, :, 1::2] - means[:, :, ::2]
    _check(summary["all_four"], gains.mean((1, 2)))
    for j, weight in enumerate(("0.15", "0.39")):
        cell = summary["weighted"][weight]
        _check(cell["full"], gains[:, j, 0])
        _check(cell["cleared"], gains[:, j, 1])
        _check(cell["average"], gains[:, j].mean(1))
        _check(cell["full_minus_cleared"], gains[:, j, 0] - gains[:, j, 1])
        _check(cell["direct_full_minus_cleared"], means[:, j, 0] - means[:, j, 2])
        _check(cell["treatment_full_minus_cleared"], means[:, j, 1] - means[:, j, 3])


def test_an_answer_cannot_switch_with_the_prior():
    opposite = ([1, 2], [2, 1], [2, 1], [1, 2])
    bounds = audit._bounds(_issue([opposite, opposite], [False, False]))
    np.testing.assert_array_equal(bounds.lower, -np.full((2, 2), 0.5))
    np.testing.assert_array_equal(bounds.upper, np.full((2, 2), 0.5))
    report = bounds.blind(1)
    assert report["all_four"] == {"lower": 0, "upper": 0}
    for cell in report["weighted"].values():
        assert cell["average"] == {"lower": 0, "upper": 0}
        assert cell["full_minus_cleared"] == {"lower": -1, "upper": 1}


def test_only_empty_or_unchanged():
    for row in (([],) * 4, ([1.0, 1.0, 0.0],) * 4):
        bounds = audit._bounds(_issue([row, row], [True, True]))
        report = bounds.aggregate(np.array([True, False]))
        assert report["movable"] == {"full": 0, "cleared": 0}
        assert report["all_four"] == {"lower": 0, "upper": 0}
        assert not bounds.lower.any() and not bounds.upper.any()


def test_tolerances_are_relative_to_each_hypothetical_key():
    # 0 ties 9e-6 and 9e-6 ties 18e-6, whereas 0 and 18e-6 are separated.
    # 10.0001000005 ties 10 in just one direction under the relative rule.
    cells = [
        [],
        [0, 9e-6, 18e-6],
        [10, 10.0001000005],
        [-10, -10.0001000005],
        [1e-5, 0, np.nextafter(1e-5, np.inf), -1e-5],
        [8],
        [0.0] * 53,
        [*range(26, 2, -1), 2, 2, 1],
        [],
    ]
    start = np.r_[0, np.cumsum(list(map(len, cells)))]
    x = np.concatenate(cells)
    y = np.concatenate([cell[::-1] for cell in cells])
    a, b = audit._credits(start, x, y)
    np.testing.assert_array_equal(a, np.concatenate([_oracle(cell) for cell in cells]))
    np.testing.assert_array_equal(b, np.concatenate([_oracle(cell[::-1]) for cell in cells]))
    assert a[-2] == pytest.approx(0.02) and a[-1] == 0


def test_empty_and_very_wide_groups_cost_linear_memory():
    wide = np.zeros(20_000)
    a, b = audit._credits(np.array([0, 0, len(wide), len(wide)]), wide, wide)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a, sum(1 / r for r in range(1, 26)) / len(wide))


def test_reject_changed_score_slots_or_ambiguous_strata():
    with pytest.raises(ValueError, match="multiset"):
        audit._credits(np.array([0, 1, 2]), np.array([1, 2]), np.array([2, 1]))
    bounds = audit._bounds(_menu())
    for count in (False, True, 0, 6, 1.0):
        with pytest.raises(ValueError):
            bounds.blind(count)
    for mask in (np.ones(6, dtype=int), np.ones(5, dtype=bool), np.ones(6, dtype=bool)):
        with pytest.raises(ValueError):
            bounds.aggregate(mask)
    with pytest.raises(ValueError):
        bounds.contrast(np.ones((2, 4)))
    with pytest.raises(ValueError):
        bounds.contrast(np.ones((2, 4)), n_absent=2, absent=np.ones(6, dtype=bool))
    for c in (np.ones((4, 2)), np.full((2, 4), np.nan)):
        with pytest.raises(ValueError):
            bounds.contrast(c, n_absent=2)


def test_signed_issue_has_same_extrema_and_rejects_replacement(tmp_path):
    from test_discovery_panel_issue import synthetic

    from scripts.discovery.panel_issue import load

    root = tmp_path / "panel"
    pin = synthetic(root)
    issue = load(root, pin)
    bounds = audit.get_bounds(issue, issue_sha=pin)
    rr = np.asarray(list(itertools.product(*_options(issue))))
    effects = rr[:, :, 1::2] - rr[:, :, ::2]
    np.testing.assert_array_equal(bounds.lower, effects.min(0))
    np.testing.assert_array_equal(bounds.upper, effects.max(0))
    report = bounds.blind(1)
    assert report["issue"] == pin
    assert report["owners"] == 4 and report["empty"] == 1 and report["fallback"] == 2
    assert report["movable"] == {"full": 2, "cleared": 0}
    with pytest.raises(ValueError, match="commitment"):
        audit.get_bounds(issue, issue_sha="0" * 64)
    with pytest.raises(ValueError, match="changed issue contents"):
        audit.get_bounds(replace(issue, treatment=issue.direct), issue_sha=pin)
