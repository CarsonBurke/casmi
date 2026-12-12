from itertools import product

import numpy as np
import polars as pl
import pytest

from scripts.discovery import transport_bounds as b


def grid():
    data = np.array(list(product([3, 6], [0, 1], [0, 1])))
    return data[:, :2], data[:, 2].astype(bool)


def test_joint_balance_preserves_all_margins_and_requires_support():
    x, m = grid()
    w = b.balanced(x, m)
    np.testing.assert_allclose(w @ np.column_stack([x, m]), [3.75, 0.5, 0.15], atol=1e-7)
    assert w.sum() == pytest.approx(1)
    assert w[x[:, 0] > 3].sum() <= 0.5
    assert b.balanced(x, m, mean=7.0) is None
    assert b.balanced(x, np.zeros_like(m)) is None
    with pytest.raises(ValueError):
        b.balanced(x, m.astype(int))


@pytest.mark.parametrize(("gamma", "expected"), [(1, [0.5, 0.5]), (3, [0.25, 0.75]), (None, [0, 1])])
def test_odds_bounds_match_identical_acquisition_cells(gamma, expected):
    x, m = grid()
    p = b.Population.observed(x, m)
    actual = p.envelope(m[:, None].astype(float), [0], [1], gamma=gamma, cap=None, mean=3.75, share=None)
    np.testing.assert_allclose(actual[0], expected, atol=1e-9)
    problem, cost = p.problem(gamma=gamma, cap=None, mean=3.75, share=0.15, min_cap=True)
    bound = b.solve(cost, problem)
    if gamma is None:
        # 75% have three scans. At most 15% total can be masked.
        # The remaining ≥60% share two cells, each originally 1/8.
        assert bound == pytest.approx(2.4)
    else:
        assert bound is None


def test_missing_mass_has_both_population_and_outcome_costs():
    x, m = grid()
    pop = b.Population.observed(x, m)
    case = dict(gamma=1, cap=10, mean=3.75, share=0.15)
    constraints, cost = pop.problem(**case, missing=1)
    # Supported rows have 50% prevalence. At most 30% supported if target is 15%.
    assert b.solve(cost, constraints) == pytest.approx(0.70)
    z = np.zeros((len(m), 1))
    assert pop.envelope(z, [-1], [1], **case, missing=0.69) is None
    interval = pop.envelope(z, [-1], [1], **case, missing=0.8)
    np.testing.assert_allclose(interval, [[-0.8, 0.8]])


def test_no_invented_state_for_pure_cells():
    x, _ = grid()
    m = x[:, 0] == 6
    pop = b.Population.observed(x, m)
    r = pop.envelope(m[:, None], [0], [1], gamma=None, cap=None, mean=3.75, share=None)
    np.testing.assert_allclose(r[0], [0.25, 0.25])


def test_unsupported_target_mass_and_relatives():
    x = np.array([[3], [3], [2], [3], [2], [6]])
    family = np.array([0, 1, 1, 2, 3, 4])
    src = np.arange(len(x)) < 3
    w, held = b.overlap(x, src, ~src, family)
    np.testing.assert_allclose(w, [1 / 6, 1 / 6, 1 / 3, 0, 0, 0])
    np.testing.assert_array_equal(held, [False, False, False, True, True, False])
    family[-1] = 0
    with pytest.raises(ValueError, match="shared family"):
        b.overlap(x, src, ~src, family)


def test_cell_encoding_ignores_rank_and_mask_and_auc_excludes_relatives():
    f = pl.DataFrame(
        dict(
            scans=[4, 5, 5],
            band=["at_most_348"] * 3,
            has_positive=[True] * 3,
            has_negative=[False] * 3,
            multi_pmz=[False] * 3,
            outcome=[0, 1, 2],
            masked=[True, False, True],
        )
    )
    assert len(np.unique(b.cells(f), axis=0)) == 2
    x = b.cells(f, coarse=True)
    assert len(np.unique(x, axis=0)) == 1
    stats = b.conditional_auc(x, f["masked"].to_numpy(), np.array([1, 1, 2]), np.array([0.4, 0.6, 0.6]))
    assert stats == {"pairs": 1, "masked": 1, "members": 1, "auc": 0.5}


def test_repeated_family_weight_changes_both_means_and_target_mix():
    from scripts.discovery.transport_bounds_precision import errors

    x = np.array([[3], [3], [6], [3], [6], [6]])
    y = np.array([[1.0], [0.0], [1.0], [0.0], [1.0], [0.0]])
    src = np.arange(6) < 3
    draws = np.array([[1.0, 1, 1, 1, 1, 1], [2, 1, 2, 4, 1, 2]])
    answer = errors(x, src, ~src, y, draws)
    np.testing.assert_allclose(answer[:, 0], [(0.5 + 2 - 1) / 3, (4 * (2 / 3) + 3 - 1) / 7])
    with pytest.raises(ValueError, match="missing cell"):
        errors(x, src & (x[:, 0] == 3), ~src, y, draws)
    with pytest.raises(ValueError, match="invalid family draw"):
        errors(x, src, ~src, y, draws * 0)


def test_new_pair_preserves_ledger_and_reports_every_field(monkeypatch):
    from scripts.discovery import transport_bounds_pair as cli

    n = 845
    ids = np.arange(n)
    m = ids % 4 == 0
    m[1:101:4] = True
    assert m[:839].sum() == 235
    selection = np.arange(n + 1) > 0
    panel = pl.DataFrame({"uid": ids})
    weights = pl.DataFrame(
        dict(
            family=ids,
            eligible=ids < 490,
            host=np.ones(n),
            scans=3 + 3 * (ids % 3 == 0),
            band=np.where((ids // 2) % 2, "at_most_348", "348_to_550"),
            has_positive=np.ones(n, bool),
            has_negative=np.zeros(n, bool),
            multi_pmz=np.zeros(n, bool),
        )
    )
    calls = []
    scores = {}
    for i, suffix in enumerate(cli.screen.ROW_NAMES.values()):
        scores["control" + suffix] = np.full(n + 1, 0.25)
        scores["trial" + suffix] = np.r_[0.0, np.full(n, 0.25 + i * 0.1)]

    def recorded(data, a, b):
        calls.append((data, a, b))
        return panel, {}, scores, {"trial": {"cumulative": "tracked"}}

    monkeypatch.setattr(cli.screen, "read_pair", recorded)
    monkeypatch.setattr(cli.deltas, "exact_roster", lambda *_: (panel, {"c3": m, "v13_C1C2": ~m}, selection))
    monkeypatch.setattr(cli.acquisition_replay, "frozen", lambda *_: weights)
    monkeypatch.setattr(cli.purge, "exclusion", lambda *_: ids >= 839)
    report = cli.analyze("data", "control", "trial")
    assert calls == [("data", "control", "trial")]
    assert report["bindings"]["trial"]["cumulative"] == "tracked" and not report["allow_promotion"]
    for i, key in enumerate(cli.screen.ROW_NAMES):
        assert report["host"]["joint"]["outcomes"][key] == pytest.approx(0.1 * i)
        lo, hi = report["bounds"]["unrestricted"]["free"]["joint"][key]
        np.testing.assert_allclose([lo, hi], [0.1 * i] * 2, atol=1e-9)
    scores["control_clear"][2] = np.nan
    with pytest.raises(ValueError, match="bad RR"):
        cli.analyze("data", "control", "trial")
