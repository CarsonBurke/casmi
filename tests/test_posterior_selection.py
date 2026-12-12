"""Oracle and failure cases for family-level replay of a fixed search."""

from itertools import combinations

import numpy as np
import pytest

from casmi.eval.replay import paired
from scripts.posterior.selection import (
    MASKED,
    MEMBER,
    _contrasts,
    _inputs,
    _stability,
    held_choices,
    selection_report,
)


@pytest.fixture
def competition():
    # Multiple views, including views outside the selection estimand.
    family = np.repeat(np.arange(32), 4)
    position = np.arange(len(family)) % 4
    cells = {
        MEMBER: (position == 0) | ((position == 1) & (family % 2 == 0)),
        MASKED: (position == 2) | ((position == 1) & (family % 3 == 1) & (family % 2 == 1)),
    }
    cells["v13_C3"] = ~cells[MEMBER]
    arms = {
        "a": np.tile([1.0, 0.5, 0.25, 0.0], 32),
        "b": np.where(family % 5 == 1, 0.0, 1.0),
        "c": np.where(family % 4, 1.0, 0.0),
    }
    anchor = {"z": np.ones(len(family))}
    return family, family % 4, cells, arms, anchor


def test_hold_entire_families_out_including_nonprimary_views(competition):
    family, _, cells, arms, _ = competition
    rr = np.column_stack(list(arms.values()))
    choices = held_choices(family, cells, rr)
    for i, choice in enumerate(choices):
        selected = family != i
        m = rr[selected & cells[MEMBER]].mean(0)
        c = rr[selected & cells[MASKED]].mean(0)
        assert choice == np.argmax(0.85 * m + 0.15 * c)
        # Alter the entire held family, including unsupported views.
        changed = rr.copy()
        changed[~selected] = 1 - rr[~selected]
        assert held_choices(family, cells, changed)[i] == choice
    rr[~(cells[MEMBER] | cells[MASKED])] = [0, 0, 1]
    np.testing.assert_array_equal(held_choices(family, cells, rr), choices)


def test_no_anchor_selection_and_same_paired_draws_as_independent_grader(competition):
    family, folds, cells, arms, anchor = competition
    report = selection_report(*competition, control="a", draws=539)
    assert report["allow_promotion"] is False
    assert report["naive_winner"] in arms
    assert report["held"]["fold"]["exact"] < 1
    assert sum(report["held"]["family"]["choices"].values()) == 32
    assert sum(report["held"]["fold"]["choices"].values()) == 4
    assert sum(report["stability"]["wins"].values()) == 539
    all_names = list(arms | anchor)
    baseline = paired(family, cells, arms | anchor, list(combinations(all_names, 2)), draws=539)
    assert report["scores"] == baseline["scores"]
    assert set(report["contrasts"]) == set(baseline["contrasts"])
    for pair, values in baseline["contrasts"].items():
        for cell, old in values.items():
            actual = report["contrasts"][pair][cell]
            np.testing.assert_allclose(actual["delta"], old["delta"])
            np.testing.assert_allclose(actual["ci95"], old["ci95"])
    # Replacing a perfect anchor with a complete failure cannot change any selection.
    alt = selection_report(family, folds, cells, arms, {"z": 1 - anchor["z"]}, control="a", draws=539)
    assert report["stability"] == alt["stability"]
    assert report["held"]["family"]["exact"] == alt["held"]["family"]["exact"]


def test_maximum_statistic_and_directional_shift_match_brute_force():
    scores = np.array([[0.0, 0.5, 1.0], [0.5, 0.4, 1.0], [0.6, 0.7, 1.0], [0.1, 0.6, 1.0], [0.0, 0.8, 0.2]])
    pairs, crit = _contrasts({"exact": scores}, ["a", "b", "c"])
    centered = []
    for i, j in combinations(range(3), 2):
        diff = scores[:, i] - scores[:, j]
        centered.append(diff[1:] - diff[0])
    z = np.array([np.abs(c) / c.std(ddof=1) for c in centered])
    assert crit == pytest.approx(np.quantile(z.max(axis=0), 0.95))
    for rec, c in zip(pairs.values(), centered, strict=True):
        out = rec["exact"]
        half = crit * c.std(ddof=1)
        np.testing.assert_allclose(out["simultaneous95"], [out["delta"] - half, out["delta"] + half])
        assert out["shift_for_80pct_power"] == pytest.approx(half - np.quantile(c, 0.2))
        assert out["reverse_shift_for_80pct_power"] == pytest.approx(half - np.quantile(-c, 0.2))


def test_null_search_subtracts_true_arm_offsets_and_replays_unused_winner():
    full = np.array([[0.3, 0.6], [0.2, 0.7], [0.7, 0.4]])
    unused = np.array([[0.7, 0.2], [0.5, 0.8]])
    s = _stability(full, unused, ["a", "b"], 0)
    assert s["wins"] == {"a": 1, "b": 1}
    assert s["mean_in_bag_gain"] == pytest.approx(0.25)
    assert s["mean_unused_gain"] == pytest.approx(-0.25)
    assert s["mean_optimism"] == pytest.approx(0.50)
    assert s["equal_means"]["mean_best_gain"] == pytest.approx(0.10)


def test_identical_arms_tie_in_registration_order(competition):
    fam, fold, cells, arms, _ = competition
    trial = {"first": arms["a"], "second": arms["a"]}
    report = selection_report(fam, fold, cells, trial, {}, control="first", draws=144)
    assert report["naive_winner"] == "first"
    assert report["stability"]["equal_means"]["p95_best_gain"] == 0
    assert report["contrasts"]["first - second"]["exact"]["simultaneous95"] == [0, 0]


def test_reject_leakage_or_ambiguous_score_menus(competition):
    family, fold, cells, arms, fixed = competition
    with pytest.raises(ValueError, match="anchor"):
        selection_report(family, fold, cells, arms, arms, control="a", draws=1)
    split = fold.copy()
    split[0] = 2
    with pytest.raises(ValueError, match="spans folds"):
        selection_report(family, split, cells, arms, fixed, control="a", draws=1)
    with pytest.raises(ValueError, match="invalid RR"):
        selection_report(family, fold, cells, arms | {"bad": family}, fixed, control="a", draws=1)
    with pytest.raises(ValueError, match="overlap"):
        selection_report(family, fold, cells | {MASKED: cells[MEMBER]}, arms, fixed, control="a", draws=1)


def test_reject_unbound_prepare_before_any_data_read(tmp_path, monkeypatch):
    from scripts.posterior import selection

    monkeypatch.setattr(selection, "verify_inputs", lambda _: ({}, "posthoc"))
    with pytest.raises(ValueError, match="different canonical"):
        _inputs(tmp_path, tmp_path)
