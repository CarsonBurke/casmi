"""Synthetic checks for the V35 fit permutation and held acquisition judge."""

import numpy as np
import pytest

from scripts.v35 import choices, hold
from scripts.v35 import hold_judge as judge


def test_relabeling_changes_only_the_relative_training_target():
    # A complete four-way cell and a binary cell, including a global-only scan.
    width = np.array([4, 4, 4, 4, 2, 2])
    owner = np.repeat(np.arange(6), width)
    candidate = np.r_[np.tile(np.arange(4), 4), 4, 5, 4, 5]
    axes = dict(
        start=np.r_[0, width.cumsum()],
        ion_off=np.r_[0, np.repeat([2, 0, 3, 1, 1, 2], width).cumsum()],
        candidate=candidate,
    )
    obs = np.zeros((axes["ion_off"][-1], 16), np.float32)
    obs[:, 4] = 1
    g = np.ones((len(owner), 4), np.float32)
    g[:, 0] = 1 + np.arange(len(owner))
    obs[:, -2:] = np.repeat(g[:, 1::-1], np.diff(axes["ion_off"]), axis=0)

    def pack(labels):
        layout = axes | dict(candidate=labels)
        packed = choices._pack_uniform(layout | dict(owner=owner), layout | {"obs": obs, "global": g})
        choices._validate(packed, empty_queries=1)
        slots = packed["global"][:, 0].astype(int) - 1
        correct = slots[packed["start"][:-1] + packed["target"]]
        np.testing.assert_array_equal(np.sort(correct), np.flatnonzero(owner == labels))
        return packed

    original = pack(candidate)
    swapped = pack(candidate ^ 1)
    assert np.all(original["target"] != swapped["target"])
    for key in ("start", "ion_off", "global", "obs"):
        np.testing.assert_array_equal(original[key], swapped[key])


def test_anonymous_held_ions_restore_with_empty_scans_and_float64_scores(monkeypatch):
    width = np.tile([2, 4, 6], 2454)  # 29,448 slots
    start = np.r_[0, width.cumsum()]
    count = np.repeat(width // 2 - 1, width)
    off = np.r_[0, count.cumsum()]
    g = np.zeros((start[-1], 4), np.float32)
    g[:, 0] = np.arange(len(g))
    obs = np.zeros((off[-1], 16), np.float32)
    obs[:, 0] = np.arange(len(obs))
    source = {"start": start, "ion_off": off, "global": g, "obs": obs}
    monkeypatch.setattr(hold, "_source", lambda uniform, sha: source)
    monkeypatch.setattr(hold, "_start", lambda: start)
    for second in (False, True):
        view = hold.held(second)
        slot = view["global"][:, 0].astype(int)
        lengths = np.diff(view["ion_off"])
        np.testing.assert_array_equal(lengths, count[slot])
        last = view["ion_off"][1:][lengths > 0] - 1
        expected = off[slot[lengths > 0] + 1] - 1
        np.testing.assert_array_equal(view["obs"][last, 0], expected)
        scores = 1 + slot * np.finfo(float).eps
        canonical = 1 + np.arange(len(g)) * np.finfo(float).eps
        np.testing.assert_array_equal(hold.restore(scores, second), canonical)


def test_paired_components_keep_scan_weights_and_declared_partner_after_slot_shuffle():
    # Two binary rescues, four multiway harms. Each component travels as a unit.
    start = np.array([0, 2, 4, 8, 12, 16, 20])
    truth = np.array([1, 2, 6, 9, 15, 16])
    partner = np.array([0, 3, 4, 11, 12, 19])
    full, base = np.zeros((2, 20))
    full[truth] = base[truth] = 1
    base[partner[:2]] = 2
    full[partner[2:4]] = 2
    full[[14, 17]] = 2
    multi = np.diff(start) == 4
    cells = judge.summarize(
        start,
        multi.astype(int),
        truth,
        partner,
        dict(full=full, fold_a=base),
        dict(all=np.ones(6, bool), multi=multi),
    )
    delta = cells["all"]["full_minus"]["fold_a"]
    assert delta["rr"] == pytest.approx([-1 / 6, -0.5, 0.5])
    assert delta["rescue"] == 2 and delta["damage"] == 4
    assert delta["transitions"][1][0] == 2
    subset = cells["multi"]["full_minus"]["fold_a"]
    assert subset["transitions"][0] == [0, 2, 2, 0]
    assert subset["rr"] == pytest.approx([-0.5] * 3)


def test_drift_detects_adjacent_float64_rivals_exchanging_first_place():
    a = np.array([-4.0, 1.0, np.nextafter(1.0, 2.0), 0.0])
    b = a[[0, 2, 1, 3]]
    result = judge.drift(np.array([0, 4]), np.array([0]), np.array([1]), a, b)
    assert result["winner_changed"] == 1
    assert result["rr_changed"] == 0


def test_raw_winners_preserve_exact_ties_and_truth_relative_nll():
    scores = np.array([-4.0, 1.0, np.nextafter(1.0, 2.0), 1.0, -4.0, 1.0])
    scores.flags.writeable = False
    metrics, winners = judge.comparison.measure(
        np.array([0, 3, 6]), np.array([0, 4]), np.array([1, 5]), scores
    )
    np.testing.assert_array_equal(winners, [False, False, True, True, False, True])
    np.testing.assert_array_equal(metrics["top_tie"], [0, 1])
    np.testing.assert_array_equal(metrics["partner_wins"], [0, 0.5])
    np.testing.assert_array_equal(metrics["other_wins"], [1, 0.5])
    # Both shifted triples have two logits at 5 and one at 0 in binary64.
    expected = 5 + np.log(2 + np.exp(-5.0))
    np.testing.assert_array_equal(metrics["nll"], [expected, expected])
