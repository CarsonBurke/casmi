from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_residual_grade as grade


def test_raw_contract_and_guard(monkeypatch):
    run = grade.event.trial(grade.TRIAL)
    assert grade.event.arms(run) == grade.ARMS
    assert len(grade.PAIRS) == 8 and grade.PAIRS[0] == run.PRIMARY
    assert len(grade.objective.comparisons(run, grade.PAIRS)) == 18
    monkeypatch.setattr(grade.objective, "assess", lambda *a, **k: pytest.fail("attempted grade"))
    for pin, role in ((grade.PIN, "test"), ("stale", "history")):
        with pytest.raises(ValueError, match="sealed"):
            grade.assess(run, grade.FIT, pin, role)


def hit(peak, product, loss):
    return [peak, 0, 0, 0, product & 255, product >> 8 & 255, loss & 255, loss >> 8 & 255]


def test_mass_pairs_rails_and_repeated_paths():
    index = np.array([[1, 2]], np.int32)
    values = np.zeros((1, 96, 16), np.float32)
    values[0, :, 0] = 100
    values[0, :, 2] = 300
    # One observation has three routes at two depths but one signature.
    k1 = np.array([hit(31, -50, -158), hit(31, -50, -158), hit(1, 100, 0), hit(95, 32767, 1)], np.uint8)
    k2 = np.array(
        [hit(31, -50, -158), hit(1, 100, 1), hit(1, 100, 2), hit(32, 0, -32768), hit(1, 25, 0)], np.uint8
    )
    args = (index, values, np.array([0, 4, 4], np.int32), k1, np.array([0, 4, 5], np.int32), k2)
    words, censored = grade.incidence(*args)
    assert censored == 2
    assert words[12:].tolist() == [[2, 1], [1, 0]]
    assert words[:6, 0].tolist() == [2**31 + 2, 0, 2**31, 2**31 + 2, 1, 0]
    assert words[6:12, 0].tolist() == [2**31, 0, 0, 2**31, 0, 0]
    assert words[9, 1] == 2
    index[0, 0] = 0
    with pytest.raises(ValueError, match="padding"):
        grade.incidence(*args)


def toy():
    group = np.array([[2, 4, 2, 2], [9, 9, 4, -1], [2, 4, 2, 2]])
    z = np.array([[2.0, 0.0, -1.0, 1.0], [1.0, 1.0, 2.0, 0.0], [0.0, 2.0, 1.0, 1.0]])
    m = SimpleNamespace(groups=group, sid=group.copy(), scores=z)
    target = np.array([0, 0, 4])
    prices = {k: z.copy() for k in grade.ARMS}
    prices["chemistry"][:, 0] += 1
    prices["cross"][0, 0] -= 1
    return m, prices, target


def test_equal_coverage_does_not_mix_depths_formulas_or_missed_answers():
    m, prices, slot = toy()
    words = np.zeros((14, 3, 4), np.uint32)
    words[0] = 1
    words[3] = 1
    words[6, 0, 2] = 1
    words[9, 0, 3] = 1
    words[6, 0, 0] = 1
    result = grade.distinct(m, prices, slot, words)
    assert result["broad_equal"]["pairs"] == 3
    assert result["fine_split"]["pairs"] == 1
    assert result["fine_equal"]["pairs"] == 2
    assert result["fine_split"]["preference"]["physical"]["chemistry"] == 1.0
    assert result["fine_equal"]["preference"]["physical"]["cross"] == 0.25
    assert result["fine_equal"]["preference"]["physical"]["flat"] == 0.5


def test_all_pair_averages_equalize_owners_and_separate_priors():
    m, prices, slot = toy()
    result = grade.all_pairs(m, prices, slot, np.arange(3), draws=32)
    for name, count in (("formula", 2), ("structure", 3)):
        assert result[name]["owners"] == 2 and result[name]["pairs"] == count
        assert result[name]["contrasts"]["physical"]["cross"]["delta"] == 0.75
    assert result["structure"]["contrasts"]["physical"]["flat"]["chemistry"] == 1.0
    assert result["structure"]["contrasts"]["posterior"]["flat"]["delta"] == 0.25
    assert result["formula"]["contrasts"]["uniform"]["flat"]["control"] == 0.5
    assert result["formula"]["contrasts"]["posterior"]["flat"]["control"] == 0.5


def test_ambiguity_splits_retained_answers_only():
    m, prices, slot = toy()
    words = np.zeros((14, 3, 4), np.uint32)
    words[12, :, 0] = 4
    words[13, :, 0] = [1, 2, 3]
    rows = grade.objective.common.outcomes(prices, m, slot)
    costs = grade.objective.audit.costs(m, prices, slot, rows)
    result = grade.ambiguity(slot, words, rows, costs)
    assert result["some"]["owners"] == result["at_least_half"]["owners"] == 1
    assert result["at_least_half"]["ambiguous"] == 2
