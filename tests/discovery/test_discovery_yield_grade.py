"""Condition only on the predeclared historical and receiver competitors."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import yield_grade as audit


def roster():
    n, k = 3, 4
    valid = np.ones((n, k), bool)
    valid[1, 3] = False
    target = np.array([1, 0, 4])
    slots = np.flatnonzero(valid)
    y = np.zeros((len(slots), len(audit.counts.FIELDS)), np.int32)
    y[:, audit.counts.FIELDS.index("distinct")] = [2, 5, 3, 4, 3, 1, 7, 7, 0, 2, 4]
    y[:, audit.counts.FIELDS.index("products")] = 9
    y[:, audit.counts.FIELDS.index("peaks")] = [3, 3, 2, 2, 5, 5, 5, 0, 0, 0, 0]
    kinds = np.array([8, 1, 10, 4, 1, 2, 12, 0, 0, 0, 0], np.uint8)
    return SimpleNamespace(slots=slots, values=y, kinds=kinds), target, valid


def test_median_peer_order_and_absence():
    x = audit.offerings(*roster(), full=True)
    m = dict(audit.conditions(x))
    assert m["strong_distinct_more"].tolist() == [True, True, False]
    assert m["public_distinct_more"].tolist() == [True, False, False]
    assert m["median_distinct_more"].tolist() == [True, False, False]
    assert m["median_distinct_fewer"].tolist() == [False, True, False]
    assert m["median_redundant_more"].tolist() == [False, True, False]
    assert m["median_peaks_equal"].tolist() == [False, True, False]
    assert x.peers["all"].sum() == 5


def test_shared_coverage_intersections():
    x = audit.offerings(*roster(), full=True)
    groups = dict(audit.subsets(x, {"heavy550_notwin": np.array([0, 1, 1], bool), "c3": np.ones(3, bool)}))
    assert np.flatnonzero(groups["same_distinct_more_equal_peaks"]).tolist() == [0]
    assert np.flatnonzero(groups["all_distinct_more_equal_peaks"]).tolist() == [0, 5]
    assert np.flatnonzero(groups["heavy550_notwin"]).tolist() == [5, 6]


@pytest.mark.parametrize("case", ["missing", "cross", "duplicate", "reused"])
def test_reject_unpaired_rivals(case):
    table, target, valid = roster()
    if case == "missing":
        table.kinds[2] = 8
    if case == "cross":
        table.kinds[-1] = 8
    if case == "duplicate":
        table.slots[1] = 0
    if case == "reused":
        table.kinds[1] = 3
    with pytest.raises(ValueError):
        audit.offerings(table, target, valid, full=True)


def test_average_by_owner_with_half_credit():
    result = audit.pair_stats(np.array([1, 1, 2]), np.array([[2.0, -1], [1, 0], [-1, 1]]), 4)
    assert result["auc"] == [0.5, 0.625]
    assert result["margin"] == [0.25, 0.25]
    assert result["pairs"] == 3
    assert result["owners"] == 2


def test_reissue_reports_even_one_ulp():
    x = np.ones((2, 2, 2), np.float32)
    y = x.copy()
    y[0, 0, 1] = np.nextafter(y[0, 0, 1], np.float32(0.0))
    arms = ("independent", "independent_joint")
    original = SimpleNamespace(logits=x, miss=x[..., 0], arms=arms)
    new = SimpleNamespace(logits=y, miss=y[..., 0], arms=arms)
    result = audit.repeat(original, new)
    assert result["independent_logits"]["changed"] == 1
    assert result["independent_miss"]["changed"] == 0
    assert result["independent_joint_logits"]["changed"] == 0
