"""Exhaustive ambiguity on synthetic variable-width retrieval only."""

import json
from itertools import combinations

import numpy as np
import pytest

from scripts.v33.issue_physical import FORWARD
from scripts.v35 import retrieved_difficulty as rd

RAW = dict(checkpoint=FORWARD, quantity="ll_fwd", unit="nat", aggregation="single_acquisition")


def test_full_versus_uniform_and_leader_preserving_before_strata():
    rows = [
        [],
        [9.0],
        [7.0, 6.0],
        [10.0, 10.0, 2.0],
        [0.00049, 1.00051, -3.0, -2.0],
        [7.0, 5.0, 3.0, 1.0, -1.0, -1.0],
        [5.0, 4.0, 2.0, 2.0, -2.0, 5.0, -4.0],
    ]
    start = np.r_[0, np.cumsum([len(x) for x in rows])]
    scores = np.concatenate(rows)
    read = rd.measure(start, scores, **RAW)
    measured = rd.report(read)
    assert "present" not in measured and "missing" not in measured
    for i, x in enumerate(rows):
        ordered = sorted(np.rint(np.array(x) * 1000), reverse=True)
        if len(x) >= 2:
            assert read.gap[i] == (ordered[0] - ordered[1]) / 1000
        if len(x) < 4:
            assert np.isnan(read.leader_kept_four[i]) and np.isnan(read.uniform_four[i])
            continue
        for values, keep in [(read.leader_kept_four, True), (read.uniform_four, False)]:
            exact = [
                ordered[j[0]] - ordered[j[1]] <= 1000
                for j in combinations(range(len(x)), 4)
                if not keep or j[0] == 0
            ]
            assert values[i] == pytest.approx(np.mean(exact))

    target = np.array([-1, 0, -1, 0, 1, -1, 4])
    result = rd.report(read, target)
    assert result["all"] == measured["all"]
    assert result["all"]["competitive"] == 5 and result["all"]["multiway"] == 3
    assert result["all"]["ambiguous"] == pytest.approx(3 / 5)
    assert result["all"]["full_multiway"] == pytest.approx(1 / 3)
    assert result["present"]["scans"] == 4 and result["missing"]["scans"] == 3
    assert rd.report(read, np.where(target < 0, -1, 0)) == result
    reversed_read = rd.measure(start, np.concatenate([x[::-1] for x in rows]), **RAW)
    assert rd.report(reversed_read) == measured
    json.dumps(result, allow_nan=False)


def test_no_competition_is_undefined_and_kept_in_population():
    read = rd.measure(np.array([0, 0, 1]), np.array([1.0], dtype=np.float32), **RAW)
    report = rd.report(read, np.array([-1, 0]))
    for group in ("all", "present", "missing"):
        assert report[group]["median_gap"] is None
        assert report[group]["ambiguous"] is None and report[group]["uniform_four"] is None
    assert report["all"]["empty"] == 1 and report["all"]["singleton"] == 1
    assert rd.unavailable(" no compatible scores ") == {
        "status": "unavailable",
        "reference": "37221",
        "reason": "no compatible scores",
    }
    with pytest.raises(ValueError):
        rd.unavailable(" ")


@pytest.mark.parametrize(
    "changed", [dict(quantity="s_ret"), dict(unit="log10"), dict(checkpoint="v8"), dict(aggregation="mean")]
)
def test_incompatible_measurements_rejected(changed):
    with pytest.raises(ValueError, match="single-acquisition"):
        rd.measure(np.array([0, 2]), np.ones(2), **(RAW | changed))


def test_invalid_boundaries_scores_and_target():
    start = np.array([0, 1, 3])
    raw = np.ones(3)
    with pytest.raises(ValueError, match="boundaries"):
        rd.measure(np.array([0, 2, 1, 3]), raw, **RAW)
    with pytest.raises(ValueError, match="nonfinite"):
        rd.measure(start, np.array([0.0, 1.0, np.nan]), **RAW)
    read = rd.measure(start, raw, **RAW)
    with pytest.raises(ValueError, match="relative slot"):
        rd.report(read, np.array([-1, 2]))
    with pytest.raises(ValueError):
        read.gap[:] = 0
