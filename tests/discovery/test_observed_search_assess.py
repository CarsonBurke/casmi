import numpy as np

from casmi.inverse.observed_search import Routes
from scripts.discovery import observed_search_assess as grading
from scripts.discovery import observed_search_release as model


def routes():
    return Routes(
        owner=np.array([0, 0, 1, 1, 3, 3], np.int32),
        group=np.array([0, 3, 4, 6, 7, 8]),
        start=np.arange(6),
        size=np.ones(6),
        visible=np.array([1, 1, 1, 0, 1, 1]),
        evidence=np.zeros(6),
        probability=np.array([0.5, 0.5, 1, 0, 0.8, 0.2]),
        declared=np.ones(6, bool),
        narrow=np.ones(6, bool),
        distance=np.arange(6),
        channels=np.ones(6),
        unknown=np.array([False, False, True, False]),
    )


def test_rank_ties_absence_and_coverage():
    r = routes()
    known = np.array([3, 6, -1, 7])
    row = grading.formula(r, known)
    assert row["rank"].tolist() == [2, 0, 0, 1]
    assert row["removed"].tolist() == [False, True, False, False]
    assert np.allclose(row["brier"], [0.5, 2, 1, 0.08])
    result = grading.calibration(row, np.ones(4, bool))
    assert result["top1"] == 1 and result["top5"] == 2 and result["visible"] == 3
    assert np.allclose(result["nll_reached"], -np.log([0.5, 0.8]).mean())


def test_additive_odds_and_shared_owner_offset():
    r = routes()
    inc = np.array([0, np.log(3), 0, 6000, 0, 0])
    updated = model.update(r, inc)
    assert np.allclose(updated.probability, [0.25, 0.75, 1, 0, 0.8, 0.2])
    offsets = np.array([33, -11, 4, 80])
    assert np.allclose(model.update(r, inc + offsets[r.owner]).probability, updated.probability)
