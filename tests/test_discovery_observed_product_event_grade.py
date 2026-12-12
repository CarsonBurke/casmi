from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_product_event_grade as grader


@pytest.mark.parametrize("arm", ["cross", "quality"])
def test_changed_padding_in_other_role_is_fatal_before_grading(monkeypatch, arm):
    trial = SimpleNamespace(ARMS=("conditional", "quality", "cross"), PRIMARY=("conditional", "quality"))
    report = {"reports": {r: dict(owners=r, rows={"products": r}) for r in grader.event.ROLES}}
    baseline = {r: {"products": np.zeros((3, 4, 2), np.float32)} for r in grader.event.ROLES}
    updated = {r: {"products": z["products"].copy()} for r, z in baseline.items()}
    monkeypatch.setattr(grader.event, "trial", lambda *_: trial)
    monkeypatch.setattr(grader.direct, "load", lambda *_: (baseline, report))
    updated["history"]["products"][0, 2, 0] = 42
    grader.controls(trial, updated, report)
    updated["prospective"]["products"][trial.ARMS.index(arm), 3, 1] = -0.0
    with pytest.raises(ValueError, match="different .* product evidence"):
        grader.controls(trial, updated, report)
    with pytest.raises(ValueError, match="test"):
        grader.assess(trial, None, None, "test")


def test_density_is_permutation_invariant_across_all_displacements():
    n = np.array([0, 1, 3, 8, 10])
    axis = np.array([0, 0, 0, 2, 14, 114])
    support = np.zeros((114, 3), np.uint8)
    support[[1], 1] = 8
    support[2:, 0] = 3
    cells, count, direct = grader.phase.exposure(axis, support, n)
    assert count.tolist() == [0, 0, 1, 12, 100]
    assert direct.tolist() == [0, 0, 0, 12, 100]
    assert np.flatnonzero(cells["shifted_only"]).tolist() == [2]
    assert np.flatnonzero(cells["dense"]).tolist() == [4]
    assert np.array_equal(grader.phase.exposure(axis, support[:, ::-1], n)[1], count)
    with pytest.raises(ValueError, match="single scan"):
        grader.phase.exposure(axis, support, np.ones(5, dtype=int))


def test_ties_count_true_isomers_only_and_ignore_unreached():
    menu = SimpleNamespace(
        sid=np.array([[2, 4, 5, -1], [1, 5, 2, 7], [1, 4, 6, 8], [-1, -1, -1, -1]]),
        groups=np.array([[2, 1, 2, -1], [0, 2, 2, 3], [1, 1, 2, 2], [-1, -1, -1, -1]]),
    )
    scores = np.array([[2, 2, 2, 0], [3, 1, 1, 2], [2, 1, 2, 2], [0, 0, 0, 0]], float)
    slot = np.array([0, 1, 0, 4])
    assert grader.ties(menu, scores, slot) == dict(
        retained=3, any_owners=3, isomer_owners=2, isomer_pairs=2, isomer_first=2, overall_first=1
    )
    menu.scores = np.zeros_like(scores)
    results = grader.preference(
        menu, dict(after=scores, before=scores), slot, np.arange(4), (("after", "before"),), draws=64
    )
    x = results["structure"]["contrasts"]["after - before"]["physical"]["symmetric"]
    assert x["old_ties"] == x["new_ties"] == 2
    assert x["lost_count"] == x["won_count"] == 0
    assert x["simultaneous95"] == [0, 0]


def test_common_penalty_mechanism_rejects_wrong_unsupported_and_positive_scores():
    scans = np.array([1, 2, 3], np.int32)
    n = np.array([0, 2, 1], np.int32)
    rates = np.array(
        [[[0, 0], [1, 4], [0, 0]], [[0, 0], [0, 4], [0, 2]], [[0, 0], [2, 4], [2, 0]]],
        float,
    )
    base = np.array([[2, 1], [-1, 4], [1, -1]], np.float32)
    delta = (np.log1p(rates) - np.log1p(rates.mean(0))) / np.sqrt(scans)[:, None]
    z = dict(zip(grader.phase.PARENTS[:-1], (base + delta).astype(np.float32), strict=True), erased=base)
    out, stats = grader.phase.split(z, scans, n, n)
    assert stats["empty"] == 1 and stats["common_max"] == 0.0
    assert np.allclose(out["common_penalty"] + out["location"] - base, z["conditional"])
    assert np.allclose(out["location"] - base, delta[0] - delta.mean(0))
    z["plus"][0, 0] = 0.0
    with pytest.raises(ValueError, match="unsupported"):
        grader.phase.split(z, scans, n, n)
    z["plus"][0, 0] = base[0, 0]
    z["minus"][1, 0] = 5.0
    with pytest.raises(ValueError, match="invalid three-window"):
        grader.phase.split(z, scans, n, n)
