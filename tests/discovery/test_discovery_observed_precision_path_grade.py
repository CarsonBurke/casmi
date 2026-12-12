import numpy as np
import pytest

from scripts.discovery import observed_precision_path_grade as app
from scripts.discovery import precision_path_issue as issue


def test_contract():
    run = app.event.trial(app.TRIAL)
    assert len(app.grade.comparisons(run, app.ARMS, app.PAIRS)) == 30
    assert app.PAIRS[:-2] == tuple(k for k in issue.COMPARISONS if not k[0].endswith("_joint"))
    with pytest.raises(ValueError, match="development"):
        app.assess(run, "test")


@pytest.mark.parametrize("source", [0, 1, 2, 3])
def test_all_anchors_before_prices(monkeypatch, source):
    def load(run, fit, pin):
        arms = app.event.arms(run)
        reports = {r: dict(owners=r, rows={}) for r in app.event.ROLES}
        effects = {
            r: {p: np.zeros((len(arms), 1, 3), np.float32) for p in ("full", "products")}
            for r in app.event.ROLES
        }
        target = app.ANCHORS[source]
        if run.name == target.name:
            effects["history"]["full"][arms.index(target.arms[0]), 0, 0] = -0.0
        return effects, dict(reports=reports)

    monkeypatch.setattr(app.grade.direct, "load", load)
    monkeypatch.setattr(app.grade.direct, "prices", lambda *a: pytest.fail("premature"))
    with pytest.raises(ValueError, match="effects"):
        app.grade.replay(app.event.trial(app.TRIAL), app.FIT, app.PIN, app.ANCHORS)


def test_drift_bins_exclude_missing_zeros_and_preserve_signed_ticks():
    x = np.zeros((4, 4, len(app.scan.FIELDS)), np.float32)
    x[:, :2, app.scan.FIELDS.index("corrected_support")] = 1.0
    x[:, :2, app.scan.FIELDS.index("predicted_shift")] = [[0, 0], [-1, 1], [2, -2], [-3, -3]]
    groups, median = app.displacement((x.view(np.uint32) >> 16).astype(np.uint16))
    assert median == 2.0
    assert groups["high"].tolist() == [False, False, False, True]
    assert groups["low"].tolist() == [False, True, True, False]
    x[:, :, app.scan.FIELDS.index("corrected_support")] = 0.0
    with pytest.raises(ValueError, match="recurrence"):
        app.displacement((x.view(np.uint32) >> 16).astype(np.uint16))


def test_intervention_exterior_and_missing_targets_are_visible():
    mask = np.array([[True, False], [False, True], [False, False]])
    scores = dict(calibrated=np.zeros((3, 2)), surviving=np.array([[0.0, 1.0], [0.0, 2.0], [3.0, 0.0]]))
    out = app.surviving(scores, mask, np.array([2, 1, 0]))
    assert out["exterior"] == out["exterior_owners"] == 2
    assert out["truths"] == out["changed_truths"] == 1
    assert out["max_outside"] == 3.0 and out["max_inside"] == 2.0
