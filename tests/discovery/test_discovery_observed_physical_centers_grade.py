import numpy as np
import pytest

from scripts.discovery import observed_physical_centers_grade as app
from scripts.discovery import physical_centers_issue as issue


def test_physical_contract():
    run = app.event.trial(app.TRIAL)
    assert app.PAIRS[:10] == tuple(k for k in issue.COMPARISONS if not k[0].endswith("_joint"))
    assert len(app.grade.comparisons(run, app.ARMS, app.PAIRS)) == 28
    assert {a for x in app.ANCHORS for a in x.arms} == set(app.CONTROLS)
    with pytest.raises(ValueError, match="development"):
        app.assess(run, "test")


@pytest.mark.parametrize("arm", app.CONTROLS)
def test_first_control_changes_fail_closed(monkeypatch, arm):
    def load(run, fit, pin):
        arms = app.event.arms(run)
        reports = {r: dict(owners=r, rows={}) for r in app.event.ROLES}
        effects = {
            r: {p: np.zeros((len(arms), 1, 3), np.float32) for p in ("full", "products")}
            for r in app.event.ROLES
        }
        if run.name == app.ANCHORS[0].name:
            effects["history"]["full"][arms.index(arm), 0, 0] = -0.0
        return effects, dict(reports=reports)

    monkeypatch.setattr(app.grade.direct, "load", load)
    monkeypatch.setattr(app.grade.direct, "prices", lambda *a: pytest.fail("premature"))
    with pytest.raises(ValueError, match="effects"):
        app.grade.replay(app.event.trial(app.TRIAL), app.FIT, app.PIN, app.ANCHORS)


def test_signed_family_projection(tmp_path, monkeypatch):
    path = tmp_path / "families.npz"
    x = np.array([2, 1], np.int32)
    np.savez(path, history_family=x, prospective_family=x[::-1])
    monkeypatch.setattr(app, "FAMILY_FILE", path)
    monkeypatch.setattr(app, "FAMILY_SHA", app.data.digest(path))
    previous = dict(family=app.data.sha(x))
    assert np.array_equal(app.family("history", previous), x)
    with pytest.raises(ValueError, match="ordering"):
        app.family("prospective", previous)
    with pytest.raises(ValueError, match="archive"):
        app.family("test", previous)


def test_interaction_symmetry_and_missed_rows():
    values = dict(physical=10.0, stationary=4.0, unit_width=3.0, zeroed=1.0)
    assert app.decomposition(values) == dict(center=4.0, width=5.0, interaction=4.0, total=9.0)
    rows = {
        k: dict(rr=np.array([v / 10, 0.0, 0.0]), match=np.array([True, False, True]))
        for k, v in values.items()
    }
    losses = {k: (np.array([v, 30.0, 0.0]), np.array([0.0, v, 30.0])) for k, v in values.items()}
    out = app.effects(np.array([True, True, False]), rows, losses)
    assert out["rr"]["total"] == pytest.approx(0.45)
    assert out["total"]["center"] == out["structure"]["center"] == 4.0
    assert out["total"]["width"] == 5.0 and out["formula"]["width"] == 0.0
