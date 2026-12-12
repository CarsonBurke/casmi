import numpy as np
import pytest

from scripts.v35 import hold_hard as study
from scripts.v35 import hold_hard_checks as checks


def test_raw_gap_uses_predeclared_millinat_rounding_and_top_ties():
    start = np.array([0, 4, 6, 9])
    raw = np.array([1.0004, 0.0, -3.0, -1.0, 0.0, 1.0006, -1.0, 4.0, 4.0])
    np.testing.assert_allclose(checks.gap(start, raw), [1.0, 1.001, 0.0])


def test_isolation_catches_across_query_normalization():
    start = np.array([0, 2, 6])
    g = np.arange(24).reshape(6, 4).astype(float)
    args = start, np.arange(7), np.zeros((6, 16)), g

    def local(s, off, obs, scores):
        return {"test": scores[:, 0]}

    def bad(s, off, obs, scores):
        return {"test": scores[:, 0] - scores[:, 0].mean()}

    assert checks.isolate(*args, local, local(*args), ("test",))["max_isolation"] == 0.0
    with pytest.raises(ValueError, match="nonlocal"):
        checks.isolate(*args, bad, bad(*args), ("test",))
    with pytest.raises(ValueError, match="changed comparison"):
        checks.compare(start, {"a": np.zeros(6)}, {"a": np.arange(6) * 1e-15})


def test_stable_contrast_and_group_interval_orientation():
    start = np.array([0, 2, 4])
    truth = np.array([0, 3])
    partner = np.array([1, 2])
    scores = {"stable": np.array([4.0, 1.0, 0.0, 2.0]), "uniform": np.array([3.0, 1.0, 5.0, 5.0])}
    groups = dict(multi=np.ones(2, bool))
    cell = study.summarize(start, np.zeros(2), truth, partner, scores, groups)["multi"]
    assert set(cell["scores"]) == set(scores)
    delta = cell["stable_minus"]["uniform"]
    assert delta["rescue"] == 0.5 and delta["winner_set_changed"] == 1
    np.testing.assert_allclose(delta["rr"], [0.125] * 3)
    assert delta["transitions"][3][0] == 1


def test_signed_inputs_include_choice_mapping_and_resampling_code():
    binding = study.sources()
    assert {
        "nomination_hold_grid.py",
        "nomination_grid.py",
        "nomination_hold_issue.py",
        "physical_correction_judge.py",
        "nomination_hold_judge.py",
        "hold_hard.py",
    } <= set(binding)
    assert all(len(bytes.fromhex(v)) == 32 for v in binding.values())
