import pytest

from scripts.discovery import prediction_check as p


@pytest.mark.parametrize("above", [False, True])
def test_brier_strict_inequalities_and_unchanged_reference(above):
    forecast = p.Forecast("example", 0.7, 0.5, above, 0.8)
    d = forecast.evaluate(0.5, 0.3)
    assert not d["event"]
    assert d["brier"] == pytest.approx(0.64)
    assert d["flat_error"] == pytest.approx(0.2)
    assert forecast.evaluate(0.9 if above else 0.1, 0.7)["brier"] == pytest.approx(0.04)
    with pytest.raises(ValueError):
        forecast.evaluate(float("nan"), 0.4)


def test_no_change_and_matched_origin_are_separate_comparators():
    def data(prefix, arm):
        return {
            "exact": {"libraries/direct": 0.55, arm: 0.43, "libraries/original/joint": 0.32},
            "c3": {prefix + "native": 0.6, arm: 0.4},
            "NP97": {prefix + "prior": 0.6},
            "v13_C1C2": {prefix + "native": 0.2},
        }

    base = data("spelling/", "libraries/native")
    trial = data("spelling/uniform/", "libraries/uniform/joint")
    out = p.compare(base, trial)
    assert out["bets"][-1]["observed"] == pytest.approx(0.11)
    assert out["bets"][-1]["unchanged"] == 0
    assert out["means"]["flat_error"] == pytest.approx(0.11 / 6)
    trial["exact"]["libraries/direct"] += 0.01
    with pytest.raises(ValueError, match="baseline"):
        p.compare(base, trial)
