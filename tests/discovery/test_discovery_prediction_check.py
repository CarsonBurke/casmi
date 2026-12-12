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


def test_matching_uniform_is_a_zero_gain_forecast():
    data = {"v13_C1C2": {}, "c3": {}, "NP97": {}, "exact": {}}
    for side, x in (("uniform", 0.3), ("canonical", 0.4)):
        for key in ("v13_C1C2", "c3"):
            data[key][f"spelling/{side}/native"] = x
        data["NP97"][f"spelling/{side}/prior"] = x
        for key in ("exact", "c3"):
            data[key][f"libraries/{side}/joint"] = 0.4 + x
    rows = p.canonical(data)["bets"]
    assert len(rows) == 6
    assert not rows[1]["event"]
    assert rows[-1]["observed"] == pytest.approx(0.1)
    assert rows[-1]["unchanged"] == 0


def test_verifies_digest_and_resolves_legacy_summary(tmp_path, monkeypatch):
    import hashlib
    import json

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data/tmp/discovery_density_20261211/grade_issue.json"
    path.parent.mkdir(parents=True)
    item = dict(
        paired=dict(scores={"c3": {"other": 0.1}}),
        summary={"c3": {"spelling/native": {"rr": 0.2}, "other": {"rr": 0.4}}},
    )
    doc = dict(
        schema="casmi.discovery.density-grade.v1",
        allow_promotion=False,
        bindings={"receipt": "issue"},
        reports={"refit": item},
    )
    path.write_text(json.dumps(doc))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    scores = p._report("density", "issue", sha)
    assert scores == {"c3": {"other": 0.1, "spelling/native": 0.2}}
    path.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        p._report("density", "issue", sha)
