import pytest

from scripts.discovery import model_forecast as m


def test_attribution_and_missed_answer_budget_are_disjoint():
    parts = dict(
        same_formula_within=0.08,
        same_formula_cross=0.01,
        different_formula_within=0.01,
        different_formula_cross=0.02,
        missing=0.04,
        filtered=0.01,
        shortlist=0.03,
    )
    view = dict(
        scores={"direct": 0.8, "v13_oracle": 0.8}, direct=dict(parts=parts, top25=0.91, inside_cost=0.11)
    )
    out = m.forecast(view)
    assert out["direct_public"] == pytest.approx(0.51)
    assert out["ranking_recovered"] == pytest.approx((0.08 * 0.16 + 0.01 * 0.20 + 0.03 * 0.12) / 0.12)
    assert out["missing_recovered"] == pytest.approx(
        (0.04 * 0.2 * 0.28 + 0.01 * 0.5 * 0.30 + 0.03 * 0.45 * 0.2) / 0.08
    )
    assert out["required"]["0.65"] < out["required"]["0.7"]
    assert out["development"] == pytest.approx(
        0.8 * 0.993 + 0.12 * out["ranking_recovered"] + 0.08 * out["missing_recovered"]
    )
    assert out["allow_promotion"] is False
    parts["unknown"] = parts.pop("same_formula_cross")
    with pytest.raises(ValueError, match="Unrecognized"):
        m.forecast(view)


def test_revision_preserves_the_old_forecast_and_prices_only_the_increment():
    original = dict(direct_public=0.5078, development=0.811953, redesign_public=0.567979)
    revised = m.after_challenge(original, 0.787209)
    assert original["redesign_public"] == 0.567979
    assert revised["direct_public"] == original["direct_public"]
    assert revised["redesign_public"] == pytest.approx(0.513986)
    assert revised["redesign_probability_above"] == pytest.approx(
        {"0.529": 0.395, "0.650": 0.031, "0.700": 0.012}, abs=0.0005
    )
    assert revised["allow_promotion"] is False
    assert (
        m.after_challenge(original, original["development"])["redesign_public"] == original["direct_public"]
    )
