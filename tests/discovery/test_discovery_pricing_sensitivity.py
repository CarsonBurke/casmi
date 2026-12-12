import numpy as np
import pytest

from scripts.discovery import pricing_sensitivity as calc
from scripts.discovery.pricing_sensitivity_read import Cell, pressure


@pytest.mark.parametrize(
    "a,b,gain,root",
    [
        (0.1, -0.1, "below", 0.5),
        (-2, 1, "above", 2 / 3),
        (0.0, 0.0, "none", None),
        (0.0, 1.0, "above", 0.0),
        (1.0, 2.0, "all", None),
        (-1.0, 0.0, "none", 1.0),
    ],
)
def test_break_even(a, b, gain, root):
    r = calc.crossing(a, b)
    assert r["gain"] == gain and r["indifference"] == root


def test_association_extremes_and_explicit_joint():
    model = calc.MaskedPools(1.0, -1.0, -1.0, 1.0)
    r = model.bounds(-0.1, 0.8, 0.5, 0.5)
    assert r["joint_range"] == [0, 0.5]
    np.testing.assert_allclose(r["mixed_interval"], [-0.82, 0.78])
    assert model.effect(0.5, 0.5, 0.25) == 0
    assert r["break_even_joint"] == pytest.approx(0.25625)
    with pytest.raises(ValueError, match="impossible"):
        model.effect(0.8, 0.8, 0.0)
    with pytest.raises(ValueError, match="share"):
        model.bounds(0.0, 0.8, 1.1, 0.1)


def test_density_intervals_and_minimum_tv():
    b = calc.envelope([-0.5, 0.5], [0.25, 0.75])
    np.testing.assert_allclose(b["free"], [-0.5, 0.5])
    np.testing.assert_allclose(b["density_ratio"]["2"], [0.0, 0.375])
    assert b["min_tv_to_erase"] == pytest.approx(0.25)
    assert b["unsupported_at_reference"] == pytest.approx(0.2)
    frozen = calc.envelope([-0.5, 0.5], [0.25, 0.75], [1.0, 0.0])
    assert frozen["min_tv_to_erase"] is None
    np.testing.assert_allclose(frozen["free"], [0.25, 0.25])
    with pytest.raises(ValueError, match="invalid"):
        calc.envelope([-0.5, 0.5], [0.0, 1.0])


def test_mix_rejects_unsupported_outcomes():
    cells = {"a": {"gain": 1.0}, "b": {"gain": 0.0}}
    assert calc.mix(cells, {"a": 0.7, "b": 0.3}) == {"gain": 0.7}
    with pytest.raises(ValueError, match="invalid"):
        calc.mix(cells, {"a": 2.0, "b": -1.0})
    with pytest.raises(ValueError, match="unmatched"):
        calc.mix(cells, {"b": 0.5, "unseen": 0.5})


def test_absent_zero_preserved_and_conditional_lift():
    common = dict(
        direct_first=0,
        both_first=0,
        paid_lost=0,
        paid_saved=0,
        first_saved=0,
        first_lost=0,
        gross_gain=0.0,
        wins=0,
    )
    popup = Cell(
        10, 8, dict(**common, both=2.0, direct=2.5, direct_paid=8, both_paid=8, harms=4, gross_loss=0.5)
    )
    solo = Cell(
        2, 2, dict(**common, both=0.4, direct=0.7, direct_paid=2, both_paid=2, harms=2, gross_loss=0.3)
    )
    result = pressure(popup, solo)
    assert result["rest"]["absent"] == 2
    assert result["required_exclusive_delta"] == pytest.approx(0.1)
    assert result["required_exclusive_rr"] == pytest.approx(0.45)
    assert result["net_if_exclusive_neutral"] == pytest.approx(-0.02)
    assert result["exclusive_share"]["gain"] == "none"
    with pytest.raises(ValueError, match="invalid"):
        solo.subtract(popup)
