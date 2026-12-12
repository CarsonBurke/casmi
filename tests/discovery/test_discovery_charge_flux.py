"""Charge controls use the joint overlap calibration of their own training fit."""

import pytest

from scripts.discovery import charge_flux_prices as prices


def test_charge_controls_and_registered_family():
    raw = {"endpoint": dict(calibration=(0.51, 0.33, 0)), "flux": dict(calibration=(0.44, 0.55, 0))}
    values = prices.calibration(raw, (0.52, 0.35, 0))
    assert values["endpoint"] != values["flux"] != values["scalar"]
    for mode in ("displaced", "unbound", "uniform"):
        assert values["flux_" + mode] == values["flux"]
    assert len(prices.COMPARISONS) == len({frozenset(t) for t in prices.COMPARISONS}) == 17
    assert {k for pair in prices.PAIRS for k in pair} == set(values)
    with pytest.raises(ValueError, match="calibration"):
        prices.calibration(dict(reversed(raw.items())), (0.52, 0.35, 0))
    with pytest.raises(ValueError, match="overlap"):
        prices.calibration(raw, (0.55, 0.55, 0.01))
