"""Paired power, class covariance and proxy-panel allocation."""

import numpy as np
import pytest

from casmi.eval import cumulative
from scripts.discovery import panel_power as power


def test_target_inverts_and_adverse_residual_has_a_floor():
    c = 3.1
    s = 0.01 / (c + power.Z80)
    result = power.plan([s, 0], c, 100)
    assert result["constant"] == result["usable"] == 1
    assert result["mde80_median"] == pytest.approx(0.01)
    assert result["power_median"][1] == pytest.approx(0.8)
    assert result["families_at_median"] == [400, 100, 12, 3]
    stress = power.plan([s], c, 100, 0.01)
    assert stress["families_at_median"][:2] == [None, None]
    assert stress["mde80_p90"] == pytest.approx(0.02)
    assert power.plan([0], c, 100) == {"constant": 1, "usable": 0}
    with pytest.raises(ValueError, match="invalid paired SE"):
        power.plan([np.nan], c, 100)


def test_two_endpoint_power_bounds_allow_arbitrary_dependence():
    s = 0.03 / (2 + power.Z80)
    result = power.joint_bounds([[s, s], [0, s]], 2)
    assert result["usable"] == 1
    assert result["median_lower"][2] == pytest.approx(0.6)
    assert result["median_upper"][2] == pytest.approx(0.8)


def test_reweighting_matches_correlated_draws():
    a = np.array([0.7, 0.1, -0.2, 0.2])
    b = np.array([-0.1, 0.3, 0.6, -0.5])
    for w in (0, 0.15, 0.39, 1):
        se = power.mixture_se(a.std(), b.std(), (0.85 * a + 0.15 * b).std(), w)
        assert se == pytest.approx(((1 - w) * a + w * b).std())
    with pytest.raises(ValueError, match="incompatible bootstrap"):
        power.mixture_se(0.1, 0.1, 0.2, 0.15)


@pytest.mark.parametrize("scales", [(1.0, 1.0), (1.0, 3.0), (0.4, 0.1)])
def test_robust_design_reaches_target_over_entire_mixture_range(scales):
    c = 3.44
    a, b = scales
    solution = power.allocate(scales, c)
    member, masked = np.array(solution["member_families"]), np.array(solution["masked_families"])
    for w in np.linspace(0.15, 0.39, 31):
        mse = ((1 - w) * a) ** 2 / member + (w * b) ** 2 / masked
        assert np.all((c + power.Z80) * np.sqrt(mse) <= power.EFFECT)

    def worst(x):
        return np.maximum.reduce([((1 - w) * a) ** 2 / x + (w * b) ** 2 / (1 - x) for w in power.WEIGHTS])

    x = solution["member_fraction"]
    assert worst(x) <= worst(np.linspace(0.001, 0.999, 5000)).min() + 1e-13
    single = power.allocate(scales, c, (0.15, 0.15))
    assert single["member_fraction"] == pytest.approx(0.85 * a / (0.85 * a + 0.15 * b))
    assert solution["cost_ratio_vs_85_15"] <= 1


def test_all_required_means_combined_miss_probability_at_most_twenty_percent():
    c = 3.9
    a, b = 0.42, 0.27
    result = power.allocate((a, b), c, required_endpoints=4)
    member, masked = np.array(result["member_families"]), np.array(result["masked_families"])
    for w in power.WEIGHTS:
        s = np.sqrt(((1 - w) * a) ** 2 / member + (w * b) ** 2 / masked)
        p = power.ndtr(power.EFFECT / s - c)
        assert np.all(4 * (1 - p) <= 0.2)
    with pytest.raises(ValueError, match="unsupported design"):
        power.allocate((a, b), c, required_endpoints=0)


def test_journal_additions_failures_and_zeros_are_retained():
    vals = cumulative.intervals(
        {"loss": dict(delta=-0.1, se=0.01), "flat": dict(delta=0, se=0), "gain": dict(delta=0.03, se=0.003)},
        3.5,
    )
    h = dict(
        as_of="digest",
        contrasts=3,
        critical95=3.5,
        prefix={"a vs source": vals["gain"]},
        runs={
            "y": {"scores": {"ll_total": vals["loss"]}, "kind": "panel/issue"},
            "z": {"scores": {"rr": vals["flat"]}, "kind": "raw/weights"},
        },
    )
    report = power.journal(h, 20)
    assert report["positive"] == report["negative"] == 1
    assert report["n_inside_empirical_95_event"] == [0, 0, 1, 1]
    assert report["by_reference"]["raw/weights/rr"]["constant"] == 1
    assert report["as_of"] == h["as_of"]
    assert report["enlarged_contrasts"] == 3 + 30 * (8 + 6)
    assert report["intervals"]["y/ll_total"] == vals["loss"]
    h["runs"].pop("z")
    with pytest.raises(ValueError, match="incomplete journal"):
        power.journal(h, 20)


def test_historical_proxy_ignores_public_labels_and_forecast():
    pairs = [
        dict(pair=[i, j], block=[i // 8, j // 8], cells={"exact": [0.05, 0.04, 0.06]})
        for i in range(22)
        for j in range(i)
    ]
    archive = {"pairs": pairs, "n_families": 100}
    result = power._historical(archive)
    assert result["all"]["usable"] == 231
    for pair in pairs:
        pair.update(actual=-1, point={"held_exact": 1})
        pair["cells"]["exact"][0] = 0.02
    assert power._historical(archive) == result
    pairs[-1] = pairs[0]
    with pytest.raises(ValueError, match="incomplete historical"):
        power._historical(archive)
