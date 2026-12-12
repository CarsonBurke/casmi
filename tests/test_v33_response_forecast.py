"""Single-observation prediction and strict treatment of pair-derived targets."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from scripts.v33 import response_forecast as forecast
from scripts.v33.response_forecast_fit import summarize


@pytest.fixture
def example():
    # Three pairs with a directional intensity response and unrelated scan
    # scales, followed by two queries that cannot identify a relative scale.
    off = np.array([0, 3, 6, 9, 12, 15, 18, 18, 19])
    owner = np.repeat(np.arange(8), np.diff(off))
    path = np.zeros((len(owner), 2, 78))
    path[:, :, 0] = np.log(4)
    path[np.arange(0, 18, 3), 0, 2] = 1
    path[np.arange(2, 18, 3), 1, 2] = 1
    edit = np.zeros((len(owner), 2, 32))
    q = np.zeros((len(owner), 8))
    signed = path[:, 0, 2] - path[:, 1, 2]
    ratio = signed * (1 - 2 * (owner % 2))
    q[:, 4] = (ratio * 0.5 - owner - 3) / 8
    fit = np.array([True, True, False, False])
    valid = fit[owner // 2]
    return forecast.Observations(off, path, edit, q), fit, valid, np.where(valid, ratio, 0.0)


def test_orientation_and_amplitude_are_necessary(example):
    data, *targets = example
    models, counts = forecast.fit(data, *targets)
    assert counts == dict(scans=4, ions=12)
    ids = np.array([4, 5, 6, 7])
    scores = forecast.predict(data, ids, models)
    assert scores["full"][0] > 0 > scores["full"][1]
    assert not scores["flat"].any()
    assert not scores["full"][2:].any()
    swapped = replace(data, path=data.path[:, ::-1], edit=data.edit[:, ::-1])
    reverse = forecast.predict(swapped, ids, models)
    for k, v in scores.items():
        np.testing.assert_array_equal(v, -reverse[k])
    data.q[12:15, 4] += 1
    data.q[15:18] = 1000
    np.testing.assert_allclose(forecast.predict(data, np.array([4]), models)["full"], scores["full"][:1])


def test_mask_held_partner_and_derived_features_cannot_leak(example):
    data, fit, valid, ratio = example
    original, _ = forecast.fit(*example)
    data.path[12:] = np.nan
    data.q[12:] = np.nan
    data.edit[12:] = np.nan
    data.path[:, :, 60:] = np.nan
    data.edit[:, :, 20:] = np.nan
    data.q[:, 5] = np.nan
    actual, _ = forecast.fit(*example)
    for name in original:
        for k, coef in vars(original[name]).items():
            np.testing.assert_array_equal(coef, getattr(actual[name], k))
    valid[12] = True
    with pytest.raises(ValueError, match="escaped"):
        forecast.fit(data, fit, valid, ratio)
    valid[12] = False
    ratio[12] = 1
    with pytest.raises(ValueError, match="unmasked"):
        forecast.fit(data, fit, valid, ratio)


def test_flat_attack_is_exact_permutation_mean_for_nonconstant_midpoint(example):
    data, *_ = example
    data.q[12:15, 0] = [0.1, 0.3, 0.8]
    models, _ = forecast.fit(*example)
    models["full"].mid[0] = 0.75
    ids = np.array([4])
    scores = forecast.predict(data, ids, models)
    assert scores["flat"][0] != 0
    null = []
    for values in permutations(data.q[12:15, 4].copy()):
        data.q[12:15, 4] = values
        null.append(forecast.predict(data, ids, models)["full"])
    np.testing.assert_allclose(np.mean(null, axis=0), scores["flat"])
    data.path[12:15, 1] = 0
    assert forecast.predict(data, ids, models)["full"][0] == 0


def test_component_summary_splits_ties_and_pairs_resampling():
    full = np.array([[1, -1], [0, 0], [1, 2.0]])
    groups = {"all": np.ones(3, bool)}
    report = summarize({"full": full, "equal": full.copy()}, groups, np.array(["a", "a", "b"]))["all"]
    assert report["pairs"] == 3 and report["components"] == 2
    metrics = report["metrics"]
    assert metrics["full"]["single"] == 2 / 3 and metrics["full"]["both"] == 1 / 3
    assert metrics["equal"]["full_minus_arm"] == [0, 0, 0]
