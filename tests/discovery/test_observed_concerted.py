from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_concerted_grade as reader
from scripts.discovery.observed_concerted_prices import STUDY


def test_same_marginal_erasure_keeps_own_calibration_and_transplants_are_explicit():
    assert len(STUDY.comparisons) == 34
    assert STUDY.comparisons[0] == ("full.products", "full.scalar")
    for k in STUDY.trained:
        assert STUDY.choices[k + "_erased"] == (k + "_erased", k)
        assert STUDY.choices[k + "_scalar"] == (k, "scalar")
        assert STUDY.choices["scalar_" + k] == ("scalar", k)
    with pytest.raises(ValueError):
        replace(STUDY, pairs=(*STUDY.pairs, ("scalar", "products")))
    with pytest.raises(ValueError):
        replace(STUDY, readers=STUDY.readers + (("x", "missing"),))
    with pytest.raises(ValueError):
        replace(STUDY, trained=("bonds", "scalar", "products"))


def test_typed_masks_and_peak_counts_preserve_all_slots_and_reject_signature_drift():
    groups = np.zeros((6, 4), np.int32)
    groups[:, 3] = -1
    menu = SimpleNamespace(sid=groups, groups=groups)
    top = np.array([0, 1, 0, 0, 2, 4])
    signatures = groups.copy()
    first = np.zeros((3, 6, 4), np.uint32)
    second = np.zeros((2, 3, 6, 4), np.uint32)
    # Two typed events on a single observed peak are still one peak.
    first[2, 0] = second[0, 2, 0] = 1 << 31
    # Two distinct peaks, including equal primary with different secondary.
    first[0, 1] = second[1, 2, 1] = 1
    second[1, 2, 1, 2] = 0
    signatures[1, 2] = 1
    # Equal broad coverage, distinct two-cut channel.
    second[0, 0, 2, :2] = second[1, 0, 2, 2] = 1
    first[0, 4, 1] = signatures[4, 1] = 1
    out = reader.subsets(menu, top, first, second, signatures)
    assert out["all"].sum() == 10 and not out["all"][-1].any()
    assert out["matched"].sum() == 4
    assert out["at_least_two"].sum() == 1 and out["at_least_two"][1, 0]
    assert out["chain_ring_different"].sum() == 1
    assert out["empty"].sum() == 3
    assert out["at_most_one"].sum() == 6
    signatures[0, 1] = 7
    with pytest.raises(ValueError, match="coverage"):
        reader.subsets(menu, top, first, second, signatures)


def test_analytic_dependence_mechanism_matches_two_direct_probability_differences():
    before = np.array([1.0, -1.0, 3.0])
    change = np.array([-0.4, 2.0, -2.0])
    start = np.array([0, 2])
    owner = np.array([0, 0, 1])

    def loss(alpha):
        x = before + alpha * change
        return np.log([1 + np.exp(-x[:2]).sum(), 1 + np.exp(-x[2])])

    report = reader.evidence(before, before + change, change, start, owner)
    np.testing.assert_allclose(report["log_gain"], loss(0) - loss(1))
    for k, alpha in (("initial", 0.0), ("final", 1.0)):
        eps = 1e-5
        numerical = (loss(alpha - eps) - loss(alpha + eps)) / (2 * eps)
        np.testing.assert_allclose(report[k], numerical)
    with pytest.raises(ValueError, match="intervention"):
        reader.evidence(before, before, change, start, owner)


def test_raw_preferences_conditional_likelihood_and_owner_weighting_are_distinct():
    target = np.array([0, 1, 3])
    use = np.array([[0, 1, 1], [1, 0, 0], [0, 0, 0]], bool)
    x = np.array([[3, 1, 4], [3, 2, 0], [-1, -1, -1]], np.float32)
    d = np.array([[2, 0, 0], [2, 0, 0], [0, 0, 0]], np.float32)
    raw = {k: x + d if k in STUDY.trained else x for k in STUDY.arms}
    m = SimpleNamespace(
        groups=np.zeros_like(x, np.int32),
        scores=np.zeros_like(x, float),
        valid=np.ones_like(x, bool),
        weighted=x.astype(float) * 0.2,
    )
    params = STUDY.calibration(
        {"reports": {k: {"calibration": [0.2, 0.5, 0]} for k in STUDY.trained}},
        {"coefficients": {"scalar": [0.3, 0.4, 0]}},
    )
    output, _ = STUDY.decisions(m, raw, params)
    rows = {k: {"top": z.argmax(1)} for k, z in output.items()}
    r = reader.compare(use, target, np.arange(3), rows, output, raw)
    assert (r["owners"], r["pairs"]) == (2, 3)
    assert r["scores"]["products"]["physical"] == 0.5
    assert r["scores"]["products_erased"]["physical"] == 0.25
    assert r["effects"]["products dependence"]["preference_above_half"]["mean"] == 0
    assert r["first"]["products - products_erased"] == dict(gained=1, lost=0)


def test_tie_controls_include_both_endpoints():
    scale = reader.resolution(np.array([0, 1e-5, -1.1e-5, -1e-4, 0.1]))
    assert (scale["zero"], scale["within_1e_minus_5"], scale["within_1e_minus_4"]) == (1, 2, 4)
    assert scale["maximum"] == 0.1 and scale["p05_p50_p95"][1] == 1.1e-5
