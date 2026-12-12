import numpy as np
import pytest

from scripts.discovery.incumbent_terms import LITE, breakdown, lite_terms, release_term

W = dict(
    inc_slot1_hyp=1.0,
    inc_rank_adv=0.3,
    h1_m_level=0.45,
    f0_hm_gap=0.5,
    s2_m1_margin_z=-0.2,
    e2e_p_absent_c=0.25,
)


def test_incumbent_advantage_respects_original_hypothesis_release():
    assert release_term(-2.0, -1.0, W) == pytest.approx(1 + 0.3 * np.log(2.0))
    assert release_term(-1.0, -20.0, W) == pytest.approx(-0.3 * np.log(20.0))
    assert release_term(-1000.0, -1.0, W) == pytest.approx(1.9)


def test_no_forward_reselects_hypothesis_and_drops_all_forward_terms():
    h = np.array([0, 2])
    scores = {k: np.array([3.0, -2.0, 0.0]) for k in LITE}
    scores["lite_no_f0"] = np.array([-1.0, -2.0, 1.5])
    rel = np.array([-1.0, -2.0, -3.0])
    prices = lite_terms(h, 1, np.array([7.0, 2.0, 4.0]), rel, scores, 0.1, W)
    assert prices["lite"] == pytest.approx(0.1 + 0.45 + 0.5 + release_term(-2.0, -1.0, W))
    assert prices["lite_no_f0"] == pytest.approx(0.1 + 1.5 * 0.45 / 3 + release_term(-2.0, -3.0, W))


def test_bounded_residual_detects_misattribution():
    bias = 0.2
    delta = bias + release_term(-1.0, -2.0, W) + 0.45 + 0.5
    columns = {
        "hyp": np.array([False, True]),
        "f0": np.array([1.0, 6.0]),
        "release": np.array([-1.0, -2.0]),
        "stage2_score": np.array([0.0, np.nan]),
        "p_absent": np.array([np.nan, np.nan]),
        "score": np.array([0.0, delta]),
        **{k: np.array([0.0, 3.0]) for k in LITE},
    }
    prices, err = breakdown(columns, bias, W, 0.02)
    assert err < 1.0e-12
    assert prices["history_no_f0"] == pytest.approx(delta - 0.5)
    assert prices["history_no_level"] == pytest.approx(delta - 0.45)
    columns["score"][1] += 0.04
    with pytest.raises(ValueError, match="outside bound"):
        breakdown(columns, bias, W, 0.02)
