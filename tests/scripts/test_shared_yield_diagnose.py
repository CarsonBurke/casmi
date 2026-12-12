import numpy as np
import pytest

from scripts.shared_yield.diagnose import diagnose_scan, mixture


def test_shared_shape_signal_mass_gate_and_outside_sum_to_native_margin():
    mz = np.array([30., 50., 80., 90.])
    weights = np.sqrt([.5, .1, .3, .1])
    weights /= weights.sum()
    gate = np.array([1., 0., 4., 0.])
    a = np.log([.015, .003, .01, .01])
    b = np.log([.003, .008, .8, .01])
    precursor = 90.
    log_range = np.log(precursor + 2)
    a[2] = -np.inf
    meta = [(weights @ mixture(signal, gate, log_range), 0., log_range, precursor) for signal in (a, b)]
    rows = [np.stack((np.arange(4), mz, weights, signal, signal, gate)) for signal in (a, b)]
    result = diagnose_scan(*rows, *meta)
    assert result["shared_peaks"] == 2
    assert result["exclusive_peaks"] == 1
    assert result["truth_kl"] == pytest.approx(0., abs=1e-12)
    assert result["yield_margin"] > 0
    assert result["native_margin"] < 0
    assert (result["sqrt_yield_margin"] + result["shared_signal_mass_margin"] + result["shared_gate_delta"]
            + result["outside_native_margin"]) == pytest.approx(result["native_margin"], abs=1e-12)
