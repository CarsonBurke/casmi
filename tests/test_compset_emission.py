import numpy as np
import pytest

from scripts.compset_align.emission import matched_margins


def observed(broad, tight, *, gate=None, mz=None):
    shape = np.arange(3)
    return np.stack((shape, [100., 150., 400.] if mz is None else mz, [.2, .6, .2], broad, tight,
                     np.array([.5, -.75, 0.]) if gate is None else gate))


def density(rows, log_range, source=3):
    logsignal, gate = rows[source], rows[5]
    noise_to_signal = np.exp(gate)
    return (np.exp(logsignal) + noise_to_signal / np.exp(log_range)) / (1. + noise_to_signal)


def native(rows, log_range):
    return rows[2] @ np.log(density(rows, log_range))


def test_peak_competition_uses_same_sqrt_weights_and_distinct_tight_control():
    a = observed([3., 0., 5.], [-np.inf, 0., 5.])
    b = observed([-.5, .7, 1.], [-.5, .7, 1.])
    log_range, precursor = 6., 400.
    ma = (native(a, log_range), log_range, precursor)
    mb = (native(b, log_range), log_range, precursor)
    got = matched_margins(a, b, ma, mb)
    assert got["native"] == pytest.approx(ma[0] - mb[0])
    for name, source in (("broad", 3), ("tight", 4)):
        pa, pb = density(a, log_range, source), density(b, log_range, source)
        q_a = np.exp(a[source]) / (pa * (1. + np.exp(a[5])))
        q_b = np.exp(b[source]) / (pb * (1. + np.exp(b[5])))
        weight = np.array([.2, .6, 0.])
        log_margin = np.log(pa / pb)
        assert got[f"{name}_pointwise"] == pytest.approx(weight @ log_margin)
        assert got[f"{name}_spread"] == pytest.approx(weight @ (log_margin * np.abs(q_a - q_b)))
        assert got[f"{name}_bayes_vote"] == pytest.approx(weight @ ((pa - pb) / (pa + pb)))
    assert got["broad_pointwise"] != got["tight_pointwise"]
    for name, value in matched_margins(b, a, mb, ma).items():
        assert value == pytest.approx(-got[name])


def test_shared_observed_coordinates_and_reconstructed_native_likelihood_required():
    a = observed([-np.inf, 0., 1.], [-np.inf, -np.inf, 1.])
    args = (native(a, 6.), 6., 400.)
    assert all(value == 0. for value in matched_margins(a, a, args, args).values())
    wrong = a.copy()
    wrong[1, 1] += .01
    with pytest.raises(ValueError, match="identical observed"):
        matched_margins(a, wrong, args, args)
    with pytest.raises(ValueError, match="likelihood parity"):
        matched_margins(a, a, (0., *args[1:]), args)
