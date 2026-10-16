"""Independent FP64 fixed-output semantics and prospective engineering-policy tests."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    'fcp_export_envelope', Path(__file__).parents[1] / 'scripts/fcp/verify_export_envelope.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(gate=.3):
    out = {'log_item': np.log(np.array([[.2, .5]]) * gate), 'log_noise': np.log([1 - gate])}
    batch = {'peak_spec': [0, 0], 'e_peak': [0, 0], 'e_item': [0, 1],
             'domain_id': [0], 'mode': [0], 'e_mz': [100., 100.], 'e_dmz': [0., .001],
             'log_range': [2.]}
    parameters = {'offset_ppm': [[0., 0.]], 'log_sigma_ppm': np.log([4.]), 'log_sigma_abs': np.log(.0005)}
    return out, batch, parameters


def test_reference_matches_manual_mixture_and_unsupported_peak():
    out, batch, parameters = fixture()
    result = module.density_reference(out, batch, parameters)
    var = (4 * 100 * 1e-6) ** 2 + .0005 ** 2
    expected = np.log(.2 / np.sqrt(2 * np.pi * var) + .5 * np.exp(-.001 ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)) + 2
    assert result[0] == pytest.approx(expected, abs=1e-12)
    assert np.isneginf(result[1])


def test_reference_is_gate_free_at_fixed_item_states():
    a, batch, parameters = fixture(.3)
    b, _, _ = fixture(.8)
    np.testing.assert_allclose(module.density_reference(a, batch, parameters),
                               module.density_reference(b, batch, parameters), rtol=1e-13)


def test_reference_rejects_impossible_noise_probability():
    out, batch, parameters = fixture()
    out['log_noise'] = [0.]
    with pytest.raises(ValueError, match='strictly negative'):
        module.density_reference(out, batch, parameters)


def test_guard_uses_matched_energy_not_maximum_trial():
    result = module.rms_guard([1., 3.], [1., 1.], [3., 3.])
    assert result['allowed_rms'] == pytest.approx(np.sqrt(10))
    assert result['passes']
    assert not module.rms_guard([1., 3.], [1., 1.], [4., 4.])['passes']


def test_zero_denominator_requires_exact_zero():
    assert module.rms_guard([0.], [0.], [0.])['passes']
    assert not module.rms_guard([0.], [0.], [np.finfo(float).eps])['passes']


@pytest.mark.parametrize('values', [([], [], []), ([1], [1, 2], [1]), ([1], [1], [np.nan]), ([-1], [1], [1])])
def test_guard_rejects_invalid_or_unmatched_measurements(values):
    with pytest.raises(ValueError):
        module.rms_guard(*values)


def test_original_tolerance_is_confined_to_same_output_reference():
    assert module.POLICY['reference_rtol'] == module.POLICY['reference_atol'] == 2e-5
    assert module.POLICY['fresh_batches'] == [1, 2, 3]
    assert module.POLICY['version'] == 'fcp-export-envelope-v2'
    assert 'spec_ll and peak_dens' in module.POLICY['noise_guard']
    good = {'support_identical': True, 'nonfinite_patterns_identical': True,
            'nan_count': 0, 'original_tolerance_mismatches': 0}
    assert module.reference_passes(good)
    assert not module.reference_passes({**good, 'original_tolerance_mismatches': 1})


def test_reference_tracks_edge_spectrum_domain_and_flat_item_indices():
    out = {'log_item': np.log([[.1, .2], [.3, .4]]), 'log_noise': np.log([.6, .2])}
    batch = {'peak_spec': [0, 1], 'e_peak': [1, 0], 'e_item': [3, 1],
             'domain_id': [0, 1], 'mode': [0, 1], 'e_mz': [200., 100.],
             'e_dmz': [.002, .001], 'log_range': [2., 3.]}
    parameters = {'offset_ppm': [[1., 0.], [0., 2.]],
                  'log_sigma_ppm': np.log([4., 8.]), 'log_sigma_abs': np.log(.0005)}
    expected = []
    for probability, gate, mz, dmz, offset, sigma, log_range in [
        (.2, .4, 100., .001, 1., 4., 2.), (.4, .8, 200., .002, 2., 8., 3.)
    ]:
        variance = (sigma * mz * 1e-6) ** 2 + .0005 ** 2
        residual = dmz - offset * mz * 1e-6
        expected.append(np.log(probability / gate) - .5 * residual ** 2 / variance
                        - .5 * np.log(2 * np.pi * variance) + log_range)
    np.testing.assert_allclose(module.density_reference(out, batch, parameters), expected, atol=1e-12)


def test_reference_detects_gate_change_without_compensating_item_change():
    out, batch, parameters = fixture(.3)
    corrupted = {**out, 'log_noise': np.log([.2])}
    original = module.density_reference(out, batch, parameters)
    actual = module.density_reference(corrupted, batch, parameters)
    assert actual[0] - original[0] == pytest.approx(np.log(.3 / .8))
