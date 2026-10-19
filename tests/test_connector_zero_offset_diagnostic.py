"""CPU array/source contracts only. No neural libraries or model execution."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


diag = load_file(ROOT / 'scripts/v13/diagnose_connector_zero_offset.py', '_zero_diag_test')
helper = load_file(ROOT / 'scripts/v13/run_spectral_connector.py', '_zero_helper_test')


def artifact(out, name, arrays, *, native_dtypes=None):
    values, metadata = {}, {}
    for key, array in arrays.items():
        array = np.ascontiguousarray(array)
        dtype = (native_dtypes or {}).get(key, 'torch.' + str(array.dtype))
        raw = array.view(np.uint8)
        values[key], values['native_bytes__' + key] = array, raw
        metadata[key] = {'native_dtype': dtype, 'shape': list(array.shape),
            'native_bytes_sha256': hashlib.sha256(raw.tobytes()).hexdigest(),
            'values_sha256': hashlib.sha256(array.tobytes()).hexdigest(), 'values_dtype': str(array.dtype)}
    path = out / (name + '.npz')
    np.savez(path, **values)
    return {'path': path.name, 'sha256': diag.sha(path), 'tensors': metadata}


def fixture_payload(out):
    features = {'u': np.ones((2, 2), np.float32), 'raw_condition': np.ones((2, 2), np.float32),
        'peak_states': np.ones((2, 2, 2), np.float32), 'peak_mask': np.ones((2, 2), bool)}
    packed = {'tok_mz': np.array([[3, 7]], np.float64), 'tok_spec': np.array([[0, 1]], np.int16)}
    artifacts = {'features': artifact(out, 'features', features), 'packed': artifact(out, 'packed', packed),
        'condition_inputs': artifact(out, 'condition_inputs', features)}
    for route in diag.ROUTES:
        artifacts['unmodified_' + route] = artifact(out, 'unmodified_' + route,
            {'memory': np.ones((2, 2), np.float32), 'mask': np.ones((2, 2), bool)})
        stages = {name: np.zeros((2, 2), np.float32) if name == 'offsets' else np.ones((2, 2), np.float32) for name in diag.STAGES}
        stages['mask'] = np.ones((2, 2), bool)
        artifacts['probe_' + route] = artifact(out, 'probe_' + route, stages)
    params = {arm: {'parameter_hashes': {'weight': 'hash'}, 'training': True, 'generator_training': False,
        'zero_head': {'weight': diag.array_stats(np.zeros(2)), 'bias': diag.array_stats(np.zeros(1))}} for arm in ('direct', 'pooled')}
    (out / 'parameter_audit.json').write_text(json.dumps(params))
    return {'artifacts': artifacts, 'original_feature_hashes': {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in features.items()},
        'packed_input_hashes': {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in packed.items()},
        'parameter_audit_sha256': diag.sha(out / 'parameter_audit.json')}


def replace_stage(out, payload, route, stage, value):
    name = 'probe_' + route
    arrays = diag.read_arrays(out, payload['artifacts'][name])
    arrays[stage] = np.asarray(value, dtype=np.float32)
    payload['artifacts'][name] = artifact(out, name, arrays)


def test_distinct_protocol_is_finite_exact_seven_calls_and_no_fit():
    protocol = diag.protocol()
    assert protocol['total_compiled_neural_invocations'] == 7
    assert protocol['inverse']['calls'] + protocol['unmodified_calls'] + protocol['instrumented_calls'] == 7
    assert protocol['budget']['total_wall_cap_seconds'] == 300
    assert protocol['budget']['external_group_guard_seconds'] == 290
    assert protocol['budget']['max_attempts'] == 1
    assert {'fit', 'backward', 'optimizer', 'decoder'} <= set(protocol['forbidden'])
    assert diag.STAGES.index('preencoder') < diag.STAGES.index('encoder_0') < diag.STAGES.index('encoder_3') < diag.STAGES.index('final')


def test_wrong_original_source_pin_rejected_before_file_access(tmp_path):
    request = {'schema': diag.SCHEMA, 'protocol': diag.protocol(), 'sources': {name: {'path': 'missing', 'sha256': pin} for name, pin in diag.PINS.items()}}
    request['sources']['original_runtime']['sha256'] = 'wrong'
    with pytest.raises(ValueError, match='original scientific binding'):
        diag.validate_original_bindings(tmp_path, request)


def authority(job=15001):
    args = SimpleNamespace(queued_job_id=job, request_sha256='request_hash')
    value = {'execution_request_file_sha256': args.request_sha256, 'plan_file_sha256': diag.PINS['plan'],
        'consumer_sha256': diag.sha(Path(diag.__file__)), 'queued_job_id': job,
        'total_wall_cap_seconds': 300, 'external_group_guard_seconds': 290, 'max_attempts': 1,
        'max_parallel_runs': 1, 'priority': 0, 'execution_authorized': True, 'group_guard_admitted': True}
    return args, value


@pytest.mark.parametrize('job', [13934, 14081, 14085, 14094, 14095, 0, True])
def test_old_or_invalid_job_cannot_authorize_new_diagnostic(job):
    args, value = authority(job)
    with pytest.raises(ValueError, match='distinct actual new'):
        diag.validate_authority(value, args)


@pytest.mark.parametrize('field,value', [('total_wall_cap_seconds', 301), ('max_attempts', 2), ('execution_authorized', 1), ('group_guard_admitted', False)])
def test_source_bound_authority_cannot_expand_cap_or_relax_types(field, value):
    args, auth = authority()
    diag.validate_authority(auth, args)
    auth[field] = value
    with pytest.raises(ValueError, match='finite actual-job authority'):
        diag.validate_authority(auth, args)


def test_complete_replay_keeps_original_inputs_and_probe_equivalence_separate(tmp_path):
    payload = fixture_payload(tmp_path)
    result = diag.replay(tmp_path, payload, helper)
    assert result['original_inputs_reproduced'] is True
    assert result['stage_interpretation_qualified'] == {'direct': True, 'pooled': True}
    assert result['first_observed_value_difference_in_declared_probe_order'] == {'direct': None, 'pooled': None}
    assert result['offsets']['direct']['all_exact_zero'] is True
    assert result['initialization']['copied_parameter_hashes_exact'] is True
    assert result['initialization']['arms']['direct']['wrapper_training'] is True


def test_input_drift_is_completed_descriptive_result_without_original_localization(tmp_path):
    payload = fixture_payload(tmp_path)
    payload['original_feature_hashes']['u'] = 'old_different_hash'
    result = diag.replay(tmp_path, payload, helper)
    assert result['original_inputs_reproduced'] is False
    assert result['probe_equivalence']['direct']['qualified'] is True
    assert result['stage_interpretation_qualified']['direct'] is False


def test_probe_inequivalence_prevents_boundary_interpretation(tmp_path):
    payload = fixture_payload(tmp_path)
    replace_stage(tmp_path, payload, 'direct', 'final', np.full((2, 2), 2))
    result = diag.replay(tmp_path, payload, helper)
    assert result['probe_equivalence']['direct']['qualified'] is False
    assert result['stage_interpretation_qualified']['direct'] is False
    assert result['first_observed_value_difference_in_declared_probe_order']['direct'] is None


def test_canonical_stage_order_not_JSON_key_order_and_offset_nonzero_is_observed(tmp_path):
    payload = fixture_payload(tmp_path)
    replace_stage(tmp_path, payload, 'direct', 'condition', np.full((2, 2), 2))
    replace_stage(tmp_path, payload, 'direct', 'formula', np.full((2, 2), 3))
    result = diag.replay(tmp_path, payload, helper)
    assert result['first_observed_value_difference_in_declared_probe_order']['direct'] == 'condition'
    replace_stage(tmp_path, payload, 'pooled', 'offsets', np.full((2, 2), 0.5))
    result = diag.replay(tmp_path, payload, helper)
    assert result['offsets']['pooled']['nonzero_count'] == 4
    assert result['offsets']['pooled']['all_exact_zero'] is False


def test_equal_infinities_are_not_probe_equivalence_qualification(tmp_path):
    payload = fixture_payload(tmp_path)
    payload['artifacts']['unmodified_direct'] = artifact(tmp_path, 'unmodified_direct',
        {'memory': np.full((2, 2), np.inf, np.float32), 'mask': np.ones((2, 2), bool)})
    replace_stage(tmp_path, payload, 'direct', 'final', np.full((2, 2), np.inf))
    result = diag.replay(tmp_path, payload, helper)
    assert result['probe_equivalence']['direct']['gate_memory_exact'] is True
    assert result['probe_equivalence']['direct']['qualified'] is False
    assert result['stage_interpretation_qualified']['direct'] is False


def test_packed_hashes_and_artifact_changes_rejected(tmp_path):
    payload = fixture_payload(tmp_path)
    payload['packed_input_hashes']['tok_mz'] = 'wrong'
    with pytest.raises(ValueError, match='packed input keyset'):
        diag.replay(tmp_path, payload, helper)
    payload = fixture_payload(tmp_path)
    path = tmp_path / payload['artifacts']['features']['path']
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='changed tensor artifact'):
        diag.replay(tmp_path, payload, helper)


def test_unmodified_comparison_can_replay_without_any_probe_artifacts(tmp_path):
    payload = fixture_payload(tmp_path)
    partial = {key: value for key, value in payload['artifacts'].items() if not key.startswith('probe_')}
    result = diag.replay_unmodified(tmp_path, partial, payload['original_feature_hashes'], helper)
    assert result['unmodified']['direct']['gate_memory_exact'] is True
    assert all(result['original_feature_byte_matches'].values())


def test_bfloat16_native_bits_recover_lossless_numeric_values_without_torch(tmp_path):
    bits = np.array([0x3f80, 0xc000, 0], dtype=np.uint16)
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    raw = bits.view(np.uint8)
    path = tmp_path / 'bf16.npz'
    np.savez(path, state=values, native_bytes__state=raw)
    meta = {'path': path.name, 'sha256': diag.sha(path), 'tensors': {'state': {'native_dtype': 'torch.bfloat16',
        'shape': [3], 'values_dtype': 'float32', 'native_bytes_sha256': hashlib.sha256(raw.tobytes()).hexdigest(),
        'values_sha256': hashlib.sha256(values.tobytes()).hexdigest()}}}
    assert diag.read_arrays(tmp_path, meta)['state'].tolist() == [1, -2, 0]


def test_head_nonzero_is_reported_as_outcome_not_retried_or_hidden(tmp_path):
    payload = fixture_payload(tmp_path)
    params = diag.read(tmp_path / 'parameter_audit.json')
    params['pooled']['zero_head']['weight'] = diag.array_stats(np.ones(2))
    (tmp_path / 'parameter_audit.json').write_text(json.dumps(params))
    payload['parameter_audit_sha256'] = diag.sha(tmp_path / 'parameter_audit.json')
    result = diag.replay(tmp_path, payload, helper)
    assert result['initialization']['arms']['pooled']['zero_head_finite_exact_zero'] is False
