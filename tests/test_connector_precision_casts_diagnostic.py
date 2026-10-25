"""CPU contracts and array arithmetic; no neural model execution."""
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from connector_precision_fixture import build_packet

ROOT = Path(__file__).resolve().parents[1]


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


trial = load_file(ROOT / 'scripts/v13/diagnose_connector_precision_casts.py', '_precision_test')
parent = load_file(ROOT / 'scripts/v13/diagnose_connector_zero_offset.py', '_precision_parent_test')
diagnostics = load_file(ROOT / 'scripts/v13/run_spectral_connector.py', '_precision_memory_test')


def auth(job=15099):
    args = SimpleNamespace(queued_job_id=job, request_sha256='request')
    authority = {'execution_request_file_sha256': 'request', 'plan_file_sha256': trial.PLAN_SHA,
        'consumer_sha256': trial.sha(Path(trial.__file__)), 'queued_job_id': job,
        'total_wall_cap_seconds': 120, 'external_group_guard_seconds': 110, 'max_attempts': 1,
        'max_parallel_runs': 1, 'priority': 0, 'execution_authorized': True, 'group_guard_admitted': True}
    return args, authority


def test_single_fixed_policy_and_three_entries_without_inverse_or_fit():
    protocol = trial.protocol()
    assert protocol['policy']['emulate_precision_casts'] is True
    assert protocol['explicit_encoder_entry_calls'] == 3
    assert protocol['routes'] == ['U', 'direct', 'pooled']
    assert {'inverse', 'probes', 'source_census', 'config_grid', 'fit', 'decoder', 'retry'} <= set(protocol['forbidden'])
    assert protocol['budget']['total_wall_cap_seconds'] == 120
    assert protocol['budget']['external_group_guard_seconds'] == 110


@pytest.mark.parametrize('job', [13934, 14081, 14085, 14094, 14095, 14112, 14116, True, 0])
def test_existing_trials_cannot_authorize_precision_intervention(job):
    args, value = auth(job)
    with pytest.raises(ValueError, match='distinct actual new'):
        trial.validate_authority(value, args)


def test_authority_cannot_reset_or_expand_finite_budget():
    args, value = auth()
    trial.validate_authority(value, args)
    value['max_attempts'] = 2
    with pytest.raises(ValueError, match='finite source-bound'):
        trial.validate_authority(value, args)


def inputs():
    tensors, arrays = {}, {}
    for name, (dtype, shape) in trial.INPUTS.items():
        numpy_dtype = {'torch.float32': np.float32, 'torch.bool': np.bool_, 'torch.int64': np.int64}[dtype]
        array = np.zeros(shape, numpy_dtype)
        arrays[name] = array
        tensors[name] = {'native_dtype': dtype, 'shape': shape, 'source_strides': [s // array.itemsize for s in array.strides],
            'source_storage_offset': 0, 'source_contiguous': True}
    return {'tensors': tensors}, arrays


def test_all_seven_inputs_require_original_native_dtype_shape_stride_and_offset():
    artifact, arrays = inputs()
    trial.validate_input_layout(artifact, arrays)
    for field, value in [('native_dtype', 'torch.float64'), ('source_storage_offset', 1), ('source_strides', [1, 64])]:
        modified = copy.deepcopy(artifact)
        modified['tensors']['u'][field] = value
        with pytest.raises(ValueError, match='native input layout'):
            trial.validate_input_layout(modified, arrays)
    del arrays['mass']
    with pytest.raises(ValueError, match='all7'):
        trial.validate_input_layout(artifact, arrays)


def test_initial_parameter_bytes_must_match_parent_not_only_zero_head():
    params = {arm: {'parameter_hashes': {'hidden_weight': 'hash', 'zero_head': 'zero'}, 'training': True,
        'generator_training': False} for arm in ('direct', 'pooled')}
    trial.validate_parameter_identity(copy.deepcopy(params), params)
    changed = copy.deepcopy(params)
    changed['direct']['parameter_hashes']['hidden_weight'] = 'changed'
    with pytest.raises(ValueError, match='connector bytes'):
        trial.validate_parameter_identity(changed, params)


def artifact(dtype='torch.float32'):
    return {'tensors': {'memory': {'native_dtype': dtype}, 'mask': {'native_dtype': 'torch.bool'}}}


def memory(value=1):
    return {'memory': np.full((2, 2), value, np.float32), 'mask': np.ones((2, 2), bool)}


def test_exact_forecast_includes_native_dtype_mask_and_finiteness():
    reference, arrays = artifact(), memory()
    assert trial.compare(parent, diagnostics, reference, arrays, reference, arrays)['finite_exact'] is True
    assert trial.compare(parent, diagnostics, reference, arrays, artifact('torch.bfloat16'), arrays)['finite_exact'] is False
    nonfinite = memory(np.inf)
    result = trial.compare(parent, diagnostics, reference, nonfinite, reference, nonfinite)
    assert result['gate_memory_exact'] is True
    assert result['finite_exact'] is False
    changed = memory()
    changed['mask'][0, 0] = False
    assert trial.compare(parent, diagnostics, reference, arrays, reference, changed)['finite_exact'] is False


def test_new_internal_equality_does_not_hide_changed_production_U(monkeypatch, tmp_path):
    references = {route: {'name': 'parent_' + route, **artifact()} for route in trial.ROUTES}
    strict = {route: {'name': 'strict_' + route, **artifact()} for route in trial.ROUTES}
    saved = {value['name']: memory(1) for value in references.values()}
    saved.update({value['name']: memory(2) for value in strict.values()})
    fake_parent = SimpleNamespace(read_arrays=lambda out, ref: saved[ref['name']], compare_arrays=parent.compare_arrays)
    bundle = {'artifacts': {'unmodified_' + route: value for route, value in references.items()}}
    result = trial.replay(tmp_path, {'artifacts': strict}, fake_parent, diagnostics, tmp_path, bundle)
    assert result['forecast_both_strict_heads_finite_exact_equal_strict_U'] is True
    assert result['strict_U_production_reference_changed'] is True
    assert result['each_strict_versus_14112_native']['U']['memory_error']['max_abs'] == 1


def test_durable_pre_model_policy_must_match_receipt_and_compilation_contract():
    receipt = {'policy_before': {'emulate_precision_casts': False, 'eager_numerics_use_pytorch_libdevice': False},
        'policy_active': {'emulate_precision_casts': True, 'eager_numerics_use_pytorch_libdevice': False},
        'controlled_settings': {'native_bf16_supported': True}, 'cache_environment': {}}
    policy = {'before': receipt['policy_before'], 'active': receipt['policy_active'],
        'scope': trial.protocol()['policy']['scope'], 'compilation': trial.protocol()['compilation'],
        'controlled_settings': receipt['controlled_settings'], 'cache_environment': receipt['cache_environment']}
    trial.validate_policy_audit(policy, receipt)
    changed = copy.deepcopy(policy)
    changed['compilation']['fullgraph'] = False
    with pytest.raises(ValueError, match='pre-model precision policy audit'):
        trial.validate_policy_audit(changed, receipt)
    changed = copy.deepcopy(policy)
    changed['active']['emulate_precision_casts'] = False
    with pytest.raises(ValueError, match='pre-model precision policy audit'):
        trial.validate_policy_audit(changed, receipt)


@pytest.mark.parametrize('field', trial.CONTROLLED_SETTINGS)
def test_every_recorded_controlled_setting_is_required_unchanged(field):
    parent_settings = {'torch': 'version', 'cuda': 'cuda', 'device': 'device', 'capability': [12, 0],
        'native_bf16_supported': True, 'float32_matmul_precision': 'high', 'matmul_allow_tf32': True,
        'cudnn_allow_tf32': True, 'deterministic_algorithms_enabled': False}
    trial.validate_controlled_settings(copy.deepcopy(parent_settings), parent_settings)
    current = copy.deepcopy(parent_settings)
    current[field] = 'changed'
    with pytest.raises(ValueError, match='controlled runtime settings'):
        trial.validate_controlled_settings(current, parent_settings)



def test_real_installed_inductor_policy_API_without_CUDA_or_model_execution():
    source = r"""
import json
import runpy
import sys
import torch
import torch._inductor.config as config
assert not torch.cuda.is_initialized()
snapshot = runpy.run_path(sys.argv[1])["precision_policy_snapshot"]
before = snapshot(config)
assert before["eager_numerics_use_pytorch_libdevice"] == config.eager_numerics.use_pytorch_libdevice
with config.patch({"emulate_precision_casts": True}):
    active = snapshot(config)
    assert active["emulate_precision_casts"] is True
    assert not torch.cuda.is_initialized()
after = snapshot(config)
assert after == before
assert not torch.cuda.is_initialized()
print(json.dumps({"before": before, "active": active, "after": after, "CUDA_initialized": torch.cuda.is_initialized()}))
"""
    result = subprocess.run([sys.executable, '-B', '-c', source, trial.__file__],
        check=True, capture_output=True, text=True, timeout=30)
    observed = json.loads(result.stdout)
    assert observed['active']['emulate_precision_casts'] is True
    assert observed['before'] == observed['after']
    assert observed['CUDA_initialized'] is False
    assert set(observed['before']) == set(trial.protocol()['policy_snapshot_fields'])



def test_legacy_wrong_namespace_witness_is_not_accepted_as_current_policy_evidence():
    receipt = {'policy_before': {'emulate_precision_casts': False, 'triton_use_pytorch_libdevice': False},
        'policy_active': {'emulate_precision_casts': True, 'triton_use_pytorch_libdevice': False},
        'controlled_settings': {}, 'cache_environment': {}}
    policy = {'before': receipt['policy_before'], 'active': receipt['policy_active'],
        'scope': trial.protocol()['policy']['scope'], 'compilation': trial.protocol()['compilation'],
        'controlled_settings': {}, 'cache_environment': {}}
    with pytest.raises(ValueError, match='pre-model precision policy audit'):
        trial.validate_policy_audit(policy, receipt)


def test_production_historical_pins_reject_synthetic_packet(tmp_path):
    packet = build_packet(tmp_path, trial, parent, diagnostics)
    with pytest.raises(ValueError, match='wrong completed14112/source policy binding'):
        trial.parent_context(tmp_path, trial.read(packet['request']['path']))


def test_CLI_qualifies_synthetic_parent_packet_and_installed_API_without_model(tmp_path):
    packet = build_packet(tmp_path, trial, parent, diagnostics)
    result = subprocess.run(packet['command'], check=True, capture_output=True, text=True, timeout=30)
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert records[0]['status'] == 'CPU_diagnostic_replay_passed'
    assert records[-1]['status'] == 'CPU_actual_entrypoint_qualification_passed'
    assert records[-1]['CUDA_initialized'] is False
    assert records[-1]['model_calls'] == 0
    assert not packet['output'].exists()


def test_optional_historical_packet_CLI_qualification_without_model(tmp_path):
    # This checks the real archived lineage when available. The always-running
    # synthetic test above checks verifier behavior, not historical provenance.
    request_path = ROOT / 'data/tmp/connector_precision_readiness_20261019_v1/request.json'
    if not request_path.exists():
        pytest.skip('optional historical precision request packet not present')
    request = trial.read(request_path)
    missing = [name for name, ref in request['sources'].items() if not (ROOT / ref['path']).exists()]
    if missing:
        pytest.skip('optional historical precision source packet incomplete: ' + ', '.join(missing))
    packet = tmp_path / 'historical-qualification'
    packet.mkdir()
    consumer = packet / 'consumer.py'
    consumer.write_bytes(Path(trial.__file__).read_bytes())
    request['protocol'] = trial.protocol()
    request['sources']['consumer'] = {'path': str(consumer), 'sha256': trial.sha(consumer)}
    request_path = packet / 'request.json'
    request_path.write_text(json.dumps(request))
    args, authority = auth()
    authority['execution_request_file_sha256'] = trial.sha(request_path)
    authority_path = packet / 'synthetic-authority-NOT-A-JOB.json'
    authority_path.write_text(json.dumps(authority))
    output = tmp_path / 'unused-output'
    command = [sys.executable, '-B', str(consumer), '--source-root', str(ROOT),
        '--request', str(request_path), '--request-sha256', trial.sha(request_path),
        '--authorization-file', str(authority_path), '--queued-job-id', str(args.queued_job_id),
        '--out', str(output), '--execution-authorized', '--qualify-only']
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert records[0]['status'] == 'CPU_diagnostic_replay_passed'
    assert records[-1]['status'] == 'CPU_actual_entrypoint_qualification_passed'
    assert records[-1]['CUDA_initialized'] is False
    assert records[-1]['model_calls'] == 0
    assert not output.exists()


def test_CLI_real_parent_verifier_rejects_changed_native_array_bytes(tmp_path):
    packet = build_packet(tmp_path, trial, parent, diagnostics)
    path = packet['condition_path']
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays['native_bytes__u'].flat[0] = 1
    np.savez_compressed(path, **arrays)
    # Rebind the outer container/bundle so rejection must come from the real
    # native-array verifier, rather than its earlier file SHA admission.
    bundle = trial.read(packet['bundle_path'])
    bundle['artifacts']['condition_inputs']['sha256'] = trial.sha(path)
    packet['bundle_path'].write_text(json.dumps(bundle))
    pins_path = Path(packet['pins']['path'])
    pins = trial.read(pins_path)
    pins['precision']['parent_bundle'] = trial.sha(packet['bundle_path'])
    pins_path.write_text(json.dumps(pins))
    request_path = Path(packet['request']['path'])
    request = trial.read(request_path)
    request['sources']['parent_bundle']['sha256'] = pins['precision']['parent_bundle']
    request_path.write_text(json.dumps(request))
    command = packet['command']
    request_sha = trial.sha(request_path)
    command[command.index('--request-sha256') + 1] = request_sha
    authority_path = Path(command[command.index('--authorization-file') + 1])
    authority = trial.read(authority_path)
    authority['execution_request_file_sha256'] = request_sha
    authority_path.write_text(json.dumps(authority))
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert 'changed tensor values/native bytes' in result.stderr
    assert not packet['output'].exists()
