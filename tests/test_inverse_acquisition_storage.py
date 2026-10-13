"""Storage gates use full exact layouts and durable interrupted initialization."""
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.inverse.acquisition_storage import (
    allocation,
    array_spec,
    atomic_json,
    check_space,
    evidence_lock,
    initialize_arrays,
    policy,
    resolve_policy,
    validate_policy,
)


def workflow():
    path = Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/acquisitions.py'
    spec = importlib.util.spec_from_file_location('storage_test_workflow', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('dtype,shape', [('U19', (7,)), ('<f2', (5, 128)), ('?', (37,)), ('<i8', (2,))])
def test_exact_npy_bytes_include_headers(tmp_path, dtype, shape):
    path = tmp_path / 'array.npy'
    np.save(path, np.zeros(shape, dtype=dtype))
    assert array_spec(shape, dtype)['bytes'] == path.stat().st_size


def test_full_population_unicode_plan_preserves_all_rows_and_precision():
    queries = pl.DataFrame({'qid': [2, 111], 'metric_key': ['truth', 'longertruth'],
                            'split': ['train', 'development'], 'cell': ['npC2', 'pubC3'],
                            'formula': ['C2H6O', 'C100H202']})
    candidates = pl.DataFrame({'qid': [2, 2, 111], 'metric_key': ['a', 'longer_candidate', 'c'],
                               'formula': ['C2H6O', 'C2H6O', 'C100H202']})
    plan = workflow().storage_plan(queries, candidates, 9, 128, 20)
    assert len(plan['arrays']) == 12
    assert plan['arrays']['qid.npy']['dtype'] == '<U3'
    assert plan['arrays']['candidate_key.npy']['dtype'] == '<U16'
    assert plan['arrays']['truth_key.npy']['dtype'] == '<U11'
    assert plan['arrays']['split.npy']['dtype'] == '<U11'
    assert plan['arrays']['scores.npy']['shape'] == [9, 3]
    assert plan['arrays']['scores.npy']['dtype'] == '<f4'
    assert plan['arrays']['states.npy']['dtype'] == '<f2'
    assert plan['array_bytes'] == sum(s['bytes'] for s in plan['arrays'].values())


def test_interrupted_initialization_recovers_missing_files_without_resetting_written(tmp_path):
    plan = {'arrays': {'written.npy': array_spec((9,), bool), 'scores.npy': array_spec((9, 3), '<f4')}}
    binding = {'checkpoint': 'frozen', 'resource_policy': policy()}
    atomic_json(tmp_path / 'extraction-binding.json', {'state': 'initializing', 'binding': binding, 'plan': plan})
    np.save(tmp_path / 'written.npy', np.array([True] + [False] * 8))
    arrays = initialize_arrays(tmp_path, binding, plan)
    assert arrays['written.npy'][0]
    assert (tmp_path / 'scores.npy').exists()
    assert json.loads((tmp_path / 'extraction-binding.json').read_text())['state'] == 'ready'
    arrays['scores.npy'][0] = [1, 2, 3]
    arrays['scores.npy'].flush()
    assert initialize_arrays(tmp_path, binding, plan)['scores.npy'][0].tolist() == [1, 2, 3]
    (tmp_path / 'scores.npy').unlink()
    with pytest.raises(ValueError, match='ready evidence array missing'):
        initialize_arrays(tmp_path, binding, plan)


def test_initialization_rejects_existing_wrong_dtype_and_binding(tmp_path):
    plan = {'arrays': {'scores.npy': array_spec((2, 3), '<f4')}}
    atomic_json(tmp_path / 'extraction-binding.json',
                {'state': 'initializing', 'binding': {'identity': 1}, 'plan': plan})
    np.save(tmp_path / 'scores.npy', np.zeros((2, 3), dtype='<f2'))
    with pytest.raises(ValueError, match='shape/dtype/length'):
        initialize_arrays(tmp_path, {'identity': 1}, plan)
    with pytest.raises(ValueError, match='binding'):
        initialize_arrays(tmp_path, {'identity': 2}, plan)


def test_space_gate_uses_actual_evidence_filesystem_and_allocated_blocks(tmp_path, monkeypatch):
    evidence, fit = tmp_path / 'evidence', tmp_path / 'fit'
    evidence.mkdir()
    spec = array_spec((2048,), '<f4')
    plan = {'arrays': {'scores.npy': spec}}
    resources = policy(budget_bytes=100000, reserve_bytes=123, fit_artifact_bytes=1000, evidence_control_bytes=1000)
    np.save(evidence / 'scores.npy', np.zeros(2048, '<f4'))
    observed = []
    monkeypatch.setattr('casmi.inverse.acquisition_storage.shutil.disk_usage',
                        lambda path: observed.append(path) or SimpleNamespace(free=100000))
    result = check_space(plan, evidence, fit, resources)
    assert observed == [evidence]
    assert result['remaining_allocation_bytes'] == max(0, math.ceil(spec['bytes'] / os.statvfs(evidence).f_frsize) * os.statvfs(evidence).f_frsize -
               allocation(evidence / 'scores.npy')) + 2000
    monkeypatch.setattr('casmi.inverse.acquisition_storage.shutil.disk_usage', lambda _: SimpleNamespace(free=1))
    with pytest.raises(ValueError, match='available'):
        check_space(plan, evidence, fit, resources)
    with pytest.raises(ValueError, match='budget'):
        check_space(plan, evidence, fit, policy(1, 0, 0, 0))


def test_policy_is_integer_bytes_and_exact_fields():
    with pytest.raises(ValueError, match='integer'):
        policy(budget_bytes=24.)
    with pytest.raises(ValueError, match='fields'):
        validate_policy({'budget_bytes': 42})


def test_stale_partial_creation_is_recovered_only_for_bound_initializing_plan(tmp_path):
    plan = {'arrays': {'written.npy': array_spec((9,), bool), 'scores.npy': array_spec((9, 3), '<f4')}}
    binding = {'checkpoint': 'frozen'}
    atomic_json(tmp_path / 'extraction-binding.json', {'state': 'initializing', 'binding': binding, 'plan': plan})
    partial = tmp_path / 'scores.npy.initializing'
    partial.write_bytes(b'partial' * 10000)
    np.save(tmp_path / 'written.npy', np.array([True] + [False] * 8))
    check_space(plan, tmp_path, None, policy(100000, 0, 0, 10000))
    assert partial.exists(), 'coordinator inspection must leave active initialization untouched'
    assert initialize_arrays(tmp_path, binding, plan)['written.npy'][0]
    assert not partial.exists(), 'exclusive worker recovery removes its stale temporary'


def test_frozen_policy_load_rejects_conflicting_run_overrides():
    frozen = policy()
    assert resolve_policy(frozen, {'budget_bytes': None, 'reserve_bytes': frozen['reserve_bytes']}) == frozen
    with pytest.raises(ValueError, match='conflicts'):
        resolve_policy(frozen, {'budget_bytes': frozen['budget_bytes'] + 1})


def test_storage_gate_rejects_understated_plan(tmp_path):
    spec = array_spec((2,), '<f4')
    spec['bytes'] -= 1
    with pytest.raises(ValueError, match='inexact'):
        check_space({'arrays': {'scores.npy': spec}}, tmp_path, None, policy())


def test_null_and_non_ascii_identity_width_matches_legacy_numpy_export():
    queries = pl.DataFrame({'qid': [1], 'metric_key': ['truth'], 'split': ['train'],
                            'cell': ['npC2'], 'formula': [None]}, schema_overrides={'formula': pl.String})
    candidates = pl.DataFrame({'qid': [1, 1], 'metric_key': [None, 'é🧪'], 'formula': [None, 'C2H6O']})
    plan = workflow().storage_plan(queries, candidates, 2, 128, 20)
    for name, series in [('candidate_key', candidates['metric_key']), ('candidate_formula', candidates['formula'])]:
        legacy = series.to_numpy().astype(str)
        planned = np.asarray(legacy, dtype=plan['arrays'][name + '.npy']['dtype'])
        assert planned.tolist() == legacy.tolist()
        assert planned.dtype.itemsize == max(len(value) for value in legacy) * 4
    assert plan['arrays']['truth_formula.npy']['dtype'] == '<U4'


def test_unbound_existing_arrays_are_never_adopted(tmp_path):
    plan = {'arrays': {'written.npy': array_spec((2,), bool)}}
    np.save(tmp_path / 'written.npy', np.ones(2, bool))
    with pytest.raises(ValueError, match='lack a durable frozen binding'):
        initialize_arrays(tmp_path, {'checkpoint': 'new'}, plan)
    assert not (tmp_path / 'extraction-binding.json').exists()


def test_storage_inspection_keeps_active_temporary_and_credits_its_allocation(tmp_path, monkeypatch):
    plan = {'arrays': {'scores.npy': array_spec((4096,), '<f4')}}
    binding = {'checkpoint': 'frozen'}
    atomic_json(tmp_path / 'extraction-binding.json', {'state': 'initializing', 'binding': binding, 'plan': plan})
    temporary = tmp_path / 'scores.npy.initializing'
    temporary.write_bytes(b'x' * 8192)
    monkeypatch.setattr('casmi.inverse.acquisition_storage.shutil.disk_usage', lambda _: SimpleNamespace(free=100000))
    resources = policy(100000, 0, 0, 10000)
    with evidence_lock(tmp_path):
        result = check_space(plan, tmp_path, None, resources)
        assert temporary.read_bytes() == b'x' * 8192
        assert result['remaining_allocation_bytes'] == (
            max(0, result['array_physical_bytes'] - allocation(temporary)) +
            max(0, resources['evidence_control_bytes'] - allocation(tmp_path / 'extraction-binding.json')))
        with pytest.raises(RuntimeError, match='active extraction worker'):
            initialize_arrays(tmp_path, binding, plan)
    assert temporary.exists()


def test_completion_manifest_publication_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / 'manifest.json'
    atomic_json(path, {'complete': 'old'})
    def interrupted_replace(self, destination):
        raise InterruptedError('interrupted before completion publication')
    monkeypatch.setattr(Path, 'replace', interrupted_replace)
    with pytest.raises(InterruptedError):
        atomic_json(path, {'complete': 'new'})
    assert json.loads(path.read_text()) == {'complete': 'old'}
    assert json.loads(path.with_suffix('.json.tmp').read_text()) == {'complete': 'new'}


def test_chunk_commit_publishes_only_after_all_payloads_flush(tmp_path, monkeypatch):
    from casmi.inverse.acquisition_storage import commit_chunk

    events = []
    class Array:
        def __init__(self, name):
            self.name = name
            self.filename = tmp_path / name
            self.filename.touch()
        def flush(self):
            events.append(('flush', self.name))
        def __setitem__(self, rows, value):
            events.append(('publish', rows.tolist(), value))
    names = ['scores.npy', 'states.npy', 'metadata.npy', 'written.npy']
    arrays = {name: Array(name) for name in names}
    monkeypatch.setattr('casmi.inverse.acquisition_storage.os.fsync', lambda _: events.append(('fsync',)))
    commit_chunk(arrays, [3, 4])
    assert events[:6] == sum(([('flush', name), ('fsync',)] for name in names[:3]), [])
    assert events[6:] == [('publish', [3, 4], True), ('flush', 'written.npy'), ('fsync',)]


def test_failed_payload_sync_cannot_publish_rows(tmp_path, monkeypatch):
    from casmi.inverse.acquisition_storage import commit_chunk

    arrays = {}
    for name in ('scores.npy', 'states.npy', 'metadata.npy', 'written.npy'):
        arrays[name] = np.lib.format.open_memmap(tmp_path / name, mode='w+', shape=(4,), dtype=bool)
        arrays[name][:] = False
    arrays['written.npy'][1] = True
    def fail(_):
        raise OSError('injected payload sync failure')
    monkeypatch.setattr('casmi.inverse.acquisition_storage.os.fsync', fail)
    with pytest.raises(OSError, match='payload sync'):
        commit_chunk(arrays, [2, 3])
    np.testing.assert_array_equal(arrays['written.npy'], [False, True, False, False])


def test_execution_migration_retains_original_binding_and_requires_bound_proof(tmp_path):
    from casmi.inverse.acquisition_storage import apply_execution_migration, atomic_json, evidence_lock

    old = {'source': {'model': 'same', 'score': 'old'}, 'checkpoint': 'checkpoint', 'shape': [4, 8]}
    new = {**old, 'source': {'model': 'same', 'score': 'optimized'}}
    lifecycle = tmp_path / 'extraction-binding.json'
    atomic_json(lifecycle, {'state': 'ready', 'binding': old, 'plan': {}})
    proof_path = tmp_path / 'proof.json'
    proof = {'old_binding': old, 'new_binding': new, 'passed': True, 'performance_passed': True,
             'independent_scorer_proof_sha256': 'fullshape-proof', 'compared_committed_pairs': 100,
             'committed_chunks': [0, 3, 7],
             'independent_scorer_proof': {'passed': True, 'performance_passed': True,
                                          'old_source': old['source'], 'new_source': new['source'],
                                          'checkpoint': new['checkpoint']}}
    atomic_json(proof_path, proof)
    with evidence_lock(tmp_path) as lock:
        with pytest.raises(ValueError, match='population/checkpoint'):
            apply_execution_migration(tmp_path, {**new, 'checkpoint': 'different'}, proof_path, lock)
        assert json.loads(lifecycle.read_text())['binding'] == old
        apply_execution_migration(tmp_path, new, proof_path, lock)
        apply_execution_migration(tmp_path, new, proof_path, lock)  # exactly the same authorized transition is idempotent
    state = json.loads(lifecycle.read_text())
    assert state['binding'] == new and state['initial_binding'] == old
    assert len(state['execution_migrations']) == 1
    assert json.loads(Path(state['execution_migrations'][0]['proof_path']).read_text()) == proof


def test_partial_batch_replay_preserves_published_payloads():
    from casmi.inverse.acquisition_storage import stage_uncommitted_pairs

    arrays = {name: np.full((4, 2), 9., np.float32) for name in ('scores.npy', 'states.npy', 'metadata.npy')}
    arrays['written.npy'] = np.array([False, True, False, True])
    values = np.arange(8).reshape(4, 2)
    pending = stage_uncommitted_pairs(arrays, np.arange(4), values, values, values)
    np.testing.assert_array_equal(pending, [0, 2])
    for name in ('scores.npy', 'states.npy', 'metadata.npy'):
        np.testing.assert_array_equal(arrays[name][[1, 3]], [[9, 9], [9, 9]])
        np.testing.assert_array_equal(arrays[name][[0, 2]], values[[0, 2]])
    np.testing.assert_array_equal(arrays['written.npy'], [False, True, False, True])
