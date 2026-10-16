"""Operational graph/provenance contracts, no scientific workers or jobs."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'fcp_transfer_followup', Path(__file__).parents[1] / 'scripts/fcp/run_transfer_followup.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def manifest(out):
    return {'out': str(out), 'python': '/python', 'rank_source': '/old/rank', 'fcp_source': '/old/fcp',
            'inputs': {name: {'path': '/inputs/' + name, 'sha256': name} for name in
                       ('v2_checkpoint', 'control_checkpoint', 'query_checkpoint', 'shortlist', 'queries', 'pool', 'stage1')},
            'source_hashes': {'executor/worker.py': 'a'}, 'fcp_source_hashes': {'src/model.py': 'b'},
            'runtime_versions': {'torch': 'frozen'},
            'evidence': {arm: {'directory': str(out / 'evidence' / arm),
                               'scores': str(out / 'evidence' / arm / 'scores.parquet')} for arm in module.ARMS},
            'deployment_cost_output': str(out / 'deployment_cost.json')}


def test_full_graph_preserves_obligation_but_initial_contrast_is_finite(tmp_path):
    stages = module.stage_plan(manifest(tmp_path), '/old/cache')
    assert len(stages) == 253  #252 historical stages plus explicitly narrower initial report
    assert sum(s['initial'] for s in stages.values()) == 67
    assert len(stages['report']['dependencies']) == 200
    assert len(stages['initial-report']['dependencies']) == 15
    assert all('rank-' + system + '-0-' in name for name in stages['initial-report']['dependencies']
               for system in module.INITIAL_SYSTEMS if name.startswith('rank-' + system + '-'))
    assert not stages['report']['initial']
    assert 'cache-prepare' not in stages
    for stage in stages.values():
        assert set(stage['dependencies']) <= stages.keys()


def test_exports_are_fresh_but_cache_and_sources_are_original(tmp_path):
    stages = module.stage_plan(manifest(tmp_path), '/immutable/cache/molstore')
    for arm in module.ARMS:
        stage = stages['export-' + arm]
        command = stage['command']
        assert command[command.index('--molstore') + 1] == '/immutable/cache/molstore'
        assert command[command.index('--out') + 1] == str(tmp_path / 'evidence' / arm)
        assert stage['cwd'] == '/old/fcp'
        assert stage['hard_minutes'] == 29
        assert stage['gpu']
        assert not stage['dependencies']
    assert not stages['rank-w1-0-0']['gpu']


def test_readout_nested_exclusions_and_predictions_have_exact_dependencies(tmp_path):
    stages = module.stage_plan(manifest(tmp_path), '/cache')
    prediction = stages['readout-query-predict']
    assert len(prediction['dependencies']) == 15
    assert '--predict-only' in prediction['command']
    assert stages['readout-query-exclude-1-4']['dependencies'] == ['export-query']
    assert stages['readout-query-exclude-1-4']['command'][-3:] == ['--exclude', '1', '4']
    assert stages['rank-query_add-0-0']['dependencies'] == [f'readout-{a}-predict' for a in module.ARMS]


def test_child_manifest_changes_only_declared_operational_fields(tmp_path):
    out = tmp_path / 'new'
    out.mkdir()
    (out / 'run_transfer_followup.py').write_text('runner')
    parent_path, certificate_path = tmp_path / 'parent.json', tmp_path / 'certificate.json'
    parent_path.write_text('{}')
    certificate_path.write_text('{}')
    parent = manifest(tmp_path / 'old')
    child = module.child_manifest(parent, parent_path, certificate_path, out)
    for key in parent.keys() - {'out', 'status', 'inputs', 'evidence', 'deployment_cost_output'}:
        assert child[key] == parent[key]
    assert all(child['inputs'][key] == value for key, value in parent['inputs'].items())
    assert parent['out'] != child['out']
    assert parent['inputs'].keys() < child['inputs'].keys()


def test_completed_receipt_detects_payload_changes(tmp_path):
    (tmp_path / 'receipts').mkdir()
    payload = tmp_path / 'scores'
    payload.write_text('original')
    receipt = {'stage': 'export-v2', 'packet_sha256': 'packet', 'outputs': {str(payload): module.digest(payload)}}
    (tmp_path / 'receipts/export-v2.json').write_text(json.dumps(receipt))
    assert module.verify_receipt(tmp_path, 'export-v2', 'packet') == receipt
    payload.write_text('changed')
    with pytest.raises(ValueError, match='output changed'):
        module.verify_receipt(tmp_path, 'export-v2', 'packet')


def test_output_hashes_binds_worker_payloads_not_just_marker(tmp_path):
    payload = tmp_path / 'dens.npy'
    payload.write_bytes(b'density')
    marker = tmp_path / 'complete.json'
    marker.write_text(json.dumps({'outputs': {'dens.npy': module.digest(payload)}}))
    stage = {'name': 'export-control', 'outputs': [str(marker)]}
    assert str(payload) in module.output_hashes(stage)
    payload.write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='worker payload'):
        module.output_hashes(stage)


def certificate_fixture(tmp_path, monkeypatch):
    parent = manifest(tmp_path / 'old')
    parent_path = tmp_path / 'parent.json'
    parent_path.write_text(json.dumps(parent))
    cache = tmp_path / 'cache'
    cache.mkdir()
    (cache / 'transfer_cache.json').write_text('{}')
    verifier = tmp_path / 'verify_export_envelope.py'
    verifier.write_text('frozen certifier')
    monkeypatch.setattr(module, 'CERTIFIER_SHA256', module.digest(verifier))
    certificate = {'status': 'passed_engineering_only', 'correctness_passed': True,
                   'engineering_passed': True, 'complete_three_arm_scope': True,
                   'manifest_sha256': module.digest(parent_path), 'input_bindings': parent['inputs'],
                   'source_hashes': parent['source_hashes'], 'neural_source_hashes': parent['fcp_source_hashes'],
                   'runtime': parent['runtime_versions'], 'cache_metadata_sha256': module.digest(cache / 'transfer_cache.json'),
                   'policy': {'version': 'fcp-export-envelope-v2'},
                   'bound_files': {str(verifier): module.digest(verifier)},
                   'arms': {arm: {'checkpoint': parent['inputs'][arm + '_checkpoint'],
                                  'all_semantics_passed': True, 'fresh_engineering_passed': True} for arm in module.ARMS}}
    certificate_path = tmp_path / 'certificate.json'
    certificate_path.write_text(json.dumps(certificate))
    return parent, parent_path, certificate, certificate_path, cache


def test_certificate_exact_parent_runtime_and_cache_required(tmp_path, monkeypatch):
    parent, parent_path, certificate, path, cache = certificate_fixture(tmp_path, monkeypatch)
    assert module.verify_certificate(parent, parent_path, path, cache) == certificate
    certificate['runtime'] = {'torch': 'different'}
    path.write_text(json.dumps(certificate))
    with pytest.raises(ValueError, match='exact parent'):
        module.verify_certificate(parent, parent_path, path, cache)


def test_subset_or_failed_certificate_never_authorizes_followup(tmp_path, monkeypatch):
    parent, parent_path, certificate, path, cache = certificate_fixture(tmp_path, monkeypatch)
    certificate['complete_three_arm_scope'] = False
    path.write_text(json.dumps(certificate))
    with pytest.raises(ValueError, match='complete successful'):
        module.verify_certificate(parent, parent_path, path, cache)


def test_changed_reviewed_certifier_rejected(tmp_path, monkeypatch):
    parent, parent_path, certificate, path, cache = certificate_fixture(tmp_path, monkeypatch)
    verifier = Path(next(iter(certificate['bound_files'])))
    verifier.write_text('different code')
    with pytest.raises(ValueError, match='dependency changed'):
        module.verify_certificate(parent, parent_path, path, cache)


def test_atomic_publication_interruption_never_exposes_partial_target(tmp_path, monkeypatch):
    path = tmp_path / 'receipt.json'
    def interrupt_link(source, target):
        assert json.loads(Path(source).read_text()) == {'complete': 'payload'}
        raise InterruptedError('before publication')
    monkeypatch.setattr(module.os, 'link', interrupt_link)
    with pytest.raises(InterruptedError):
        module.write_new(path, {'complete': 'payload'})
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_atomic_publication_preserves_existing_target_and_cleans_own_temp(tmp_path):
    path = tmp_path / 'receipt.json'
    module.write_new(path, {'original': True})
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        module.write_new(path, {'different': True})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_interruption_after_link_keeps_complete_json_and_is_recoverable(tmp_path, monkeypatch):
    path = tmp_path / 'receipt.json'
    original_fsync = module.os.fsync
    calls = 0
    def interrupt_directory_sync(fd):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise InterruptedError('after complete publication')
        return original_fsync(fd)
    monkeypatch.setattr(module.os, 'fsync', interrupt_directory_sync)
    with pytest.raises(InterruptedError):
        module.write_new(path, {'complete': True})
    assert json.loads(path.read_text()) == {'complete': True}
    assert list(tmp_path.iterdir()) == [path]


def test_initial_report_recovery_binds_exact_rank_receipts_and_source(tmp_path):
    parent = manifest(tmp_path)
    parent['source_hashes']['executor/transfer_report.py'] = 'frozen-report-source'
    (tmp_path / 'manifest.json').write_text(json.dumps(parent))
    receipts = tmp_path / 'receipts'
    receipts.mkdir()
    for system in module.INITIAL_SYSTEMS:
        for outer in range(5):
            (receipts / f'rank-{system}-0-{outer}.json').write_text(f'{system}:{outer}')
    report = {'packet_sha256': 'packet', 'manifest_sha256': module.digest(tmp_path / 'manifest.json'),
              'systems': list(module.INITIAL_SYSTEMS), 'jitter_index': 0,
              'rank_receipts': module.initial_report_bindings(tmp_path),
              'weighting_source': 'frozen-report-source', 'metrics': {'w1/headline': .5}}
    module.write_new(tmp_path / 'initial_report.json', report)
    assert module.verify_initial_report(tmp_path, parent, 'packet', report) == report
    corrupt = {**report, 'metrics': {'w1/headline': .9}}
    (tmp_path / 'initial_report.json').write_text(json.dumps(corrupt))
    with pytest.raises(ValueError, match='deterministic recomputation'):
        module.verify_initial_report(tmp_path, parent, 'packet', report)
    (tmp_path / 'initial_report.json').write_text(json.dumps(report))
    (receipts / 'rank-w1-0-0.json').write_text('changed input receipt')
    with pytest.raises(ValueError, match='provenance'):
        module.verify_initial_report(tmp_path, parent, 'packet', report)
