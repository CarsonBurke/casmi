"""Tiny actual CPU chemistry fixtures; no model, scheduler or large normalization."""
import importlib.util
import json
import sqlite3
from pathlib import Path

import polars as pl
import pytest

spec = importlib.util.spec_from_file_location('rival_normalization', Path(__file__).parents[1]
    / 'scripts/experiments/normalize_rival_requests.py')
normalizer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(normalizer)


def fixture(tmp_path):
    parent, source = tmp_path / 'requests', tmp_path / 'old-cache'
    parent.mkdir()
    source.mkdir()
    db = source / 'records.sqlite'
    with sqlite3.connect(db) as con:
        con.execute('CREATE TABLE preserved (value TEXT)')
        con.execute("INSERT INTO preserved VALUES ('do not modify')")
    requests = pl.DataFrame({'selected_row_id': [1, 2, 3, 4], 'query_id': ['train:1', 'train:2', 'train:3', 'train:4'],
                            'original_smiles': ['OCC', 'CCO', 'CCCO', 'OCC'],
                            'request': ['CPU_NORMALIZATION_IN_NEW_CACHE_ONLY'] * 4})
    path = parent / 'normalization_requests.parquet'
    requests.write_parquet(path)
    manifest = {'schema': 'action-rival-expansion-input-v1', 'status': 'NONREADY_REQUEST_PACKET', 'trainable': False,
                'normalization': {'database': str(db)},
                'outputs': {path.name: {'sha256': normalizer.digest(path), 'semantic_sha256': normalizer._semantic(requests),
                                        'columns': requests.columns, 'rows': requests.height}}}
    manifest_path = parent / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest))
    return dict(manifest_path=manifest_path, requests_path=path, cache=tmp_path / 'new-cache',
                out=tmp_path / 'receipt', workers=1), db


def test_actual_normalization_preserves_spellings_requests_sources_and_old_database(tmp_path):
    args, db = fixture(tmp_path)
    before = db.read_bytes()
    result = normalizer.prepare(**args)
    assert result['status'] == 'NORMALIZED_REQUESTS_NONTRAINABLE'
    assert result['trainable'] is False and result['partial'] is False and result['pricing_only'] is False
    assert result['normalized_unique'] == 3 and result['normalized_rows'] == 4
    unique = pl.read_parquet(args['out'] / 'normalized_unique.parquet')
    rows = pl.read_parquet(args['out'] / 'normalized_request_rows.parquet')
    assert rows['selected_row_id'].to_list() == [1, 2, 3, 4]
    assert rows['original_smiles'].to_list() == ['OCC', 'CCO', 'CCCO', 'OCC']
    by_original = {r['original_smiles']: r for r in unique.iter_rows(named=True)}
    assert by_original['OCC']['normalized_canonical_smiles'] == by_original['CCO']['normalized_canonical_smiles']
    assert by_original['OCC']['normalized_metric_key'] == by_original['CCO']['normalized_metric_key']
    assert not rows['trainable'].any()
    assert set(rows['allowed_source_status']) == {'UNVERIFIED_ALLOWED_DB_FLAGS'}
    assert db.read_bytes() == before
    cache_manifest = json.loads((args['cache'] / 'manifest.json').read_text())
    assert cache_manifest['binding']['audited_keys_sha256'] == normalizer.normalization._json_hash({})
    for item in result['retained_implementation_sources']:
        assert Path(item['retained_path']).is_relative_to(args['out'])
        assert normalizer.digest(Path(item['retained_path'])) == item['sha256']
        assert cache_manifest['binding']['sources'][item['retained_path']] == item['sha256']
    with pytest.raises(FileExistsError, match='new or empty'):
        normalizer.prepare(**args)
    assert db.read_bytes() == before


def test_pricing_limit_is_deterministic_partial_and_never_trainable(tmp_path):
    args, _ = fixture(tmp_path)
    result = normalizer.prepare(**args, pricing_limit=1)
    assert result['status'] == 'PRICING_ONLY_NONTRAINABLE'
    assert result['pricing_only'] and result['partial'] and not result['trainable']
    assert result['normalized_unique'] == 1 and result['requested_unique'] == 3
    assert result['normalized_rows'] < result['requested_rows']
    assert result['timing_seconds']['normalization_including_worker_startup'] > 0


@pytest.mark.parametrize('target', ['old-cache', 'receipt-nonempty', 'output-under-input', 'same-cache-output'])
def test_cache_and_output_guards_preserve_originals(tmp_path, target):
    args, db = fixture(tmp_path)
    before = db.read_bytes()
    if target == 'old-cache':
        args['cache'] = db.parent
    elif target == 'receipt-nonempty':
        args['out'].mkdir()
        (args['out'] / 'preserved').write_text('keep')
    elif target == 'output-under-input':
        args['out'] = args['manifest_path'].parent / 'new-output'
    else:
        args['cache'] = args['out']
    with pytest.raises((ValueError, FileExistsError), match='readonly|new or empty|separate'):
        normalizer.prepare(**args)
    assert db.read_bytes() == before


def test_changed_request_bytes_reject_before_execution(tmp_path, monkeypatch):
    args, _ = fixture(tmp_path)
    with args['requests_path'].open('ab') as stream:
        stream.write(b'changed')
    monkeypatch.setattr(normalizer.normalization, 'normalize_many', lambda *a, **k: pytest.fail('must not normalize'))
    with pytest.raises(ValueError, match='request bytes changed'):
        normalizer.prepare(**args)
    assert not args['out'].exists()


def test_changed_input_during_tiny_normalization_prevents_completion(tmp_path, monkeypatch):
    args, db = fixture(tmp_path)
    before = db.read_bytes()
    actual = normalizer.normalization.normalize_many

    def mutate(*a, **kwargs):
        result = actual(*a, **kwargs)
        with args['requests_path'].open('ab') as stream:
            stream.write(b'changed')
        return result

    monkeypatch.setattr(normalizer.normalization, 'normalize_many', mutate)
    with pytest.raises(ValueError, match='changed during normalization'):
        normalizer.prepare(**args)
    assert not (args['out'] / 'manifest.json').exists()
    recovery = json.loads((args['out'] / 'api-recovery.json').read_text())
    assert recovery['arguments']['cache_dir'] == str(args['cache'])
    assert recovery['arguments']['smiles'] == ['CCCO', 'CCO', 'OCC']
    assert Path(recovery['arguments']['cache_dir']).exists()
    assert db.read_bytes() == before



@pytest.mark.parametrize(('column', 'values'), [
    ('request', [None, 'CPU_NORMALIZATION_IN_NEW_CACHE_ONLY', 'CPU_NORMALIZATION_IN_NEW_CACHE_ONLY', 'CPU_NORMALIZATION_IN_NEW_CACHE_ONLY']),
    ('selected_row_id', [None, 2, 3, 4]), ('selected_row_id', [-1, 2, 3, 4]),
    ('selected_row_id', ['1', '2', '3', '4']), ('selected_row_id', [1, 1, 3, 4]),
    ('query_id', [None, 'train:2', 'train:3', 'train:4']),
    ('query_id', ['', 'train:2', 'train:3', 'train:4']),
    ('query_id', ['eval:1', 'train:2', 'train:3', 'train:4']),
    ('query_id', [1, 2, 3, 4]),
])
def test_malformed_request_identity_or_role_rejects_before_destinations(tmp_path, monkeypatch, column, values):
    args, _ = fixture(tmp_path)
    path = args['requests_path']
    changed = pl.read_parquet(path).with_columns(pl.Series(column, values))
    changed.write_parquet(path)
    manifest = json.loads(args['manifest_path'].read_text())
    manifest['outputs'][path.name].update(sha256=normalizer.digest(path), semantic_sha256=normalizer._semantic(changed))
    args['manifest_path'].write_text(json.dumps(manifest))
    monkeypatch.setattr(normalizer.normalization, 'normalize_many', lambda *a, **k: pytest.fail('must not normalize'))
    with pytest.raises(ValueError, match='row IDs|query IDs|dependency role'):
        normalizer.prepare(**args)
    assert not args['cache'].exists() and not args['out'].exists()
