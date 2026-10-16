import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

spec = importlib.util.spec_from_file_location('action_exclusion_audit', Path(__file__).parents[1]
    / 'scripts/experiments/audit_action_exclusions.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def population():
    queries = pl.DataFrame({'query_id': ['train:1', 'eval:2'], 'split': ['train', 'evaluation'],
                            'truth_key': ['TRAIN', 'HELD']})
    candidates = pl.DataFrame({'query_id': ['train:1', 'train:1', 'eval:2'],
        'smiles': ['CC', 'CN', 'O'], 'metric_key': ['TRAIN', 'RIVAL', 'HELD'],
        'origin': ['supervised_training_positive', 'hard', 'retrieved_frozen_pool']})
    return queries, candidates


def test_changed_alias_overlap_is_failure_and_evaluation_truth_is_allowed():
    q, c = population()
    normalized = {'O': {'canonical_smiles': 'O', 'metric_key': 'HELD', 'formula': 'H2O'}}
    assert audit.assess(q, c, {'O': 'HELD'}, normalized, {'HELD'})['status'] == 'PASS'
    normalized['O']['metric_key'] = 'RIVAL'
    report = audit.assess(q, c, {'O': 'HELD'}, normalized, {'HELD'})
    assert report['status'] == 'FAIL'
    assert len(report['candidate_exclusion_overlaps']) == 1
    assert report['changed_key_rows'][0]['original_key'] == 'HELD'
    assert report['union_excluded_keys'] == 2


def test_null_normalization_and_missing_coverage_fail_closed():
    q, c = population()
    normalized = {'O': {'canonical_smiles': 'O', 'metric_key': None, 'formula': 'H2O'}}
    assert audit.assess(q, c, {'O': 'HELD'}, normalized, {'HELD'})['status'] == 'FAIL'
    with pytest.raises(ValueError, match='coverage'):
        audit.assess(q, c, {'O': 'HELD'}, {}, {'HELD'})


def test_positive_truth_mismatch_or_missing_positive_fails():
    q, c = population()
    n = {'O': {'canonical_smiles': 'O', 'metric_key': 'HELD', 'formula': 'H2O'}}
    c = c.with_columns(pl.when(pl.col('origin') == 'supervised_training_positive')
                       .then(pl.lit('WRONG')).otherwise(pl.col('metric_key')).alias('metric_key'))
    assert audit.assess(q, c, {'O': 'HELD'}, n, {'HELD'})['positive_truth_mismatches']
    c = c.filter(pl.col('origin') != 'supervised_training_positive')
    assert audit.assess(q, c, {'O': 'HELD'}, n, {'HELD'})['missing_supervised_positive_queries'] == ['train:1']


def test_unknown_training_rows_are_checked_rather_than_discarded():
    q, c = population()
    extra = c.filter(pl.col('origin') == 'hard').with_columns(
        pl.lit('train:missing').alias('query_id'), pl.lit('HELD').alias('metric_key'))
    n = {'O': {'canonical_smiles': 'O', 'metric_key': 'HELD', 'formula': 'H2O'}}
    report = audit.assess(q, pl.concat([c, extra]), {'O': 'HELD'}, n, {'HELD'})
    assert report['status'] == 'FAIL'
    assert report['unknown_training_candidate_queries'] == ['train:missing']
    assert len(report['candidate_exclusion_overlaps']) == 1


def fixture(tmp_path, monkeypatch, *, mutate=False):
    root = tmp_path / 'root'
    source = tmp_path / 'source'
    packet = root / 'population'
    packet.mkdir(parents=True)
    code = source / 'src/casmi/action_evidence'
    code.mkdir(parents=True)
    for path in (code / 'normalization.py', source / 'src/casmi/chem.py',
                 source / 'src/casmi/queries.py'):
        path.write_text('# frozen fixture\n')
    monkeypatch.setattr(audit.normalization, '__file__', str(code / 'normalization.py'))
    structures = pl.DataFrame({'mol_id': [1, 2, 3], 'smiles': ['CC', 'O', 'N'],
                                'key': ['TRAIN', 'HELD', 'VAL']})
    paths = [root / 'data/corpus/structures.parquet', root / 'data/corpus/spectra_store/meta.parquet',
             root / 'data/splits/queries.parquet', root / 'data/splits/train_excluded_mols.npy',
             root / 'data/splits/val_spectra.npy']
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    structures.write_parquet(paths[0])
    pl.DataFrame({'mol_id': [1, 3]}).write_parquet(paths[1])
    pl.DataFrame({'mol_id': [2], 'smiles': ['O'], 'key': ['HELD']}).write_parquet(paths[2])
    np.save(paths[3], np.array([], dtype=np.int64))
    np.save(paths[4], np.array([1]))  # position1 maps to mol3, not raw mol1
    q, c = population()
    q.write_parquet(packet / 'queries.parquet')
    c.write_parquet(packet / 'candidates.parquet')
    (packet / 'manifest.json').write_text(json.dumps({'excluded_metric_keys': ['HELD', 'VAL'],
        'sources': {str(p): audit.digest(p) for p in paths},
        'outputs': {name: audit.digest(packet / name) for name in ('queries.parquet', 'candidates.parquet')}}))
    monkeypatch.setattr(audit.normalization, 'load_corpus_keys', lambda *_: (
        {'CC': 'TRAIN', 'O': 'HELD', 'N': 'VAL'}, {}))

    def normalize(smiles, cache, workers, **kwargs):
        assert smiles == ['N', 'O']
        cache.mkdir()
        (cache / 'manifest.json').write_text('{}')
        (cache / 'records.sqlite').write_text('fixture')
        if mutate:
            paths[0].write_bytes(b'changed')
        return {s: {'canonical_smiles': s, 'metric_key': kwargs['audited_keys'][s], 'formula': 'ok'}
                for s in smiles}

    monkeypatch.setattr(audit.normalization, 'normalize_many', normalize)
    return root, source, packet, root / 'audit-cache', root / 'report.json'


def test_source_bound_report_and_positional_validation_exclusion(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch)
    report = audit.audit(*args)
    assert report['status'] == 'PASS'
    assert report['excluded_original_spellings'] == 2
    assert json.loads(args[-1].read_text()) == report
    assert str(args[3] / 'records.sqlite') in report['sources']
    with pytest.raises(ValueError, match='new report'):
        audit.audit(*args)


def test_changed_consumed_source_never_publishes_report(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch, mutate=True)
    with pytest.raises(ValueError, match='source changed before publication'):
        audit.audit(*args)
    assert not args[-1].exists()


def test_population_source_hash_mismatch_rejected(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch)
    (args[0] / 'data/splits/val_spectra.npy').write_bytes(b'changed')
    with pytest.raises(ValueError, match='population source differs'):
        audit.audit(*args)
    assert not args[-1].exists()


def test_cache_must_be_a_distinct_sibling_not_an_ancestor(tmp_path, monkeypatch):
    args = list(fixture(tmp_path, monkeypatch))
    args[3] = args[2].parent
    with pytest.raises(ValueError, match='separate sibling'):
        audit.audit(*args)
    assert not args[-1].exists()


def test_report_cannot_replace_future_cache_manifest(tmp_path, monkeypatch):
    args = list(fixture(tmp_path, monkeypatch))
    args[-1] = args[3] / 'manifest.json'
    with pytest.raises(ValueError, match='new report'):
        audit.audit(*args)
    assert not args[3].exists()
