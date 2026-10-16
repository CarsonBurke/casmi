import importlib.util
import json
from pathlib import Path

import polars as pl
import pytest

spec = importlib.util.spec_from_file_location('action_mechanism_task', Path(__file__).parents[1]
    / 'scripts/experiments/prepare_action_mechanism_task.py')
task = importlib.util.module_from_spec(spec)
spec.loader.exec_module(task)


def frames():
    queries, candidates = [], []
    for i in range(12):
        qid = f'train:{i}'
        queries.append({'query_id': qid, 'split': 'train', 'truth_key': f'T{i}',
            'cell': 'corpus', 'spectra': [i % 2], 'formula': 'C10H20O'})
        for j in range(2):
            candidates.append({'query_id': qid, 'smiles': f'molecule-{i}-{j}',
                'metric_key': f'T{i}' if j == 0 else f'R{i}',
                'origin': 'supervised_training_positive' if j == 0 else 'hard'})
    for cell in ('np/C2', 'pub/C2'):
        for i in range(4):
            qid = f'eval:{cell}:{i}'
            queries.append({'query_id': qid, 'split': 'evaluation', 'truth_key': f'E{cell}{i}',
                'cell': cell, 'spectra': [0], 'formula': 'C10H20O'})
            candidates.append({'query_id': qid, 'smiles': f'candidate-{cell}-{i}',
                'metric_key': f'R{cell}{i}', 'origin': 'retrieved_frozen_pool'})
    return pl.DataFrame(queries), pl.DataFrame(candidates)


def test_selection_invariant_to_input_order_and_retains_dev_test_roles():
    q, c = frames()
    a, report = task.select(q, c, ['lib-a', 'lib-b'], 4, 2)
    b, _ = task.select(q.reverse(), c.reverse(), ['lib-a', 'lib-b'], 4, 2)
    assert a.equals(b)
    assert a.filter(pl.col('split') == 'train').height == 4
    assert sorted(a.filter(pl.col('split') == 'evaluation')['evaluation_role']) == ['dev', 'dev', 'test', 'test']
    assert len(report['training_strata_selected']) == 2


def test_heldout_selection_never_conditions_on_truth_or_candidate_presence():
    q, c = frames()
    selected, _ = task.select(q, c, ['lib-a', 'lib-b'], 4, 2)
    q = q.with_columns(pl.when(pl.col('split') == 'evaluation').then(pl.lit('CHANGED'))
                       .otherwise(pl.col('truth_key')).alias('truth_key'))
    c = c.filter(pl.col('query_id').str.starts_with('train:'))
    changed, _ = task.select(q, c, ['lib-a', 'lib-b'], 4, 2)
    assert selected['query_id'].to_list() == changed['query_id'].to_list()
    assert selected['evaluation_role'].to_list() == changed['evaluation_role'].to_list()


def test_fixed_population_fails_instead_of_silent_reduction():
    q, c = frames()
    with pytest.raises(ValueError, match='insufficient eligible'):
        task.select(q, c, ['a', 'b'], 20, 2)
    with pytest.raises(ValueError, match='insufficient heldout'):
        task.select(q, c, ['a', 'b'], 4, 6)


def test_training_acquisition_cap_is_frozen_and_omissions_preserved():
    q, c = frames()
    q = q.with_columns(pl.lit([0, 1, 2, 3, 4, 5], dtype=pl.List(pl.Int64)).alias('spectra'))
    a, _ = task.select(q, c, ['a'] * 6, 4, 2)
    b, _ = task.select(q.reverse(), c.reverse(), ['a'] * 6, 4, 2)
    assert a.equals(b)
    for row in a.iter_rows(named=True):
        assert row['parent_spectra'] == list(range(6))
        if row['split'] == 'train':
            assert len(row['spectra']) == 4
            assert len(row['omitted_spectra']) == 2
            assert set(row['spectra']) | set(row['omitted_spectra']) == set(range(6))
            assert not (set(row['spectra']) & set(row['omitted_spectra']))
        else:
            assert row['spectra'] == list(range(6))
            assert row['omitted_spectra'] == []


def test_immutable_packet_retains_exact_parent_support_and_provenance(tmp_path):
    q, c = frames()
    parent = tmp_path / 'parent'
    parent.mkdir()
    meta = tmp_path / 'meta.parquet'
    pl.DataFrame({'lib': ['a', 'b']}).write_parquet(meta)
    q.write_parquet(parent / 'queries.parquet')
    c.write_parquet(parent / 'candidates.parquet')
    c.select('smiles').unique().write_parquet(parent / 'molecules.parquet')
    before = {p.name: task.sha256(p) for p in parent.glob('*.parquet')}
    manifest = {'outputs': before, 'sources': {str(meta): task.sha256(meta)},
                'excluded_metric_keys': ['HELD'], 'train_queries': 12, 'evaluation_queries': 8}
    (parent / 'manifest.json').write_text(json.dumps(manifest))
    parent_hash = task.sha256(parent / 'manifest.json')
    out = tmp_path / 'task'
    report = task.prepare(parent, meta, out, 4, 2)
    selected = pl.read_parquet(out / 'queries.parquet')
    support = pl.read_parquet(out / 'candidates.parquet')
    expected = c.join(selected.select('query_id'), on='query_id', how='semi')
    assert support.equals(expected)
    assert report['cache_coverage_used_for_selection'] is False
    assert report['evaluation_truth_inserted'] is False
    assert report['excluded_metric_keys'] == ['HELD']
    assert report['parent_manifest_sha256'] == parent_hash
    assert task.sha256(parent / 'manifest.json') == parent_hash
    assert {p.name: task.sha256(p) for p in parent.glob('*.parquet')} == before
    for name, expected_hash in report['outputs'].items():
        assert task.sha256(out / name) == expected_hash
    with pytest.raises(ValueError, match='new sibling'):
        task.prepare(parent, meta, out, 4, 2)


def test_changed_parent_payload_rejected_before_task_publication(tmp_path):
    parent = tmp_path / 'parent'
    parent.mkdir()
    meta = tmp_path / 'meta.parquet'
    pl.DataFrame({'lib': ['a']}).write_parquet(meta)
    payload = parent / 'queries.parquet'
    payload.write_bytes(b'changed')
    (parent / 'manifest.json').write_text(json.dumps({'outputs': {'queries.parquet': 'wrong'},
        'sources': {str(meta): task.sha256(meta)}}))
    with pytest.raises(ValueError, match='parent payload differs'):
        task.prepare(parent, meta, tmp_path / 'task', 4, 2)
    assert not (tmp_path / 'task').exists()
