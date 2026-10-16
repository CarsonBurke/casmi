import json
import subprocess
import sys

import polars as pl
import pytest

from casmi.action_evidence.rival_selection import (
    TrainingView,
    digest,
    prepare,
    select,
    verify_training_view_binding,
)


def population():
    queries = [{'query_id': 'train:1', 'split': 'train', 'truth_key': 'T', 'spectra': [7, 7]},
               {'query_id': 'eval:2', 'split': 'evaluation', 'truth_key': 'E', 'spectra': [8]}]
    candidates = [{'query_id': 'train:1', 'metric_key': key, 'smiles': smiles, 'origin': origin}
        for key, smiles, origin in [('T', 'CC', 'supervised_training_positive'),
                                    ('R1', 'CN', 'hard'), ('R2', 'CO', 'hard'), ('R2', 'OC', 'hard')]]
    candidates.append({'query_id': 'eval:2', 'metric_key': 'E', 'smiles': 'NN', 'origin': 'retrieved'})
    indices = {s: i for i, s in enumerate(sorted({c['smiles'] for c in candidates}))}
    predictions = []
    for row in candidates:
        spectra = next(q['spectra'] for q in queries if q['query_id'] == row['query_id'])
        for i, s in enumerate(spectra):
            predictions.append({**row, 'acquisition_index': i, 'spectrum_position': s,
                'molecule_index': indices[row['smiles']], 'spec_ll': {'CC': 2., 'CN': 1., 'CO': 4., 'OC': 99., 'NN': 0.}[row['smiles']],
                'supported': True})
    return queries, candidates, predictions


def test_score_hard_uses_first_exact_metric_alias_and_never_changes_evaluation():
    q, c, p = population()
    rows, diagnostics, expansion, stats = select(q, c, p, 2)
    assert [r['metric_key'] for r in rows] == ['T', 'R2', 'R1']
    assert rows[1]['smiles'] == 'CO'  # Later alias99 cannot silently replace first spelling4.
    assert stats['ready'] and stats['reorder_only'] and not expansion
    assert diagnostics[0]['rivals_ranked_ahead_of_truth'] == 1
    assert all(r['query_id'] == 'train:1' for r in rows)
    assert q[0]['spectra'] == [7, 7]  # Occurrence ownership is not deduplicated.


def test_expansion_shortage_is_preserved_but_not_ready():
    q, c, p = population()
    rows, _, expansion, stats = select(q, c, p, 31)
    assert len(rows) == 3 and not stats['ready']
    assert expansion[0]['additional_distinct_rivals_needed'] == 29
    assert stats['reorder_only']


def test_canonical_owner_truth_alias_never_becomes_a_rival():
    q, c, p = population()
    alias = {'query_id': 'train:1', 'metric_key': 'T', 'smiles': 'truth-alias', 'origin': 'hard'}
    c.append(alias)
    for i, spec in enumerate(q[0]['spectra']):
        p.append({**alias, 'acquisition_index': i, 'spectrum_position': spec,
                  'spec_ll': 99., 'supported': True})
    rows, diagnostics, _, stats = select(q, c, p, 2)
    assert stats['ready'] and diagnostics[0]['available_distinct_rivals'] == 2
    assert rows[0]['smiles'] == 'CC' and rows[0]['origin'] == 'supervised_training_positive'
    assert [r['metric_key'] for r in rows].count('T') == 1


def test_missing_or_cross_owned_scalar_coverage_rejected():
    q, c, p = population()
    with pytest.raises(ValueError, match='coverage'):
        select(q, c, p[:-1], 2)
    p[0]['acquisition_index'] = 20
    with pytest.raises(ValueError, match='coverage'):
        select(q, c, p, 2)


def test_eval_truth_alias_and_unsupported_rows_are_not_silently_filtered():
    q, c, p = population()
    q[1]['truth_key'] = 'R1'
    with pytest.raises(ValueError, match='evaluation truth'):
        select(q, c, p, 2)
    q[1]['truth_key'] = 'E'
    for row in p:
        if row['smiles'] == 'CN':
            row.update(spec_ll=None, supported=False)
    rows, diagnostics, _, stats = select(q, c, p, 1)
    assert [r['metric_key'] for r in rows] == ['T', 'R2', 'R1']
    assert not stats['ready'] and diagnostics[0]['unsupported_metric_keys'] == ['R1']


def fixture(tmp_path):
    q, c, p = population()
    packet, baseline = tmp_path / 'packet', tmp_path / 'baseline'
    packet.mkdir()
    baseline.mkdir()
    pl.DataFrame(q).write_parquet(packet / 'queries.parquet')
    pl.DataFrame(c).write_parquet(packet / 'candidates.parquet')
    pl.DataFrame({'smiles': sorted({r['smiles'] for r in c})}).write_parquet(packet / 'molecules.parquet')
    (packet / 'manifest.json').write_text(json.dumps({'negative_count': 2,
        'outputs': {p.name: digest(p) for p in packet.glob('*.parquet')}}))
    pl.DataFrame(p).write_parquet(baseline / 'per_acquisition.parquet')
    (baseline / 'complete.json').write_text(json.dumps({'schema': 'action-full-fragment-baseline-v1',
        'packet_sha256': digest(packet / 'manifest.json'), 'checkpoint_sha256': 'a' * 64,
        'fragment_scope': 'all raw MolStore fragments; no action 128-fragment cap',
        'outputs': {'per_acquisition.parquet': digest(baseline / 'per_acquisition.parquet')}}))
    return packet, baseline


def test_real_view_load_verify_immutable_binding_and_incomplete_refusal(tmp_path):
    packet, baseline = fixture(tmp_path)
    out = tmp_path / 'view'
    result = prepare(packet, baseline, out, 2)
    assert result['training_execution_authorized'] is False
    assert result['model_execution_authorized'] is False
    source = out / 'source/rival_selection.py'
    assert source.exists()
    assert digest(source) == result['producer_snapshot']['sha256']
    assert result['producer_snapshot']['executing_original_path'] not in result['sources']
    assert result['sources'][str(source)] == digest(source)
    view = TrainingView.load(out, packet, baseline)
    assert result['ready'] and view.ready
    assert list(view.groups) == ['train:1']
    assert view.groups['train:1'][0]['origin'] == 'supervised_training_positive'
    binding = view.binding
    binding['policy'] = 'changed copy'
    assert view.binding['policy'] == 'score-hard'
    view.verify()
    verify_training_view_binding(view.binding)
    incomplete = tmp_path / 'request31'
    assert not prepare(packet, baseline, incomplete, 31)['ready']
    with pytest.raises(ValueError, match='incomplete'):
        TrainingView.load(incomplete, packet, baseline)
    with (out / 'training_candidates.parquet').open('ab') as stream:
        stream.write(b'mutation')
    with pytest.raises(ValueError, match='source/output changed'):
        verify_training_view_binding(view.binding)


def test_retained_producer_mutation_invalidates_ready_view(tmp_path):
    packet, baseline = fixture(tmp_path)
    out = tmp_path / 'view'
    prepare(packet, baseline, out, 2)
    view = TrainingView.load(out, packet, baseline)
    source = out / 'source/rival_selection.py'
    source.write_text('# changed retained source')
    with pytest.raises(ValueError, match='source/output changed'):
        view.verify()


def test_loader_recomputes_policy_even_if_output_and_manifest_are_rebound(tmp_path):
    packet, baseline = fixture(tmp_path)
    out = tmp_path / 'view'
    prepare(packet, baseline, out, 2)
    path = out / 'training_candidates.parquet'
    pl.read_parquet(path).reverse().write_parquet(path)
    manifest = json.loads((out / 'manifest.json').read_text())
    manifest['outputs'][path.name] = digest(path)
    (out / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='declared frozen selection policy'):
        TrainingView.load(out, packet, baseline)


def test_existing_budget_is_explicit_and_cannot_weaken_expansion(tmp_path):
    packet, baseline = fixture(tmp_path)
    with pytest.raises(ValueError, match='original declared rival cap'):
        prepare(packet, baseline, tmp_path / 'bad31', 31, require_full_count=False)
    assert prepare(packet, baseline, tmp_path / 'original', 2, 'original', False)['ready']


def test_import_does_not_import_torch_or_neural_modules():
    command = [sys.executable, '-c', 'import sys; import casmi.action_evidence.rival_selection; '
               'assert "torch" not in sys.modules; assert "casmi.forward.model" not in sys.modules']
    subprocess.run(command, check=True, capture_output=True)
