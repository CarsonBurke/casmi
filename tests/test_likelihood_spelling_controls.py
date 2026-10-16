"""Saved-string provenance and sibling preservation; no neural execution."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from casmi.denovo import likelihood_diagnostic as diagnostic

SCRIPT = Path(__file__).parents[1] / 'scripts/v13/prepare_likelihood_spelling_controls.py'
SPEC = importlib.util.spec_from_file_location('spelling_preparer', SCRIPT)
preparer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preparer)
VOCAB = {'tokens': ['<pad>', '<bos>', '<eos>', 'C', '(', ')'], 'pad': 0, 'bos': 1, 'eos': 2,
         'atoms': [[0], [0], [0], [1], [0], [0]]}


def query(qid=0):
    target = diagnostic.sequence_contract([1, 3, 2], VOCAB, [1], max_len=8)
    rival = diagnostic.sequence_contract([1, 4, 3, 5, 2], VOCAB, [1], max_len=8)
    return {'qid': qid, 'source_qid': qid + 100, 'metric_key': f'T{qid}', 'pool': 'np' if qid < 12 else 'pub',
        'formula': 'CH4', 'heavy': [1], 'edit_truth_present': True, 'previously_unreached': False,
        'sequences': [{'role': 'target', 'sequence_id': 'target', 'metric_key': f'T{qid}', 'spelling': 'C',
                       'sequence': target, 'origins': []},
                      {'role': 'rival', 'sequence_id': 'rival-0', 'metric_key': f'R{qid}', 'spelling': '(C)',
                       'sequence': rival, 'origins': []}],
        'conditions': {a: {'sha256': diagnostic.digest([qid, a])} for a in ('U', 'A', 'F')},
        'contexts': {c: {'sha256': diagnostic.digest([qid, c])} for c in ('common', 'empty')}}


def row(key='T0', score=-2., method='sample', ordinal=0):
    return {'tokens': [1, 4, 4, 3, 5, 5, 2, 2], 'smiles': '((C))', 'status': 'valid',
        'metric_key': key, 'log_probability': score, 'method': method, 'ordinal': ordinal,
        'source': {'artifact': {'path': 'raw.parquet', 'sha256': 'a' * 64}, 'method': method, 'ordinal': ordinal}}


def test_positive_controls_use_observed_truth_prefixes_and_compact_exact_origins():
    raw = {a: [row(), row(score=-1., ordinal=1)] for a in ('U', 'A', 'F')}
    raw['U'].append(row(key='wrong', score=-.1))
    controls = preparer.observed_controls(query(), raw, VOCAB, 8, diagnostic)
    assert len(controls) == 1 and controls[0]['role'] == 'positive_control'
    assert controls[0]['sequence']['tokens'] == [1, 4, 4, 3, 5, 5, 2]
    assert len(controls[0]['origins']) == 3
    assert all(o['observed_occurrences'] == 2 and o['ordinal'] == 1 for o in controls[0]['origins'])
    canonical = row()
    canonical.update(tokens=[1, 3, 2, 0, 0, 0, 0, 0], smiles='C')
    assert not preparer.observed_controls(query(), {a: [canonical] for a in ('U', 'A', 'F')}, VOCAB, 8, diagnostic)


def test_audit_cannot_rebind_another_identity_or_invent_a_positive_string():
    q = query()
    controls = preparer.observed_controls(q, {a: [row()] for a in ('U', 'A', 'F')}, VOCAB, 8, diagnostic)
    audit = {**{k: q[k] for k in ('qid', 'source_qid', 'metric_key', 'pool')},
        'observed_truth_positive_control_union': [{'tokens': controls[0]['sequence']['tokens'], 'spelling': '((C))'}],
        'additional_truth_spellings_beyond_frozen_canonical': 1}
    preparer.compare_audit(q, controls, audit, diagnostic)
    with pytest.raises(ValueError, match='identity'):
        preparer.compare_audit(q, controls, {**audit, 'metric_key': 'another'}, diagnostic)
    changed = copy.deepcopy(audit)
    changed['observed_truth_positive_control_union'][0]['spelling'] = 'invented'
    with pytest.raises(ValueError, match='union'):
        preparer.compare_audit(q, controls, changed, diagnostic)


def test_same_token_prefix_cannot_be_assigned_a_different_spelling():
    bad = row()
    bad['smiles'] = 'C'
    with pytest.raises(ValueError, match='exact token prefix'):
        preparer.observed_controls(query(), {a: [bad] for a in ('U', 'A', 'F')}, VOCAB, 8, diagnostic)


def test_conflicting_source_attestations_cannot_silently_replace_each_other():
    assert preparer.merge_bindings({'raw': 'same'}, {'raw': 'same', 'audit': 'other'}) == {'raw': 'same', 'audit': 'other'}
    with pytest.raises(ValueError, match='conflicting source'):
        preparer.merge_bindings({'raw': 'original'}, {'raw': 'replacement'})


def test_publication_preserves_concurrent_destination(tmp_path):
    staging, out = tmp_path / 'staging', tmp_path / 'other-owner'
    staging.mkdir()
    out.mkdir()
    with pytest.raises(FileExistsError):
        preparer.publish_directory(staging, out)
    assert out.exists() and not list(out.iterdir()) and staging.exists()


def test_real_prepare_preserves_parent_and_freezes_source_bytes(tmp_path):
    root = tmp_path
    experiment = root / 'experiment'
    experiment.mkdir()
    (experiment / 'protocol.json').write_text('{}\n')
    (experiment / 'complete.json').write_text('{}\n')
    original = root / 'canonical'
    original.mkdir()
    contract_path = root / 'contract.py'
    contract_path.write_bytes(Path(diagnostic.__file__).read_bytes())
    producer_path = original / 'original_producer.py'
    producer_path.write_text('# immutable original producer\n')
    fresh = {}
    audit_rows = []
    queries = [query(i) for i in range(24)]
    for q in queries:
        for arm in ('U', 'A', 'F'):
            path = experiment / 'shards' / f"{q['qid']:06d}" / arm / 'raw.parquet'
            path.parent.mkdir(parents=True)
            raw = row(key=q['metric_key'])
            raw.pop('source')
            pl.DataFrame([raw]).write_parquet(path)
            fresh[path.relative_to(root).as_posix()] = preparer.file_sha(path)
        audit_rows.append({**{k: q[k] for k in ('qid', 'source_qid', 'metric_key', 'pool')},
            'observed_truth_positive_control_union': [{'tokens': [1, 4, 4, 3, 5, 5, 2], 'spelling': '((C))'}],
            'additional_truth_spellings_beyond_frozen_canonical': 1})
    sources = {'model': {'checkpoint': {'sha256': 'a' * 64}, 'runtime_sources_sha256': 'b' * 64},
        'parent_protocol': preparer.binding(experiment / 'protocol.json', root),
        'parent_complete': preparer.binding(experiment / 'complete.json', root), 'freshly_verified': fresh,
        'preparation': {'prepare_likelihood_diagnostic.py': preparer.binding(producer_path, root),
                        'likelihood_diagnostic.py': preparer.binding(contract_path, root)}}
    parent = diagnostic.build_request(queries, sources, VOCAB, max_len=8,
        parent_protocol_sha256='parent', environment={'synthetic': True})
    request_path = original / 'request.json'
    request_path.write_text(json.dumps(parent))
    parent_bytes = request_path.read_bytes()
    audit_path = root / 'audit/audit.json'
    audit_path.parent.mkdir()
    audit = {'schema': 'saved-truth-spelling-audit-v1', 'model_calls': 0, 'request_sha256': parent['request_sha256'],
        'sources': {**fresh, request_path.relative_to(root).as_posix(): preparer.file_sha(request_path)},
        'queries': audit_rows, 'summary': {'additional_observed_truth_spellings': 24}}
    audit_path.write_text(json.dumps(audit))
    args = SimpleNamespace(source_root=root, request=request_path, audit=audit_path, out=root / 'sibling', contract=contract_path)
    receipt = preparer.prepare(args)
    sibling = preparer.read(args.out / 'request.json')
    assert sibling['schema'] == 2 and receipt['model_calls'] == 0
    assert sibling['future_model_execution_authorized'] is False
    assert sibling['coverage']['scored_sequences_required'] == 432
    assert request_path.read_bytes() == parent_bytes
    assert {c['case_id'] for c in parent['cases']} <= {c['case_id'] for c in sibling['cases']}
    retained = sibling['sources']['preparation']['likelihood_diagnostic.py']
    assert (root / retained['path']).read_bytes() == contract_path.read_bytes()
    with pytest.raises(ValueError, match='fresh external'):
        preparer.prepare(args)
