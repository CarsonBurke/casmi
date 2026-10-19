"""CPU contracts and mocked full-grid composition for the fresh D-only diagnostic."""
import argparse
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / 'scripts/v13/condition_specificity_panel.py'
ROOT = SCRIPT.parents[2]
spec = importlib.util.spec_from_file_location('specificity_panel', SCRIPT)
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


@pytest.fixture(scope='module')
def context():
    path = ROOT / panel.PARENT
    if not path.exists():
        pytest.skip('preserved local frozen parent unavailable')
    parent = panel.read(path)
    runtime = ROOT / parent['sources']['model']['runtime_root']
    sources = {name: panel.binding(ROOT, path) for name, path in {
        'parent': ROOT / panel.PARENT, 'bundle': ROOT / panel.BUNDLE, 'oracle': ROOT / panel.ORACLE,
        'inverse': ROOT / panel.INVERSE, 'preparer': runtime / 'src/casmi/denovo/prepare.py',
        'consumer': SCRIPT}.items()}
    oracle = panel.load(ROOT, sources['oracle'], '_test_oracle')
    numerical, helper, contract = oracle.dependencies(ROOT, parent['sources'])
    request = panel.derive(parent, sources, panel.truth_graphs(ROOT, parent))
    return parent, request, numerical, helper, contract


def test_decoy_selection_is_lexical_and_independent_of_order_or_scores(context):
    parent, request, *_ = context
    for query, decoy in zip(parent['queries'], request['decoys'], strict=True):
        assert decoy['metric_key'] == min(i['metric_key'] for i in query['identities'] if i['role'] == 'wrong')
    changed = copy.deepcopy(parent)
    for query in changed['queries']:
        query['identities'][1:] = reversed(query['identities'][1:])
        query['invented_scores'] = [1e9, -1e9]
    assert panel.select_decoys(changed) == request['decoys']


@pytest.mark.parametrize('mutation', ['duplicate', 'wrong_formula', 'wrong_graph', 'truth_key'])
def test_decoy_graph_and_identity_substitution_rejected(context, mutation):
    parent = copy.deepcopy(context[0])
    query = parent['queries'][0]
    decoy = min(query['identities'][1:], key=lambda identity: identity['metric_key'])
    if mutation == 'duplicate':
        query['identities'].append(copy.deepcopy(decoy))
    elif mutation == 'wrong_formula':
        query['formula'] = 'CH4'
    elif mutation == 'wrong_graph':
        decoy['canonical'] = 'C'
    else:
        decoy['metric_key'] = query['metric_key']
    with pytest.raises(ValueError):
        panel.select_decoys(parent)


def test_full_D_grid_reuses_exact_parent_strings_and_one_condition_per_query(context):
    parent, request, numerical, *_ = context
    assert request['coverage'] == {'queries': 24, 'cases': 944, 'active_predictions': 49462}
    assert len(numerical.plan_memory_batches(request, 64)) == 1
    assert len(numerical.plan_batches(request, 64)) == 15
    for old, query in zip(parent['queries'], request['queries'], strict=True):
        assert old['sequences'] == query['sequences']
        assert set(query['conditions']) == {'D'}
        cases = [case for case in request['cases'] if case['qid'] == query['qid']]
        assert {case['condition_sha256'] for case in cases} == {query['conditions']['D']['sha256']}
        assert all(case['arm'] == 'D' for case in cases)
    assert 'values' not in request['queries'][0]['conditions']['D']


def vectors_for(parent):
    c = [q['conditions']['C']['values'] for q in parent['queries']]
    return np.asarray(c + c, dtype=np.float32)


def test_vector_regeneration_admission_and_diagnostics(context):
    parent, request, *_ = context
    vectors = vectors_for(parent)
    rows = panel.vector_diagnostics(request, parent, vectors)
    assert len(rows) == 24
    assert all(row['regenerated_C_cos_original'] >= .99999 for row in rows)
    assert all(row['regenerated_C_maxabs'] == 0 for row in rows)
    for bad in (vectors[:-1], vectors * 2, np.full((48, 512), np.nan)):
        with pytest.raises(ValueError):
            panel.vector_diagnostics(request, parent, bad)
    vectors[24:] = np.roll(vectors[24:], 1, axis=0)
    with pytest.raises(ValueError, match='cosine below0.9999'):
        panel.vector_diagnostics(request, parent, vectors)


def mock_scores(context):
    parent, request, _, helper, _ = context
    lengths = {(q['qid'], s['sequence_id']): s['sequence']['active_predictions']
               for q in request['queries'] for s in q['sequences']}
    scores = [{**case, 'token_log_probabilities': [-1.] * lengths[case['qid'], case['sequence_id']] +
               [None] * (161 - lengths[case['qid'], case['sequence_id']])} for case in request['cases']]
    receipt = {'status': 'complete', 'request_sha256': request['request_sha256'],
        'parent_bundle_sha256': request['sources']['bundle']['sha256'], 'executor_sources': request['sources'],
        'scores_sha256': panel.digest(scores), 'precision': 'native CUDA BF16; constrained FP32 log_softmax',
        'compilation': panel.OPTIONS, 'scoring_implementation': 'factorized_teacher_forced', 'fallback': 'forbidden',
        'checkpoint_sha256': parent['sources']['model']['checkpoint']['sha256'],
        'runtime_sources_sha256': parent['sources']['model']['runtime_sources_sha256'],
        'inverse_checkpoint_sha256': request['sources']['inverse']['sha256'], 'unique_memories': 24,
        'environment': parent['environment'], 'queued_job_id': 999999, 'vectors': panel.vector_diagnostics(request, parent, vectors_for(parent))}
    assert len(panel.validate_scores(request, scores, receipt, helper, parent)) == 944
    return scores, receipt


@pytest.mark.parametrize('mutation', ['missing_case', 'wrong_condition', 'wrong_vector_recipe', 'wrong_vector_qid', 'old_job', 'parent_bundle', 'inverse_checkpoint', 'executor', 'duplicate', 'environment'])
def test_score_receipt_and_vector_grid_bindings(context, mutation):
    parent, request, _, helper, _ = context
    scores, receipt = mock_scores(context)
    if mutation == 'missing_case':
        scores.pop()
    elif mutation == 'wrong_condition':
        scores[0]['condition_sha256'] = 'wrong'
    elif mutation == 'wrong_vector_recipe':
        receipt['vectors'][0]['D_recipe_sha256'] = 'wrong'
    elif mutation == 'wrong_vector_qid':
        receipt['vectors'][0]['qid'] = -1
    elif mutation == 'old_job':
        receipt['queued_job_id'] = 14081
    elif mutation == 'parent_bundle':
        receipt['parent_bundle_sha256'] = 'wrong'
    elif mutation == 'inverse_checkpoint':
        receipt['inverse_checkpoint_sha256'] = 'wrong'
    elif mutation == 'executor':
        receipt['executor_sources'] = {}
    elif mutation == 'environment':
        receipt['environment'] = {}
    else:
        scores[-1] = scores[0]
    receipt['scores_sha256'] = panel.digest(scores)
    with pytest.raises(ValueError):
        panel.validate_scores(request, scores, receipt, helper, parent)


def test_readout_reconstructs_original_C_U_and_decomposes_pair(context):
    parent, request, _, helper, contract = context
    scores, receipt = mock_scores(context)
    original = panel.read(ROOT / panel.BUNDLE)
    result = panel.readout(request, parent, original, scores, receipt, helper, contract)
    assert len(result['queries']) == 24
    assert result['summary']['misses7']['n'] == 7
    for row, prior in zip(result['queries'], original['readout']['queries'], strict=True):
        assert row['cells']['U']['margin_nats'] == prior['cells']['U']['margin_nats']
        assert row['cells']['C']['margin_nats'] == prior['cells']['C']['margin_nats']
        assert row['directional_contrast_nats'] == pytest.approx(
            row['C_minus_D_truth_support_nats'] + row['D_minus_C_selected_decoy_support_nats'])
        assert row['C_minus_D_truth_margin_nats'] == pytest.approx(
            row['C_minus_D_truth_support_nats'] - row['C_minus_D_wrong_max_support_nats'])
    forged = copy.deepcopy(original)
    forged['payload']['scores'][0]['token_log_probabilities'][0] -= 1
    with pytest.raises(ValueError):
        panel.readout(request, parent, forged, scores, receipt, helper, contract)


def test_mock_factorized_full_grid_composition(context):
    _, request, numerical, *_ = context
    queries = {q['qid']: q for q in request['queries']}
    def prepare(cases):
        lengths = [next(s['sequence']['active_predictions'] for s in queries[c['qid']]['sequences'] if s['sequence_id'] == c['sequence_id']) for c in cases]
        class Inputs:
            def numel(self):
                return len(cases) * max(lengths)
        return Inputs(), None, lengths, {'heavy': None}
    def score(_logits, _inputs, _targets, _heavy, lengths):
        return [{'token_log_probabilities': [-1.] * n} for n in lengths]
    scores, timings = numerical.score_batches(request, numerical.plan_batches(request, 64), prepare,
                                             lambda *args: None, score)
    assert len(scores) == 944 and len(timings) == 15
    assert {s['case_id'] for s in scores} == {c['case_id'] for c in request['cases']}


@pytest.mark.parametrize('job', [None, -1, 0, 13934, 14081])
def test_no_reused_or_absent_authority_before_neural_imports(tmp_path, job):
    authority = tmp_path / 'authority.json'
    authority.write_text(json.dumps({'scope': panel.SCHEMA, 'authorized': True,
        'request_file_sha256': 'request', 'consumer_sha256': panel.sha(SCRIPT), 'job_id': job,
        'total_wall_cap_seconds': 240, 'external_group_guard_seconds': 230, 'kill_grace_seconds': 5,
        'max_attempts': 1, 'max_parallel_runs': 1, 'priority': 0, 'external_group_guard_admitted': True}))
    code = f"""
import runpy,types,sys
m=runpy.run_path({str(SCRIPT)!r},run_name='fixture')
a=types.SimpleNamespace(execution_authorized=True,authorization_file={str(authority)!r},queued_job_id={job!r},request_sha256='request')
try: m['execute'](a)
except ValueError: print([n for n in ('torch','tensorflow','jax') if n in sys.modules])
else: raise AssertionError('unauthorized model route admitted')
"""
    result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '[]'


def test_cpu_preflight_source_reconstruction_and_resealing(tmp_path, context):
    _, request, *_ = context
    request_path = tmp_path / 'request.json'
    panel.write(request_path, request)
    args = [sys.executable, '-B', str(SCRIPT), 'preflight', '--source-root', str(ROOT),
            '--request', str(request_path), '--request-sha256', panel.sha(request_path)]
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['decoder_batches'] == 15
    request = copy.deepcopy(request)
    request['queries'][0]['conditions']['D']['recipe']['selection']['canonical'] = 'C'
    request['request_sha256'] = panel.digest({k: v for k, v in request.items() if k != 'request_sha256'})
    request_path.write_text(json.dumps(request))
    args[-1] = panel.sha(request_path)
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'source-bound full D reconstruction' in result.stderr


def test_request_metadata_does_not_authorize_execution():
    with pytest.raises(ValueError, match='separate explicit'):
        panel.authorize(argparse.Namespace(execution_authorized=False, authorization_file=None, queued_job_id=999999))


def test_actual_assemble_batch_uses_one_generated_D_for_all_rivals(context):
    parent, request, numerical, *_ = context
    rows = panel.vector_diagnostics(request, parent, vectors_for(parent))
    queries = copy.deepcopy({q['qid']: q for q in request['queries']})
    for q, vector in zip(queries.values(), rows, strict=True):
        q['conditions']['D']['values'] = vector['D_values']
    class MockTorch:
        float32 = np.float32
        @staticmethod
        def tensor(values, dtype=None, device=None):
            return np.array(values, dtype=dtype)
    class Vocab:
        pad = request['vocabulary']['pad']
    cases = [c for c in request['cases'] if c['qid'] == request['queries'][0]['qid']]
    inputs, targets, lengths, condition = numerical.assemble_batch(
        MockTorch, cases, queries, Vocab(), 'cuda', lambda formula: (1, 123.))
    assert len(inputs) == len(cases) == len(targets) == len(lengths)
    assert np.array_equal(condition['embedding'], np.repeat(
        np.asarray(rows[0]['D_values'], dtype=np.float32)[None], len(cases), axis=0))
    assert set(condition) == {'embedding', 'heavy', 'hydrogen', 'mass'}


def test_primary_joint_rejects_decoy_only_gain_and_disjoint_threshold_groups():
    assert not panel.primary_joint(3., -1., 5.)
    assert panel.primary_joint(2., 0.1, 0.1)
    margins = [3., 3., 3., 3., 0., 0., 0.]
    truths = [-1., -1., -1., 1., 1., 1., 1.]
    decoys = [1.] * 7
    assert sum(m >= 2 for m in margins) == 4
    assert sum(t > 0 and d > 0 for t, d in zip(truths, decoys, strict=True)) == 4
    assert sum(panel.primary_joint(*v) for v in zip(margins, truths, decoys, strict=True)) == 1


def test_vector_maxabs_gate_independent_of_cosine(context):
    parent, request, *_ = context
    vectors = vectors_for(parent)
    vectors[24, 0] += 0.003
    vectors[24] /= np.linalg.norm(vectors[24])
    with pytest.raises(ValueError, match='maxabs above0.002'):
        panel.vector_diagnostics(request, parent, vectors)
