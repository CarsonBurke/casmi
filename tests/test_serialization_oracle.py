"""No neural imports: mathematical and ownership contracts for the future panel."""
import copy
import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


oracle = load('oracle_fixture', 'src/casmi/denovo/serialization_oracle.py')
helper = load('likelihood_fixture', 'src/casmi/denovo/likelihood_diagnostic.py')
VOCAB = {'tokens': ['pad', 'bos', 'eos', 'C', '(', ')', '[C]', '-', '='],
         'pad': 0, 'bos': 1, 'eos': 2,
         'atoms': [[0], [0], [0], [1], [0], [0], [1], [0], [0]]}


def query():
    identities = []
    for index, key in enumerate(('truth', 'wrong')):
        spellings = [key + str(i) for i in range(4)]
        # This pure token contract does not pretend to prove graph syntax/equivalence:
        # graph/formula binding is replayed by the separate source preparer.
        tokens = [[1, 3, 2], [1, 6, 2], [1, 4, 3, 5, 2], [1, 7, 3, 2]] if index == 0 else [
            [1, 8, 3, 2], [1, 4, 6, 5, 2], [1, 7, 6, 2], [1, 8, 6, 2]]
        sequences = [{'spelling': s, 'sequence_id': 'target' if index == i == 0 else f'identity-{index}-spelling-{i}',
                      'sequence': helper.sequence_contract(t, VOCAB, [1], max_len=8)}
                     for i, (s, t) in enumerate(zip(spellings, tokens, strict=True))]
        identities.append({'metric_key': key, 'role': 'truth' if index == 0 else 'wrong',
                           'canonical': spellings[0], 'spellings': spellings, 'sequences': sequences})
    return {'metric_key': 'truth', 'parent_identity_keys': ['truth', 'wrong'], 'heavy': [1], 'identities': identities}


def test_stable_logmeanexp_underflow_and_permutation():
    assert oracle.logmeanexp([-10000.] * 4) == -10000.
    values = [-3., -20., -2., -10000.]
    assert oracle.logmeanexp(values) == oracle.logmeanexp(list(reversed(values)))
    assert oracle.logmeanexp(values) == pytest.approx(math.log(sum(math.exp(v) for v in values) / 4))
    for invalid in ([], [float('nan')], [float('inf')], [True]):
        with pytest.raises(ValueError):
            oracle.logmeanexp(invalid)


def test_balanced_support_changes_both_truth_and_wrong_max():
    scores = [[-10., -1., -1., -1.], [-9., -20., -20., -20.], [-12., -.1, -.1, -.1]]
    cell = oracle.identity_cell(scores)
    assert cell['canonical_wrong_winner_indices'] == [1]
    assert cell['finite_wrong_winner_indices'] == [2]
    assert cell['serialization_margin_gain_nats'] == pytest.approx(
        cell['truth_serialization_shift_nats'] - cell['wrong_max_serialization_shift_nats'])
    assert cell['canonical_margin_nats'] == -1.
    assert cell['margin_nats'] < 0
    with pytest.raises(ValueError):
        oracle.identity_cell([[0.] * 4, [0.] * 3])


@pytest.mark.parametrize(('u', 'c', 'branch'), [(-10, -3, 'neither'), (-1, 2, 'C_only'),
    (2, -1, 'U_only'), (2, 3, 'both'), (1.9, 2, 'borderline'), (0, 0, 'borderline')])
def test_absolute_rescue_is_not_condition_sensitivity(u, c, branch):
    assert oracle.rescue_branch(u, c) == branch
    if u == -10:
        assert c - u >= 2 and branch == 'neither'


def test_flatten_fixed_truth_and_four_unique_token_sequences():
    q = query()
    flat = oracle._flatten(q, VOCAB, 8, helper)
    assert len(flat) == 8 and flat[0]['sequence_id'] == 'target'
    assert sum(s['role'] == 'truth' for s in flat) == 4
    assert len({s['sequence']['tokens_sha256'] for s in flat}) == 8


@pytest.mark.parametrize('mutation', ['truthdup', 'spellingdup', 'tokenalias', 'weight', 'origin', 'controls', 'parent'])
def test_duplicate_truth_alias_and_hidden_weights_rejected(mutation):
    q = query()
    if mutation == 'truthdup':
        q['identities'][1]['metric_key'] = 'truth'
    elif mutation == 'spellingdup':
        q['identities'][0]['spellings'][1] = q['identities'][0]['spellings'][0]
    elif mutation == 'tokenalias':
        q['identities'][1]['sequences'][0]['sequence'] = copy.deepcopy(q['identities'][0]['sequences'][0]['sequence'])
    elif mutation in ('weight', 'origin', 'controls'):
        q['identities'][0][mutation] = 1
    elif mutation == 'parent':
        q['parent_identity_keys'] = ['truth']
    with pytest.raises(ValueError):
        oracle._flatten(q, VOCAB, 8, helper)


def test_case_grid_binds_query_condition_and_empty_context_across_candidates():
    q = query()
    q.update(qid=0, formula='C', conditions={'U': {'sha256': 'u'}, 'C': {'sha256': 'c'}},
             contexts={'empty': {'sha256': 'empty'}})
    q['sequences'] = oracle._flatten(q, VOCAB, 8, helper)
    cases = oracle._cases([q])
    assert len(cases) == len({c['case_id'] for c in cases}) == 16
    for arm in ('U', 'C'):
        rows = [c for c in cases if c['arm'] == arm]
        assert len({c['condition_sha256'] for c in rows}) == 1
        assert {c['context'] for c in rows} == {'empty'}
        assert {c['metric_key'] for c in rows} == {'truth'}
    swapped = copy.deepcopy(cases[0])
    swapped['condition_sha256'] = 'c'
    assert oracle.digest({k: v for k, v in swapped.items() if k != 'case_id'}) != cases[0]['case_id']


def test_never_uses_conditional_success_weights_or_complete_identity_mass_claim():
    assert 'not identity mass' in oracle.SCOPE
    assert oracle.PARITY.startswith('INDETERMINATE')
    equal = oracle.identity_cell([[-3.] * 4, [-4.] * 4])
    assert equal['margin_nats'] == equal['canonical_margin_nats'] == 1.


def condition_query():
    import hashlib
    import struct
    values = [0.25] * 512
    artifact = {'path': 'fixture/queries.npz', 'sha256': 'a' * 64}
    ref = {'array': 'molecule', 'artifact': artifact, 'row': 401, 'shape': [512], 'dtype': '<f4',
           'source': {**artifact, 'row_id': 401, 'metric_key': 'truth'},
           'value_bytes_sha256': hashlib.sha256(struct.pack('<512f', *values)).hexdigest()}
    return {'metric_key': 'truth', 'source_qid': 401,
            'conditions': {'C': {**ref, 'sha256': oracle.digest(ref), 'values': values}}}


def test_condition_witness_is_query_owned_and_vector_bytes_are_exact():
    oracle.validate_condition(condition_query(), 'C')


@pytest.mark.parametrize('mutation', ['candidate', 'row', 'vector', 'arm', 'shape', 'nonfinite'])
def test_resealed_candidate_vector_and_cross_query_witness_rejected(mutation):
    q = condition_query()
    condition = q['conditions']['C']
    if mutation == 'candidate':
        condition['source']['metric_key'] = 'wrong'
    elif mutation == 'row':
        condition['source']['row_id'] = 402
    elif mutation == 'vector':
        condition['values'][0] = .5
    elif mutation == 'arm':
        condition['array'] = 'C'
    elif mutation == 'shape':
        condition['shape'] = [256, 2]
    elif mutation == 'nonfinite':
        condition['values'][0] = float('nan')
    condition['sha256'] = oracle.digest({k: v for k, v in condition.items() if k not in ('sha256', 'values')})
    with pytest.raises(ValueError):
        oracle.validate_condition(q, 'C')


@pytest.fixture(scope='module')
def full_arithmetic_payload():
    """Exercise the actual1888-case draft grid with fabricated arithmetic, no model."""
    import json
    path = ROOT / 'data/tmp/serialization_oracle_readiness_20261017_draft1/request.json'
    if not path.exists():
        pytest.skip('optional immutable actual source packet not present')
    request = json.loads(path.read_text())
    oracle.validate_request(request, helper)
    sequences = {(q['qid'], s['sequence_id']): s['sequence'] for q in request['queries'] for s in q['sequences']}
    rows = []
    for case in request['cases']:
        sequence = sequences[case['qid'], case['sequence_id']]
        values = [-1. if active else None for active in sequence['score_mask']]
        rows.append({**case, 'token_log_probabilities': values})
    receipt = {'status': 'complete', 'request_sha256': request['request_sha256'],
               'checkpoint_sha256': request['sources']['model']['checkpoint']['sha256'],
               'runtime_sources_sha256': request['sources']['model']['runtime_sources_sha256'],
               'environment': request['environment'], 'queued_job_id': 999999,
               'executor_sources': {'consumer': request['sources']['consumer'],
                                    'contract': request['sources']['oracle_contract'],
                                    'numerical_consumer': request['sources']['numerical_consumer'],
                                    'likelihood_helper': request['sources']['likelihood_helper']},
               'numerical_admission': oracle.PARITY, 'scoring_implementation': 'factorized_teacher_forced',
               'precision': 'native CUDA BF16; constrained FP32 log_softmax',
               'compilation': {'fullgraph': True, 'dynamic': True, 'backend': 'inductor', 'mode': 'default'},
               'fallback': 'forbidden', 'scores_sha256': oracle.digest(rows)}
    payload = {'request_sha256': request['request_sha256'], 'normalization': helper.NORMALIZATION,
               'scoring_api': helper.SCORING_API, 'status': 'complete_teacher_forced_scores',
               'scores': rows, 'execution_receipt_sha256': oracle.digest(receipt)}
    return request, payload, receipt


def test_complete_actual_grid_synthetic_arithmetic_is_admitted_only_with_bound_receipt(full_arithmetic_payload):
    request, payload, receipt = full_arithmetic_payload
    assert len(oracle.validate_payload(request, payload, receipt, helper)) == 1888
    output = oracle.readout(request, payload, receipt, helper)
    assert output['summary']['all24']['n'] == 24
    assert output['summary']['all7_misses']['n'] == 7
    assert output['numerical_parity'] == oracle.PARITY
    assert output['summary']['np_misses5']['n'] == 5
    assert output['summary']['pub_misses2']['n'] == 2
    deltas = [r['C_minus_U_margin_nats'] for r in output['queries']]
    assert output['summary']['all24']['range_C_minus_U_margin_nats'] == [min(deltas), max(deltas)]
    for row in output['queries']:
        for cell in row['cells'].values():
            assert cell['distance_to_zero_nats'] == cell['margin_nats']
            assert cell['distance_to_robust_threshold_nats'] == cell['margin_nats'] - 2.


@pytest.mark.parametrize('mutation', ['old_job', 'consumer', 'contract', 'numerical_consumer', 'likelihood_helper',
    'extra_source', 'numerical_admission', 'scoring_implementation', 'precision', 'compilation', 'fallback',
    'duplicate', 'missing', 'extra', 'crossarm', 'relative'])
def test_resealed_executor_receipt_and_grid_mutations_rejected(full_arithmetic_payload, mutation):
    request, original_payload, original_receipt = full_arithmetic_payload
    payload, receipt = copy.deepcopy(original_payload), copy.deepcopy(original_receipt)
    if mutation == 'old_job':
        receipt['queued_job_id'] = 13934
    elif mutation in ('consumer', 'contract', 'numerical_consumer', 'likelihood_helper'):
        receipt['executor_sources'][mutation] = {'path': 'forged.py', 'sha256': 'b' * 64}
    elif mutation == 'extra_source':
        receipt['executor_sources']['extra'] = {'path': 'forged.py', 'sha256': 'b' * 64}
    elif mutation == 'compilation':
        receipt['compilation']['fullgraph'] = False
    elif mutation in ('numerical_admission', 'scoring_implementation', 'precision', 'fallback'):
        receipt[mutation] = 'invented'
    elif mutation == 'duplicate':
        payload['scores'][1] = copy.deepcopy(payload['scores'][0])
    elif mutation == 'missing':
        payload['scores'].pop()
    elif mutation == 'extra':
        payload['scores'].append(copy.deepcopy(payload['scores'][0]))
    elif mutation == 'crossarm':
        payload['scores'][0]['condition_sha256'] = 'b' * 64
    elif mutation == 'relative':
        payload['scores'][0]['context'] = 'common'
    receipt['scores_sha256'] = oracle.digest(payload['scores'])
    payload['execution_receipt_sha256'] = oracle.digest(receipt)
    with pytest.raises(ValueError):
        oracle.validate_payload(request, payload, receipt, helper)


@pytest.mark.parametrize('field', ['weight', 'positive_controls', 'origins', 'controls'])
def test_resealed_query_weights_and_selected_controls_rejected(full_arithmetic_payload, field):
    request = copy.deepcopy(full_arithmetic_payload[0])
    request['queries'][0][field] = 1
    request['request_sha256'] = oracle.digest({k: v for k, v in request.items() if k != 'request_sha256'})
    with pytest.raises(ValueError, match='unsupported query'):
        oracle.validate_request(request, helper)
