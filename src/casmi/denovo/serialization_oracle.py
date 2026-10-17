"""Pure contracts for an unexecuted, privileged-condition serialization diagnostic.

This module imports no model or package code. A hash-bound tensor-free likelihood
helper is an explicit dependency. Four spellings are a balanced finite panel,
never an estimator of complete identity probability.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import struct

SCHEMA = 'serialization-oracle-v1'
ARMS = ('U', 'C')
PARITY = 'INDETERMINATE: full-forward/factorized/cached equivalence unproven'
SCOPE = ('Privileged query-truth C is a mechanistic diagnostic, unavailable at inference; '
         'equal-four-spelling logmeanexp is finite-panel string support, not identity mass or MRR')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def logmeanexp(values):
    if not values or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError('finite nonempty log likelihoods required')
    maximum = max(values)
    return maximum + math.log(math.fsum(math.exp(v - maximum) for v in values) / len(values))


def _source(source):
    if (not isinstance(source, dict) or not isinstance(source.get('path'), str) or not source['path']
            or not isinstance(source.get('sha256'), str) or len(source['sha256']) != 64):
        raise ValueError('exact source path and SHA256 required')


def _flatten(query, vocabulary, max_len, helper):
    identities = query['identities']
    keys = [i['metric_key'] for i in identities]
    if (len(keys) < 2 or len(set(keys)) != len(keys) or keys != query['parent_identity_keys']
            or sum(i['role'] == 'truth' for i in identities) != 1
            or identities[0]['role'] != 'truth' or keys[0] != query['metric_key']
            or any(i['role'] != 'wrong' for i in identities[1:])):
        raise ValueError('exact parent identity panel with one truth and unique wrong identities required')
    flat = []
    for index, identity in enumerate(identities):
        if not isinstance(identity['metric_key'], str) or not identity['metric_key']:
            raise ValueError('nonempty identity metric key required')
        if set(identity) != {'metric_key', 'role', 'canonical', 'spellings', 'sequences'}:
            raise ValueError('identity weights/origins/selected controls forbidden')
        spellings = identity['spellings']
        sequences = identity['sequences']
        if (len(spellings) != 4 or len(set(spellings)) != 4 or len(sequences) != 4
                or not all(isinstance(s, str) and s for s in spellings)
                or spellings[0] != identity['canonical']):
            raise ValueError('four unique spellings including canonical first required per identity')
        for number, (spelling, sequence) in enumerate(zip(spellings, sequences, strict=True)):
            sequence_id = 'target' if index == number == 0 else f'identity-{index}-spelling-{number}'
            if (set(sequence) != {'spelling', 'sequence_id', 'sequence'} or sequence['spelling'] != spelling
                    or sequence['sequence_id'] != sequence_id
                    or sequence['sequence'] != helper.sequence_contract(sequence['sequence']['tokens'], vocabulary,
                                                                        query['heavy'], max_len=max_len)):
                raise ValueError('exact spelling/sequence/shifted formula schedule required')
            flat.append({**sequence, 'metric_key': identity['metric_key'], 'identity_key': identity['metric_key'],
                         'role': identity['role'], 'spelling_index': number})
    if len({tuple(s['sequence']['tokens']) for s in flat}) != len(flat):
        raise ValueError('unique token sequences across identities/spellings required')
    return flat


def _cases(queries):
    cases = []
    for query in queries:
        for arm in ARMS:
            for sequence in query['sequences']:
                case = {'qid': query['qid'], 'metric_key': query['metric_key'], 'formula': query['formula'],
                        'arm': arm, 'context': 'empty', 'sequence_id': sequence['sequence_id'],
                        'tokens_sha256': sequence['sequence']['tokens_sha256'],
                        'condition_sha256': query['conditions'][arm]['sha256'],
                        'context_sha256': query['contexts']['empty']['sha256']}
                cases.append({**case, 'case_id': digest(case)})
    return cases


def _coverage(queries):
    return {'queries': len(queries), 'identities': sum(len(q['identities']) for q in queries),
            'spellings': sum(len(q['sequences']) for q in queries),
            'cases': sum(len(q['sequences']) for q in queries) * 2,
            'active_predictions': sum(s['sequence']['active_predictions'] for q in queries for s in q['sequences']) * 2,
            'previously_unreached': sum(q['previously_unreached'] for q in queries)}


def build_request(queries, sources, vocabulary, environment, helper, max_len=162):
    queries = json.loads(json.dumps(queries))
    for query in queries:
        flat = _flatten(query, vocabulary, max_len, helper)
        if 'sequences' in query and query['sequences'] != flat:
            raise ValueError('supplied flat sequence panel differs')
        query['sequences'] = flat
    request = {'schema': SCHEMA, 'status': 'ready_unscored_model_required',
               'future_model_execution_authorized': False, 'sources': sources, 'environment': environment,
               'vocabulary': vocabulary, 'max_len': max_len, 'normalization': helper.NORMALIZATION,
               'scoring_api': helper.SCORING_API, 'numerical_parity': PARITY, 'scope': SCOPE,
               'queries': queries, 'cases': _cases(queries), 'coverage': _coverage(queries)}
    request['request_sha256'] = digest(request)
    validate_request(request, helper)
    return request


def validate_condition(query, arm):
    """Validate query-owned vector bytes, with external witness versus array-row ownership."""
    condition = query['conditions'][arm]
    values = condition['values']
    reference = {k: v for k, v in condition.items() if k not in ('values', 'sha256')}
    if (condition['sha256'] != digest(reference) or condition['array'] != ('U' if arm == 'U' else 'molecule')
            or condition['shape'] != [512] or condition['dtype'] != '<f4'
            or len(values) != 512 or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
            or condition['value_bytes_sha256'] != hashlib.sha256(struct.pack('<512f', *values)).hexdigest()):
        raise ValueError('source-bound finite512-vector bytes required')
    _source(condition['artifact'])
    _source(condition['source'])
    if (condition['source']['metric_key'] != query['metric_key']
            or condition['source']['row_id'] != query['source_qid']):
        raise ValueError('query-owned condition witness required, never candidate C')


def validate_request(request, helper):
    if digest({k: v for k, v in request.items() if k != 'request_sha256'}) != request['request_sha256']:
        raise ValueError('frozen request changed')
    if (request['schema'] != SCHEMA or request['status'] != 'ready_unscored_model_required'
            or request['future_model_execution_authorized'] is not False or request['numerical_parity'] != PARITY
            or request['normalization'] != helper.NORMALIZATION or request['scoring_api'] != helper.SCORING_API
            or request['scope'] != SCOPE):
        raise ValueError('unauthorized or altered protocol')
    _source(request['sources']['parent_request'])
    queries = request['queries']
    if (len(queries) != 24 or len({q['qid'] for q in queries}) != 24
            or len({q['metric_key'] for q in queries}) != 24):
        raise ValueError('full fixed24-query panel required')
    for query in queries:
        if set(query) != {'qid', 'source_qid', 'metric_key', 'formula', 'heavy', 'pool',
                          'previously_unreached', 'previously_generated', 'contexts', 'conditions',
                          'parent_identity_keys', 'identities', 'sequences'}:
            raise ValueError('unsupported query weights/origins/controls forbidden')
        if (query['pool'] not in ('np', 'pub') or type(query['previously_unreached']) is not bool
                or type(query['previously_generated']) is not bool or set(query['conditions']) != set(ARMS)
                or set(query['contexts']) != {'empty'}):
            raise ValueError('fixed query groups and U/C empty-only conditions required')
        context = query['contexts']['empty']
        if (context['sha256'] != digest(context['payload']) or
                any(context['payload'].get(k) is not None for k in
                    ('relative_tokens', 'relative_heavy', 'relative_scores', 'relative_embeddings'))):
            raise ValueError('empty relative context required')
        for arm in ARMS:
            validate_condition(query, arm)
        if query['sequences'] != _flatten(query, request['vocabulary'], request['max_len'], helper):
            raise ValueError('flat identity/spelling panel differs')
    if request['cases'] != _cases(queries) or request['coverage'] != _coverage(queries):
        raise ValueError('complete grid/counts differ')
    expected = {'queries': 24, 'identities': 236, 'spellings': 944, 'cases': 1888,
                'active_predictions': 98924, 'previously_unreached': 7}
    if request['coverage'] != expected:
        raise ValueError('exact frozen1888-score/98924-prediction coverage required')


def validate_payload(request, payload, execution_receipt, helper):
    validate_request(request, helper)
    expected = {'request_sha256': request['request_sha256'], 'normalization': helper.NORMALIZATION,
                'scoring_api': helper.SCORING_API, 'status': 'complete_teacher_forced_scores'}
    if any(payload.get(k) != v for k, v in expected.items()):
        raise ValueError('bound complete score payload required')
    model = request['sources']['model']
    if (execution_receipt.get('status') != 'complete'
            or execution_receipt.get('request_sha256') != request['request_sha256']
            or execution_receipt.get('checkpoint_sha256') != model['checkpoint']['sha256']
            or execution_receipt.get('runtime_sources_sha256') != model['runtime_sources_sha256']
            or execution_receipt.get('environment') != request['environment']
            or not execution_receipt.get('executor_sources')
            or type(execution_receipt.get('queued_job_id')) is not int or execution_receipt['queued_job_id'] <= 0
            or payload.get('execution_receipt_sha256') != digest(execution_receipt)):
        raise ValueError('source-bound complete execution receipt required; no new authority granted')
    expected_sources = {'consumer': request['sources']['consumer'],
                        'contract': request['sources']['oracle_contract'],
                        'numerical_consumer': request['sources']['numerical_consumer'],
                        'likelihood_helper': request['sources']['likelihood_helper']}
    if (execution_receipt['executor_sources'] != expected_sources
            or execution_receipt.get('numerical_admission') != PARITY
            or execution_receipt.get('scoring_implementation') != 'factorized_teacher_forced'
            or execution_receipt.get('precision') != 'native CUDA BF16; constrained FP32 log_softmax'
            or execution_receipt.get('compilation') != {'fullgraph': True, 'dynamic': True,
                                                        'backend': 'inductor', 'mode': 'default'}
            or execution_receipt.get('fallback') != 'forbidden'
            or execution_receipt['queued_job_id'] == 13934):
        raise ValueError('exact executor/numerical admission required; old13934 authority consumed')
    for source in execution_receipt['executor_sources'].values():
        _source(source)
    rows = payload.get('scores')
    if (not isinstance(rows, list) or len(rows) != len(request['cases'])
            or len({r.get('case_id') for r in rows}) != len(rows)
            or execution_receipt.get('scores_sha256') != digest(rows)):
        raise ValueError('complete unique score grid bound to receipt required')
    by_id = {r['case_id']: r for r in rows}
    sequences = {(q['qid'], s['sequence_id']): s for q in request['queries'] for s in q['sequences']}
    result = {}
    for case in request['cases']:
        row = by_id.get(case['case_id'])
        if row is None or any(row.get(k) != v for k, v in case.items()):
            raise ValueError('query/identity/condition/context score binding differs')
        sequence = sequences[case['qid'], case['sequence_id']]['sequence']
        result[case['case_id']] = helper.selected_log_probability(sequence, row.get('token_log_probabilities', []))
    return result


def identity_cell(identity_scores):
    """Equal-K support and canonical margin; candidates enter once each."""
    if (len(identity_scores) < 2 or any(len(scores) != 4 for scores in identity_scores)):
        raise ValueError('one truth and wrong identities with equal four spellings required')
    supports = [logmeanexp(scores) for scores in identity_scores]
    canonical = identity_scores[0][0] - max(scores[0] for scores in identity_scores[1:])
    margin = supports[0] - max(supports[1:])
    return {'margin_nats': margin, 'canonical_margin_nats': canonical,
            'serialization_margin_gain_nats': margin - canonical,
            'truth_logmeanexp_nats': supports[0], 'max_wrong_logmeanexp_nats': max(supports[1:]),
            'truth_canonical_nats': identity_scores[0][0],
            'max_wrong_canonical_nats': max(scores[0] for scores in identity_scores[1:]),
            'truth_serialization_shift_nats': supports[0] - identity_scores[0][0],
            'wrong_max_serialization_shift_nats': max(supports[1:]) - max(scores[0] for scores in identity_scores[1:]),
            'canonical_wrong_winner_indices': [i for i in range(1, len(identity_scores)) if identity_scores[i][0] == max(s[0] for s in identity_scores[1:])],
            'finite_wrong_winner_indices': [i for i in range(1, len(supports)) if supports[i] == max(supports[1:])]}


def rescue_branch(u_margin, c_margin, threshold=2.):
    """Absolute robust support differs from sensitivity to a privileged input."""
    if u_margin >= threshold and c_margin >= threshold:
        return 'both'
    if c_margin >= threshold and u_margin < 0:
        return 'C_only'
    if u_margin >= threshold and c_margin < 0:
        return 'U_only'
    if u_margin < 0 and c_margin < 0:
        return 'neither'
    return 'borderline'


def readout(request, payload, execution_receipt, helper):
    results = validate_payload(request, payload, execution_receipt, helper)
    by_cell = {(c['qid'], c['arm'], c['sequence_id']): results[c['case_id']]['sum_log_probability']
               for c in request['cases']}
    rows = []
    for query in request['queries']:
        cells = {arm: identity_cell([[by_cell[query['qid'], arm, s['sequence_id']] for s in identity['sequences']]
                                    for identity in query['identities']]) for arm in ARMS}
        for arm in ARMS:
            for field in ('canonical_wrong_winner', 'finite_wrong_winner'):
                cells[arm][field + '_keys'] = [query['identities'][i]['metric_key'] for i in cells[arm][field + '_indices']]
            cells[arm]['wrong_winner_changed'] = cells[arm]['canonical_wrong_winner_keys'] != cells[arm]['finite_wrong_winner_keys']
        for arm in ARMS:
            cells[arm]['distance_to_zero_nats'] = cells[arm]['margin_nats']
            cells[arm]['distance_to_robust_threshold_nats'] = cells[arm]['margin_nats'] - 2.
        u, c = (cells[a]['margin_nats'] for a in ARMS)
        rows.append({k: query[k] for k in ('qid', 'metric_key', 'pool', 'previously_unreached', 'previously_generated')} |
                    {'cells': cells, 'C_minus_U_margin_nats': c - u, 'robust_rescue_branch': rescue_branch(u, c),
                     'positive_margin_branch': rescue_branch(u, c, threshold=0.),
                     'privileged_condition_sensitivity_ge2': c - u >= 2.,
                     'both_serialization_rescue': all(cells[a]['canonical_margin_nats'] < 0 and cells[a]['margin_nats'] >= 2. for a in ARMS),
                     'C_minus_U_truth_support_nats': cells['C']['truth_logmeanexp_nats'] - cells['U']['truth_logmeanexp_nats'],
                     'C_minus_U_wrong_max_support_nats': cells['C']['max_wrong_logmeanexp_nats'] - cells['U']['max_wrong_logmeanexp_nats']})
    groups = {'all24': rows, 'all7_misses': [r for r in rows if r['previously_unreached']],
              'np': [r for r in rows if r['pool'] == 'np'], 'pub': [r for r in rows if r['pool'] == 'pub'],
              'np_misses5': [r for r in rows if r['pool'] == 'np' and r['previously_unreached']],
              'pub_misses2': [r for r in rows if r['pool'] == 'pub' and r['previously_unreached']],
              'previously_generated4_descriptive_only': [r for r in rows if r['previously_generated']]}
    summary = {}
    for name, group in groups.items():
        deltas = [r['C_minus_U_margin_nats'] for r in group]
        summary[name] = {'n': len(group),
                         'median_C_minus_U_margin_nats': statistics.median(deltas) if deltas else None,
                         'range_C_minus_U_margin_nats': [min(deltas), max(deltas)] if deltas else None,
                         'privileged_condition_sensitivity_ge2_count': sum(r['privileged_condition_sensitivity_ge2'] for r in group),
                         'both_serialization_rescue_count': sum(r['both_serialization_rescue'] for r in group),
                         'mean_C_minus_U_margin_nats':
                         math.fsum(r['C_minus_U_margin_nats'] for r in group) / len(group) if group else None,
                         'robust_rescue_counts': {branch: sum(r['robust_rescue_branch'] == branch for r in group)
                                                 for branch in ('C_only', 'both', 'U_only', 'neither', 'borderline')}}
    return {'status': 'complete_privileged_finite_spelling_diagnostic', 'request_sha256': request['request_sha256'],
            'numerical_parity': PARITY, 'scope': SCOPE, 'queries': rows, 'summary': summary,
            'execution_evidence_scope': 'source/receipt metadata bound to scores; pure validator cannot prove neural execution'}
