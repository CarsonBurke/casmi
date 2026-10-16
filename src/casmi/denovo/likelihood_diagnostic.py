"""Tensor-free contracts for a future, fixed-spelling conditional likelihood diagnostic.

No model is imported or executed. Selected teacher-forced token log probabilities
must be supplied externally for the complete frozen request. Cached decoding score
equivalence remains unproven; reported differences cannot certify search failure.
"""
from __future__ import annotations

import hashlib
import json
import math

ARMS = ('U', 'A', 'F')
CONTEXTS = ('common', 'empty')
NORMALIZATION = 'formula-constrained log_softmax before temperature; sum next-token log probabilities through first EOS'
SCORING_API = 'Generator.forward(tokens=sequence[:-1], token_atoms=Vocab.atoms(), source-bound condition arguments); sample.constrain_logits using remaining heavy atoms after each input prefix'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sequence_contract(tokens, vocab, heavy, *, max_len):
    """Bind shifted labels, causal heavy-atom mask and first-EOS scoring positions.

    Saved sample arrays may repeat absorbing EOS; archived beam arrays pad after
    their first EOS. Their exact raw arrays remain provenance, never extra labels.
    """
    ids = list(tokens)
    if (not ids or len(ids) > max_len or any(type(i) is not int or not 0 <= i < len(vocab['tokens']) for i in ids) or
            ids[0] != vocab['bos'] or vocab['eos'] not in ids):
        raise ValueError('BOS, legal vocabulary IDs and first EOS within decoder budget required')
    end = ids.index(vocab['eos'])
    if end < 1 or any(i in (vocab['pad'], vocab['bos']) for i in ids[1:end]):
        raise ValueError('padding/BOS cannot occur inside an active sequence')
    if any(i not in (vocab['pad'], vocab['eos']) for i in ids[end + 1:]):
        raise ValueError('only padding/absorbing EOS may follow first EOS')
    prefix = ids[:end + 1]
    remaining = list(heavy)
    schedules = []
    if not remaining or any(type(n) is not int or n < 0 for n in remaining):
        raise ValueError('nonnegative heavy atom counts required')
    atoms = vocab['atoms']
    if len(atoms) != len(vocab['tokens']) or any(len(v) != len(heavy) for v in atoms):
        raise ValueError('vocabulary heavy atom dimensions differ')
    for source, target in zip(prefix[:-1], prefix[1:], strict=True):
        remaining = [n - a for n, a in zip(remaining, atoms[source], strict=True)]
        if any(n < 0 for n in remaining) or any(a > n for a, n in zip(atoms[target], remaining, strict=True)):
            raise ValueError('target token overdraws formula heavy atoms')
        if target == vocab['eos'] and any(remaining):
            raise ValueError('EOS is forbidden before all heavy atoms are placed')
        schedules.append(remaining.copy())
    return {'tokens': prefix, 'tokens_sha256': digest(prefix), 'input_token_ids': prefix[:-1],
            'target_token_ids': prefix[1:], 'remaining_heavy_before_prediction': schedules,
            'active_predictions': end, 'max_predictions': max_len - 1,
            'score_mask': [i < end for i in range(max_len - 1)],
            'padding_policy': 'exclude BOS and everything after first EOS; include first EOS exactly once'}


def selected_log_probability(sequence, values):
    """Primary original decoder sum; mean is a separately labelled string statistic."""
    if len(values) != sequence['max_predictions']:
        raise ValueError('complete fixed-width next-token payload required')
    active = []
    for keep, value in zip(sequence['score_mask'], values, strict=True):
        if keep:
            if type(value) not in (int, float) or not math.isfinite(value) or value > 0:
                raise ValueError('active constrained token log probabilities must be finite and nonpositive')
            active.append(float(value))
        elif value is not None:
            raise ValueError('post-EOS/padding positions must be explicitly unscored nulls')
    if len(active) != sequence['active_predictions'] or not active:
        raise ValueError('active teacher-forced sequence is incomplete')
    total = math.fsum(active)
    return {'sum_log_probability': total, 'mean_token_log_probability': total / len(active),
            'scored_predictions': len(active)}


def choose_rivals(raw_by_arm, truth_key, vocab, heavy, *, max_len, per_method=2):
    """Freeze a shared bounded panel using saved scores, never future TF outcomes."""
    if type(per_method) is not int or not 1 <= per_method <= 2:
        raise ValueError('fixed bounded rival selection requires one or two per arm/method')
    sequences = {}
    for arm in ARMS:
        for method in ('sample', 'beam'):
            candidates = [r for r in raw_by_arm[arm] if r['method'] == method and r['status'] == 'valid'
                          and isinstance(r['metric_key'], str) and r['metric_key'] and r['metric_key'] != truth_key]
            candidates.sort(key=lambda r: (-r['log_probability'], r['ordinal'], digest(r['tokens'])))
            seen = set()
            for row in candidates:
                sequence = sequence_contract(row['tokens'], vocab, heavy, max_len=max_len)
                key = sequence['tokens_sha256']
                if key in seen:
                    continue
                seen.add(key)
                if not math.isfinite(row['log_probability']) or row['log_probability'] > 0:
                    raise ValueError('saved constrained sequence score must be finite and nonpositive')
                origin = {'arm': arm, 'method': method, 'ordinal': row['ordinal'],
                    'saved_log_probability': row['log_probability'], 'raw_tokens': row['tokens'],
                    'raw_tokens_sha256': digest(row['tokens']), 'raw_smiles': row['smiles'],
                    'metric_key': row['metric_key'], 'source': row['source']}
                if key not in sequences:
                    sequences[key] = {'role': 'rival', 'spelling': row['smiles'], 'metric_key': row['metric_key'],
                                      'sequence': sequence, 'origins': []}
                sequences[key]['origins'].append(origin)
                if len(seen) == per_method:
                    break
    result = list(sequences.values())
    for i, row in enumerate(result):
        row['sequence_id'] = 'rival-' + str(i)
    return result


def _cases(queries):
    cases = []
    for query in queries:
        sequences = query['sequences']
        if (not sequences or len(sequences) > 13 or sequences[0]['role'] != 'target' or
                sequences[0]['metric_key'] != query['metric_key'] or
                len({s['sequence_id'] for s in sequences}) != len(sequences) or
                any(s['metric_key'] == query['metric_key'] for s in sequences[1:])):
            raise ValueError('one fixed target and nontruth rival spellings required')
        for arm in ARMS:
            for context in CONTEXTS:
                for sequence in sequences:
                    case = {'qid': query['qid'], 'metric_key': query['metric_key'], 'arm': arm,
                        'context': context, 'sequence_id': sequence['sequence_id'],
                        'tokens_sha256': sequence['sequence']['tokens_sha256'],
                        'condition_sha256': query['conditions'][arm]['sha256'],
                        'context_sha256': query['contexts'][context]['sha256'],
                        'formula': query['formula']}
                    case['case_id'] = digest(case)
                    cases.append(case)
    return cases


def build_request(queries, sources, vocab, *, max_len, parent_protocol_sha256, environment):
    if len(queries) != 24 or len({q['metric_key'] for q in queries}) != 24 or len({q['qid'] for q in queries}) != 24:
        raise ValueError('all24 fixed metric identities required')
    cases = _cases(queries)
    definition = {'schema': 1, 'status': 'ready_unscored_model_required',
        'future_model_execution_authorized': False, 'parent_protocol_sha256': parent_protocol_sha256,
        'sources': sources, 'environment': environment, 'vocabulary': vocab, 'max_len': max_len,
        'normalization': NORMALIZATION, 'scoring_api': SCORING_API, 'queries': queries, 'cases': cases,
        'coverage': {'all_queries': len(queries), 'E_absent': sum(not q['edit_truth_present'] for q in queries),
            'previously_unreached': sum(q['previously_unreached'] for q in queries),
            'sequence_spellings': sum(len(q['sequences']) for q in queries), 'scored_sequences_required': len(cases),
            'next_token_predictions_required': sum(s['sequence']['active_predictions'] for q in queries
                                                   for s in q['sequences']) * len(ARMS) * len(CONTEXTS)},
        'scope': 'fixed canonical target and saved rival STRING probabilities, not metric-identity probability or pool rank; all24 plus previously-unreached subset descriptive',
        'cached_decode_score_equivalence': 'UNPROVEN; saved common-context score differences are diagnostics, not a search-failure certificate'}
    return {**definition, 'request_sha256': digest(definition)}


def validate_request(request):
    definition = {k: v for k, v in request.items() if k != 'request_sha256'}
    if digest(definition) != request['request_sha256']:
        raise ValueError('frozen request changed')
    if (request['status'] != 'ready_unscored_model_required' or request['future_model_execution_authorized'] is not False or
            request['normalization'] != NORMALIZATION or request['scoring_api'] != SCORING_API or
            len(request['queries']) != 24 or not request['cases']):
        raise ValueError('complete model-required24-query request required')
    if request['cases'] != _cases(request['queries']):
        raise ValueError('exhaustive shared target/rival arm/context panel differs')
    for query in request['queries']:
        for sequence in query['sequences']:
            expected = sequence_contract(sequence['sequence']['tokens'], request['vocabulary'],
                                         query['heavy'], max_len=request['max_len'])
            if expected != sequence['sequence']:
                raise ValueError('frozen token/EOS/heavy-mask schedule differs')


def validate_payload(request, payload, execution_receipt):
    """Admit complete external TF scores; never certify cached/full-path equality."""
    validate_request(request)
    expected = {'request_sha256': request['request_sha256'], 'normalization': NORMALIZATION,
                'scoring_api': SCORING_API, 'status': 'complete_teacher_forced_scores'}
    if any(payload.get(k) != v for k, v in expected.items()):
        raise ValueError('external model scores absent or normalization/source request differs')
    model = request['sources']['model']
    if (execution_receipt.get('status') != 'complete' or
            execution_receipt.get('request_sha256') != request['request_sha256'] or
            execution_receipt.get('checkpoint_sha256') != model['checkpoint']['sha256'] or
            execution_receipt.get('runtime_sources_sha256') != model['runtime_sources_sha256'] or
            execution_receipt.get('environment') != request['environment'] or
            not execution_receipt.get('executor_sources') or type(execution_receipt.get('queued_job_id')) is not int or
            execution_receipt['queued_job_id'] <= 0 or
            payload.get('execution_receipt_sha256') != digest(execution_receipt)):
        raise ValueError('source-bound completed model execution receipt required; CPU request is unscored')
    for source in execution_receipt['executor_sources'].values():
        if (not isinstance(source, dict) or not isinstance(source.get('path'), str) or
                not isinstance(source.get('sha256'), str) or len(source['sha256']) != 64):
            raise ValueError('bound external executor source files required')
    rows = payload.get('scores')
    if not isinstance(rows, list) or len(rows) != len(request['cases']):
        raise ValueError('every fixed sequence/arm/context score required; empty/sparse payload forbidden')
    if len({r.get('case_id') for r in rows}) != len(rows):
        raise ValueError('duplicate external score case')
    if execution_receipt.get('scores_sha256') != digest(rows):
        raise ValueError('external score content differs from completed execution receipt')
    by_id = {r['case_id']: r for r in rows}
    query_by_id = {q['qid']: q for q in request['queries']}
    results = {}
    for case in request['cases']:
        row = by_id.get(case['case_id'])
        if row is None or any(row.get(k) != v for k, v in case.items()):
            raise ValueError('treatment condition/context/identity/token binding differs')
        sequence = next(s for s in query_by_id[case['qid']]['sequences'] if s['sequence_id'] == case['sequence_id'])
        results[case['case_id']] = selected_log_probability(sequence['sequence'], row.get('token_log_probabilities', []))
    return results


def readout(request, payload, execution_receipt):
    results = validate_payload(request, payload, execution_receipt)
    cases = {(c['qid'], c['arm'], c['context'], c['sequence_id']): results[c['case_id']] for c in request['cases']}
    queries, parity = [], []
    order_comparisons = []
    for q in request['queries']:
        cells = {}
        for arm in ARMS:
            for context in CONTEXTS:
                target = cases[q['qid'], arm, context, q['sequences'][0]['sequence_id']]
                rivals = [cases[q['qid'], arm, context, s['sequence_id']] for s in q['sequences'][1:]]
                cells[arm + ':' + context] = {**target,
                    'margin_sum_nats': target['sum_log_probability'] - max(r['sum_log_probability'] for r in rivals) if rivals else None,
                    'margin_mean_token_nats': target['mean_token_log_probability'] - max(r['mean_token_log_probability'] for r in rivals) if rivals else None,
                    'fixed_rival_spellings': len(rivals)}
        for s in q['sequences'][1:]:
            for origin in s['origins']:
                tf = cases[q['qid'], origin['arm'], 'common', s['sequence_id']]['sum_log_probability']
                parity.append({'qid': q['qid'], 'sequence_id': s['sequence_id'], 'arm': origin['arm'],
                    'method': origin['method'], 'ordinal': origin['ordinal'], 'saved_cached_sum': origin['saved_log_probability'],
                    'teacher_forced_sum': tf, 'teacher_minus_cached': tf - origin['saved_log_probability']})
        for arm in ARMS:
            anchors = [r for r in parity if r['qid'] == q['qid'] and r['arm'] == arm]
            for i, a in enumerate(anchors):
                for b in anchors[i + 1:]:
                    old = a['saved_cached_sum'] - b['saved_cached_sum']
                    new = a['teacher_forced_sum'] - b['teacher_forced_sum']
                    if old and new:
                        order_comparisons.append((old > 0) == (new > 0))
        queries.append({'qid': q['qid'], 'metric_key': q['metric_key'], 'pool': q['pool'],
                        'previously_unreached': q['previously_unreached'], 'cells': cells})
    def complete_mean(values):
        defined = [v for v in values if v is not None]
        return {'total_denominator': len(values), 'defined_margins': len(defined),
            'mean_delta_margin_nats': math.fsum(defined) / len(values) if values and len(defined) == len(values) else None,
            'defined_subset_mean_descriptive': math.fsum(defined) / len(defined) if defined else None}

    groups = {'all24': queries, 'previously_unreached_descriptive': [q for q in queries if q['previously_unreached']]}
    groups.update({pool: [q for q in queries if q['pool'] == pool] for pool in ('np', 'pub')})
    summary = {}
    for name, group in groups.items():
        contrasts = {}
        for context in CONTEXTS:
            for other in ('U', 'F'):
                values = [(q['cells']['A:' + context]['margin_sum_nats'], q['cells'][other + ':' + context]['margin_sum_nats']) for q in group]
                defined = [a - b for a, b in values if a is not None and b is not None]
                contrasts['A-' + other + ':' + context] = {'total_denominator': len(group), 'defined_margins': len(defined),
                    'mean_delta_margin_nats': math.fsum(defined) / len(group) if group and len(defined) == len(group) else None,
                    'defined_subset_mean_descriptive': math.fsum(defined) / len(defined) if defined else None}
        context_effects, interactions = {}, {}
        for arm in ARMS:
            values = [(q['cells'][arm + ':common']['margin_sum_nats'], q['cells'][arm + ':empty']['margin_sum_nats']) for q in group]
            context_effects[arm + ':common-empty'] = complete_mean([a - b if a is not None and b is not None else None for a, b in values])
        for other in ('U', 'F'):
            values = [[q['cells'][a + ':' + c]['margin_sum_nats'] for a, c in
                       (('A', 'common'), (other, 'common'), ('A', 'empty'), (other, 'empty'))] for q in group]
            interactions['A-' + other + ':common-empty'] = complete_mean(
                [a - b - c + d if all(v is not None for v in (a, b, c, d)) else None for a, b, c, d in values])
        summary[name] = {'n': len(group), 'contrasts': contrasts, 'paired_context_margin_effects': context_effects,
                         'adapter_context_interactions': interactions}
    return {'status': 'complete_conditional_string_diagnostic', 'request_sha256': request['request_sha256'],
        'execution_evidence_scope': 'receipt and source metadata bound to score bytes; this tensor-free validator cannot independently prove neural execution',
        'scope': request['scope'], 'summary': summary, 'queries': queries,
        'saved_score_parity': {'cached_decode_score_equivalence': 'UNPROVEN', 'anchors': parity,
            'max_absolute_teacher_minus_cached': max((abs(r['teacher_minus_cached']) for r in parity), default=None),
            'pair_order_comparisons': len(order_comparisons),
            'pair_order_agreement': sum(order_comparisons) / len(order_comparisons) if order_comparisons else None,
            'interpretation': 'new TF scores compared only with new TF scores; these differences cannot establish cached/full numerical equivalence or decoder search failure'}}
