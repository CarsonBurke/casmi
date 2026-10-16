"""Pure arithmetic/request fixtures; synthetic scores are not model execution."""
import copy
import importlib.util
from pathlib import Path

import pytest

from casmi.denovo import likelihood_diagnostic as diagnostic

VOCAB = {'tokens': ['<pad>', '<bos>', '<eos>', 'C', '(', ')'], 'pad': 0, 'bos': 1, 'eos': 2,
         'atoms': [[0], [0], [0], [1], [0], [0]]}


def fixture():
    queries = []
    for qid in range(24):
        target = {'role': 'target', 'sequence_id': 'target', 'metric_key': f'truth{qid}', 'spelling': 'C', 'origins': [],
                  'sequence': diagnostic.sequence_contract([1, 3, 2], VOCAB, [1], max_len=6)}
        rival = {'role': 'rival', 'sequence_id': 'rival-0', 'metric_key': f'wrong{qid}', 'spelling': '(C)',
                 'sequence': diagnostic.sequence_contract([1, 4, 3, 5, 2], VOCAB, [1], max_len=6),
                 'origins': [{'arm': 'U', 'method': 'beam', 'ordinal': 0, 'saved_log_probability': -4.2}]}
        queries.append({'qid': qid, 'metric_key': f'truth{qid}', 'formula': 'CH4', 'heavy': [1],
            'pool': 'np' if qid < 12 else 'pub', 'edit_truth_present': qid >= 8,
            'previously_unreached': qid < 7, 'sequences': [target, rival],
            'conditions': {a: {'sha256': diagnostic.digest([qid, a])} for a in diagnostic.ARMS},
            'contexts': {c: {'sha256': diagnostic.digest([qid, c])} for c in diagnostic.CONTEXTS}})
    sources = {'model': {'checkpoint': {'sha256': 'a' * 64}, 'runtime_sources_sha256': 'b' * 64}}
    request = diagnostic.build_request(queries, sources, VOCAB, max_len=6,
                                      parent_protocol_sha256='parent', environment={'python': 'synthetic'})
    execution = {'status': 'complete', 'request_sha256': request['request_sha256'],
        'checkpoint_sha256': 'a' * 64, 'runtime_sources_sha256': 'b' * 64, 'environment': request['environment'],
        'executor_sources': {'scorer': {'path': 'synthetic-fixture.py', 'sha256': 'c' * 64}}, 'queued_job_id': 1}
    scores = []
    for case in request['cases']:
        target = case['sequence_id'] == 'target'
        # A raises truthLL but raises rivalLL more: the margin must get WORSE.
        total = {'U': (-6., -4.), 'A': (-4., -1.), 'F': (-5., -3.)}[case['arm']][not target]
        length = 2 if target else 4
        scores.append({**case, 'token_log_probabilities': [total / length] * length + [None] * (5 - length)})
    execution['scores_sha256'] = diagnostic.digest(scores)
    payload = {'status': 'complete_teacher_forced_scores', 'request_sha256': request['request_sha256'],
               'normalization': diagnostic.NORMALIZATION, 'scoring_api': diagnostic.SCORING_API,
               'execution_receipt_sha256': diagnostic.digest(execution), 'scores': scores}
    return request, payload, execution


def test_first_eos_mask_matches_sample_absorption_and_beam_padding():
    sample = diagnostic.sequence_contract([1, 3, 2, 2, 2, 2], VOCAB, [1], max_len=6)
    beam = diagnostic.sequence_contract([1, 3, 2, 0, 0, 0], VOCAB, [1], max_len=6)
    assert sample == beam
    assert sample['input_token_ids'] == [1, 3]
    assert sample['target_token_ids'] == [3, 2]
    assert sample['remaining_heavy_before_prediction'] == [[1], [0]]
    assert sample['score_mask'] == [True, True, False, False, False]
    score = diagnostic.selected_log_probability(sample, [-2., -1., None, None, None])
    assert score == {'sum_log_probability': -3., 'mean_token_log_probability': -1.5, 'scored_predictions': 2}


@pytest.mark.parametrize('tokens', [[1, 99, 2], [1, 2], [1, 3, 3, 2], [1, 0, 3, 2], [1, 3, 2, 3]])
def test_illegal_vocabulary_heavy_overdraw_premature_eos_and_tail(tokens):
    with pytest.raises(ValueError):
        diagnostic.sequence_contract(tokens, VOCAB, [1], max_len=6)


def test_explicit_unscored_padding_and_original_sum_vs_length_mean():
    sequence = diagnostic.sequence_contract([1, 3, 2], VOCAB, [1], max_len=6)
    with pytest.raises(ValueError, match='unscored nulls'):
        diagnostic.selected_log_probability(sequence, [-2., -1., -100., None, None])
    with pytest.raises(ValueError, match='nonpositive'):
        diagnostic.selected_log_probability(sequence, [1., -1., None, None, None])
    with pytest.raises(ValueError, match='fixed-width'):
        diagnostic.selected_log_probability(sequence, [-2., -1.])


def test_full_shared_panel_operation_count_and_no_model_authority():
    request, payload, execution = fixture()
    assert request['status'] == 'ready_unscored_model_required'
    assert request['future_model_execution_authorized'] is False
    assert request['coverage'] == {'all_queries': 24, 'E_absent': 8, 'previously_unreached': 7,
        'sequence_spellings': 48, 'scored_sequences_required': 288, 'next_token_predictions_required': 864}
    assert len(diagnostic.validate_payload(request, payload, execution)) == 288
    for q in request['queries']:
        for arm in diagnostic.ARMS:
            for context in diagnostic.CONTEXTS:
                assert {c['sequence_id'] for c in request['cases'] if c['qid'] == q['qid'] and
                        c['arm'] == arm and c['context'] == context} == {'target', 'rival-0'}


def test_margin_readout_does_not_confuse_truth_ll_gain_with_discrimination():
    request, payload, execution = fixture()
    result = diagnostic.readout(request, payload, execution)
    assert result['status'] == 'complete_conditional_string_diagnostic'
    assert result['summary']['all24']['n'] == 24
    assert result['summary']['previously_unreached_descriptive']['n'] == 7
    assert result['summary']['all24']['contrasts']['A-U:common']['mean_delta_margin_nats'] == -1.
    cells = result['queries'][0]['cells']
    assert cells['A:common']['sum_log_probability'] > cells['U:common']['sum_log_probability']
    assert cells['A:common']['margin_sum_nats'] < cells['U:common']['margin_sum_nats']
    parity = result['saved_score_parity']
    assert parity['cached_decode_score_equivalence'] == 'UNPROVEN'
    assert parity['anchors'][0]['teacher_minus_cached'] == pytest.approx(.2)


def test_empty_sparse_duplicate_and_unbound_fabricated_scores_rejected():
    request, payload, execution = fixture()
    with pytest.raises(ValueError, match='external model scores absent'):
        diagnostic.readout(request, {}, {})
    changed = {**payload, 'scores': []}
    with pytest.raises(ValueError, match='empty/sparse'):
        diagnostic.readout(request, changed, execution)
    changed = copy.deepcopy(payload)
    changed['scores'][1] = changed['scores'][0]
    with pytest.raises(ValueError, match='duplicate'):
        diagnostic.readout(request, changed, execution)
    with pytest.raises(ValueError, match='completed model execution'):
        diagnostic.readout(request, payload, {})


@pytest.mark.parametrize('field', ['condition_sha256', 'context_sha256', 'tokens_sha256', 'arm', 'context'])
def test_treatment_and_empty_context_bindings_cannot_be_swapped(field):
    request, payload, execution = fixture()
    payload['scores'][0][field] = 'wrong-treatment'
    reseal(payload, execution)
    with pytest.raises(ValueError, match='binding differs'):
        diagnostic.validate_payload(request, payload, execution)


def test_missing_rivals_remain_explicit_in_all24_denominator():
    request, payload, execution = fixture()
    queries = copy.deepcopy(request['queries'])
    queries[0]['sequences'] = queries[0]['sequences'][:1]
    revised = diagnostic.build_request(queries, request['sources'], VOCAB, max_len=6,
        parent_protocol_sha256='parent', environment=request['environment'])
    execution['request_sha256'] = revised['request_sha256']
    payload['request_sha256'] = revised['request_sha256']
    payload['execution_receipt_sha256'] = diagnostic.digest(execution)
    allowed = {c['case_id'] for c in revised['cases']}
    payload['scores'] = [r for r in payload['scores'] if r['case_id'] in allowed]
    reseal(payload, execution)
    result = diagnostic.readout(revised, payload, execution)
    contrast = result['summary']['all24']['contrasts']['A-U:common']
    assert contrast['total_denominator'] == 24
    assert contrast['defined_margins'] == 23
    assert contrast['mean_delta_margin_nats'] is None


def test_request_cannot_silently_omit_an_arm_context_sequence_case():
    request, _, _ = fixture()
    request['cases'].pop()
    request['request_sha256'] = diagnostic.digest({k: v for k, v in request.items() if k != 'request_sha256'})
    with pytest.raises(ValueError, match='exhaustive shared'):
        diagnostic.validate_request(request)


def test_rival_selection_excludes_every_truth_equivalent_spelling_before_topk():
    def row(tokens, key, ordinal, score, method):
        return {'tokens': tokens, 'metric_key': key, 'status': 'valid', 'ordinal': ordinal,
                'log_probability': score, 'method': method, 'smiles': '(C)', 'source': {'fixture': True}}
    rows = [row([1, 3, 2, 2, 2, 2], 'truth', 0, -.1, 'sample'),
            row([1, 4, 3, 5, 2, 0], 'wrong', 1, -2., 'sample'),
            row([1, 4, 3, 5, 2, 0], 'wrong', 0, -2., 'beam')]
    selected = diagnostic.choose_rivals({a: copy.deepcopy(rows) for a in diagnostic.ARMS}, 'truth', VOCAB, [1], max_len=6)
    assert len(selected) == 1
    assert selected[0]['metric_key'] == 'wrong'
    assert len(selected[0]['origins']) == 6
    assert selected[0]['origins'][0]['raw_tokens'] == [1, 4, 3, 5, 2, 0]


def reseal(payload, execution):
    execution['scores_sha256'] = diagnostic.digest(payload['scores'])
    payload['execution_receipt_sha256'] = diagnostic.digest(execution)


def positive_control(query):
    """Abstract vocabulary fixture; no chemical/model execution is asserted."""
    raw = [1, 3, 4, 5, 2, 0]
    return {'role': 'positive_control', 'sequence_id': 'positive-0', 'metric_key': query['metric_key'],
        'spelling': 'C()', 'sequence': diagnostic.sequence_contract(raw, VOCAB, [1], max_len=6),
        'origins': [{'arm': 'A', 'method': 'sample', 'ordinal': 3, 'saved_log_probability': -.4,
            'raw_tokens': raw, 'raw_tokens_sha256': diagnostic.digest(raw), 'raw_smiles': 'C()',
            'metric_key': query['metric_key'], 'source': {'artifact': {'path': 'synthetic-raw.json',
                'sha256': 'd' * 64}, 'method': 'sample', 'ordinal': 3}}]}


def control_fixture():
    parent, payload, execution = fixture()
    revised = diagnostic.build_spelling_control_request(parent, {0: [positive_control(parent['queries'][0])]},
        {'positive_control_audit': {'path': 'synthetic-audit.json', 'sha256': 'e' * 64}})
    previous = {row['case_id']: row for row in payload['scores']}
    scores = []
    for case in revised['cases']:
        scores.append(previous[case['case_id']] if case['case_id'] in previous else
                      {**case, 'token_log_probabilities': [-.1] * 4 + [None]})
    execution['request_sha256'] = revised['request_sha256']
    payload.update(request_sha256=revised['request_sha256'], scores=scores)
    reseal(payload, execution)
    return parent, revised, payload, execution


def test_schema2_positive_controls_score_side_by_side_without_rival_margin_or_parity_changes():
    parent, revised, payload, execution = control_fixture()
    _, old_payload, old_execution = fixture()
    old = diagnostic.readout(parent, old_payload, old_execution)
    result = diagnostic.readout(revised, payload, execution)
    assert revised['schema'] == 2 and parent['schema'] == 1
    assert revised['coverage']['positive_control_spellings'] == 1
    assert revised['coverage']['positive_control_cases'] == 6
    assert revised['coverage']['scored_sequences_required'] == 294
    assert {c['case_id'] for c in parent['cases']} <= {c['case_id'] for c in revised['cases']}
    assert result['summary'] == old['summary']
    assert result['saved_score_parity'] == old['saved_score_parity']
    assert result['queries'][0]['cells'] == old['queries'][0]['cells']
    control = result['queries'][0]['positive_controls'][0]
    assert control['cells']['U:common']['scored_predictions'] == 4
    assert control['cells']['U:common']['canonical_scored_predictions'] == 2
    assert control['cells']['U:common']['mean_token_log_probability'] == -.1
    assert control['cells']['U:common']['sum_log_probability'] == -.4
    assert control['cells']['U:common']['control_minus_canonical_sum_nats'] == pytest.approx(5.6)
    assert result['queries'][1]['positive_controls'] == []
    assert result['positive_controls_are_competitor_rivals'] is False
    assert 'conditional on successful generation' in result['positive_control_scope']
    assert diagnostic.build_request(parent['queries'], parent['sources'], VOCAB, max_len=6,
        parent_protocol_sha256='parent', environment=parent['environment']) == parent


@pytest.mark.parametrize('change', ['wrong_control_key', 'truth_rival', 'unknown_role', 'duplicate_tokens',
                                  'wrong_origin_key', 'changed_raw_tokens'])
def test_schema2_role_truth_origin_and_token_uniqueness_contracts(change):
    parent, _, _ = fixture()
    control = positive_control(parent['queries'][0])
    if change == 'wrong_control_key':
        control['metric_key'] = 'wrong'
    elif change == 'truth_rival':
        parent['queries'][0]['sequences'][1]['metric_key'] = parent['queries'][0]['metric_key']
        parent['request_sha256'] = diagnostic.digest({k: v for k, v in parent.items() if k != 'request_sha256'})
        # The unchanged schema1 contract already rejects truth-equivalent rivals.
    elif change == 'unknown_role':
        control['role'] = 'target'
    elif change == 'duplicate_tokens':
        control['sequence'] = copy.deepcopy(parent['queries'][0]['sequences'][0]['sequence'])
    elif change == 'wrong_origin_key':
        control['origins'][0]['metric_key'] = 'wrong'
    else:
        control['origins'][0]['raw_tokens'][1] = 4
    with pytest.raises(ValueError):
        diagnostic.build_spelling_control_request(parent, {0: [control]}, {})


def test_schema2_control_ownership_cannot_change_query_or_model():
    parent, _, _ = fixture()
    with pytest.raises(ValueError, match='known query'):
        diagnostic.build_spelling_control_request(parent, {99: [positive_control(parent['queries'][0])]}, {})
    with pytest.raises(ValueError, match='model binding'):
        diagnostic.build_spelling_control_request(parent, {}, {'model': {'checkpoint': 'different'}})


def test_schema2_operation_counts_cannot_be_resealed_with_hidden_controls():
    _, revised, _, _ = control_fixture()
    revised['coverage']['positive_control_cases'] = 0
    revised['request_sha256'] = diagnostic.digest({k: v for k, v in revised.items() if k != 'request_sha256'})
    with pytest.raises(ValueError, match='operation coverage'):
        diagnostic.validate_request(revised)


def test_score_bytes_cannot_change_under_unchanged_execution_receipt():
    request, payload, execution = fixture()
    payload['scores'][0]['token_log_probabilities'][0] = -99.
    with pytest.raises(ValueError, match='score content differs'):
        diagnostic.validate_payload(request, payload, execution)


def test_paired_context_and_adapter_interaction_use_same_query_margins():
    request, payload, execution = fixture()
    for row in payload['scores']:
        if row['context'] == 'common' and row['sequence_id'] == 'target':
            row['token_log_probabilities'][0] += {'U': .25, 'A': .75, 'F': .5}[row['arm']]
    reseal(payload, execution)
    summary = diagnostic.readout(request, payload, execution)['summary']['all24']
    assert summary['paired_context_margin_effects']['A:common-empty']['mean_delta_margin_nats'] == .75
    assert summary['adapter_context_interactions']['A-U:common-empty']['mean_delta_margin_nats'] == .5
    assert summary['adapter_context_interactions']['A-F:common-empty']['mean_delta_margin_nats'] == .25


def preparer():
    path = Path(__file__).resolve().parents[1] / 'scripts/v13/prepare_likelihood_diagnostic.py'
    spec = importlib.util.spec_from_file_location('_test_likelihood_preparer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_reader_rejects_replacement_instead_of_rebinding_parsed_bytes(tmp_path):
    module = preparer()
    path = tmp_path / 'protocol.json'
    path.write_text('{"value": 1}')
    reader = module.SourceReader(tmp_path)
    assert reader.document(path) == {'value': 1}
    path.write_text('{"value": 2}')
    with pytest.raises(ValueError, match='changed previously consumed'):
        reader.checked(path)


def test_output_seals_require_exact_files_and_exact_experiment_paths(tmp_path):
    module = preparer()
    folder = tmp_path / 'conditions'
    names = {'acquisitions.npz', 'conditions.npz', 'contexts.json'}
    outputs = {name: {'path': 'conditions/' + name, 'sha256': 'a' * 64} for name in names}
    module.validate_condition_seal(outputs, folder, tmp_path)
    with pytest.raises(ValueError, match='exact sealed'):
        module.validate_condition_seal({k: v for k, v in outputs.items() if k != 'contexts.json'}, folder, tmp_path)
    outputs['conditions.npz']['path'] = 'different/conditions.npz'
    with pytest.raises(ValueError, match='outside'):
        module.validate_condition_seal(outputs, folder, tmp_path)


def test_contract_import_executes_captured_bytes_and_destination_protects_packets(tmp_path):
    module = preparer()
    path = tmp_path / 'contract.py'
    path.write_bytes(b'value = 42\n')
    loaded, source = module.load_contract(path)
    path.write_bytes(b'value = 99\n')
    assert loaded.value == 42 and source == b'value = 42\n'
    frozen = tmp_path / 'frozen'
    frozen.mkdir()
    for out in (frozen, frozen / 'new'):
        with pytest.raises(ValueError, match='fresh request destination'):
            module.validate_destination(out, frozen)
