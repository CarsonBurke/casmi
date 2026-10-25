"""CPU-only arithmetic and ownership tests; never import a neural library."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / 'scripts/v13/run_policy_spectral_connector.py'
spec = importlib.util.spec_from_file_location('_policy_connector_runtime_test', PATH)
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def test_packed_indices_respect_reordered_rows_and_mask_crossing_bounds():
    packed = {'spec_tok': np.array([136, 0]), 'spec_valid': np.ones(2, bool),
        'tok_spec': np.full((2, 136), -1), 'tok_cond': np.zeros((2, 136), bool)}
    packed['tok_spec'][1, :3] = 0
    packed['tok_spec'][0, :129] = 1
    packed['tok_cond'][:, 0] = True
    queries = [{'acquisition': {'actual_peak_count': 2}}, {'acquisition': {'actual_peak_count': 128}}]
    starts, indices, mask = runtime.peak_indices(packed, queries)
    assert starts.tolist() == [136, 0]
    assert mask.sum(1).tolist() == [2, 128]
    assert indices[0, :4].tolist() == [137, 138, 136, 136]
    assert indices[1, -1] == 128
    packed['tok_spec'][1, 2] = 1
    with pytest.raises(ValueError, match='ownership'):
        runtime.peak_indices(packed, queries)


def test_missing_packed_spectrum_fails_before_feature_export():
    with pytest.raises(ValueError, match='complete'):
        runtime.peak_indices({'spec_tok': np.array([0]), 'spec_valid': np.array([False]),
            'tok_spec': np.zeros((1, 136)), 'tok_cond': np.ones((1, 136))},
            [{'acquisition': {'actual_peak_count': 1}}])


def test_full_epoch_same_K4_exposure_and_no_missing_identity():
    rows = [{'qid': i, 'metric_key': str(i), 'training_spelling_indices': [(i + e) % 4 for e in range(12)]} for i in range(1024)]
    plan = {'queries': rows, 'roles': {'train': list(range(1024))}}
    exposure = [runtime.training_epoch(plan, e) for e in range(12)]
    assert all(len(e) == 1024 for e in exposure)
    for i in range(1024):
        assert sorted(e[i][1] for e in exposure) == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3
    plan['roles']['train'].pop()
    with pytest.raises(ValueError, match='complete1024'):
        runtime.training_epoch(plan, 0)


def test_selector_requires_all_epochs_and_earliest_tie():
    assert runtime.best_epoch([3, 2, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9]) == 3
    with pytest.raises(ValueError, match='all12'):
        runtime.best_epoch([1] * 11)
    with pytest.raises(ValueError, match='finite'):
        runtime.best_epoch([1] * 11 + [float('nan')])


def test_equal_four_logmeanexp_stable_not_best_alias_or_identity_weighting():
    assert runtime.logmeanexp([-10000] * 4) == -10000
    assert runtime.logmeanexp([0, -1000, -1000, -1000]) == pytest.approx(-np.log(4))
    with pytest.raises(ValueError, match='four finite'):
        runtime.logmeanexp([0] * 3)
    with pytest.raises(ValueError, match='four finite'):
        runtime.logmeanexp([0, 0, 0, float('-inf')])


def panel():
    queries, cases, scores = [], [], []
    for role in ('development', 'selection', 'evaluation'):
        for _ in range(128):
            qid = len(queries)
            truth, wrong = f't{qid}', f'w{qid}'
            queries.append({'qid': qid, 'metric_key': truth, 'role': role,
                'acquisition': {'lib': 'massbank'}, 'graph': {},
                'identities': [{'metric_key': key, 'graph': {'sequences': [{'sequence': {'active_predictions': 3, 'max_predictions': 3, 'score_mask': [True] * 3}} for _ in range(4)]}} for key in (truth, wrong)]})
            for key in (truth, wrong):
                for spelling in range(4):
                    case = {'case_id': f'{qid}:{key}:{spelling}', 'qid': qid, 'identity_key': key, 'spelling_index': spelling}
                    cases.append(case)
                    for view in runtime.VIEWS:
                        # direct genuine gives truth a2nat gain and positive margin;
                        # swapped direct/pooled/baseline preserve original negative margin.
                        value = -3 if key == truth else -2
                        if view == 'direct_genuine' and key == truth:
                            value += 2
                        scores.append({**case, 'view': view, 'sum_log_probability': value,
                            'token_log_probabilities': [value / 3] * 3, 'raw_sum_log_probability': -6, 'active_predictions': 3})
    return {'queries': queries, 'evaluation_cases': cases}, scores


def test_complete_readout_joint_gate_and_rescue_cells():
    plan, scores = panel()
    result = runtime.readout(plan, scores)
    assert result['prospective_primary_gate'] is True
    assert result['roles']['evaluation']['direct_minus_pooled_mean'] == 2
    assert result['roles']['evaluation']['direct_minus_pooled_positive'] == 128
    assert result['roles']['evaluation']['direct_rescues_from_U'] == 128
    assert result['pooled_swap_max_abs_string_score_difference'] == 0
    assert result['queries'][0]['views']['U']['truth_raw_token_nll'] == 2


def test_readout_fails_closed_for_duplicate_missing_and_nonfinite_scores():
    plan, scores = panel()
    with pytest.raises(ValueError, match='unique five-view'):
        runtime.readout(plan, scores + [scores[0]])
    with pytest.raises(ValueError, match='unique five-view'):
        runtime.readout(plan, scores[1:])
    modified = copy.deepcopy(scores)
    modified[0]['sum_log_probability'] = float('nan')
    with pytest.raises(ValueError, match='finite complete'):
        runtime.readout(plan, modified)


def test_sensitivity_failure_cannot_be_hidden_by_positive_direct_pooled_gate():
    plan, scores = panel()
    for row in scores:
        if row['view'] == 'direct_swap' and row['identity_key'].startswith('t'):
            row['sum_log_probability'] += 2
            row['token_log_probabilities'] = [row['sum_log_probability'] / 3] * 3
    result = runtime.readout(plan, scores)
    assert result['roles']['evaluation']['direct_minus_pooled_mean'] == 2
    assert result['roles']['evaluation']['direct_genuine_minus_swap_mean'] == 0
    assert result['prospective_primary_gate'] is False


def test_immutable_durable_result_publication(tmp_path):
    path = tmp_path / 'receipt.json'
    runtime.publish(path, {'a': 1})
    assert runtime.read(path) == {'a': 1}
    with pytest.raises(ValueError, match='replace'):
        runtime.publish(path, {'a': 2})
    assert runtime.read(path) == {'a': 1}


def test_execution_requires_explicit_authority_before_files_or_neural_imports(monkeypatch):
    monkeypatch.setattr(runtime, 'require_fresh_interpreter', lambda: None)
    args = SimpleNamespace(source_root=Path('.'), execution_authorized=False)
    with pytest.raises(ValueError, match='explicit execution'):
        runtime.preflight(args)


def test_changed_bound_source_is_rejected(tmp_path):
    path = tmp_path / 'source.py'
    path.write_text('value = 1\n')
    ref = {'path': 'source.py', 'sha256': runtime.sha(path)}
    assert runtime.checked(tmp_path, ref) == path
    path.write_text('value = 2\n')
    with pytest.raises(ValueError, match='changed bound file'):
        runtime.checked(tmp_path, ref)


def donor_plan():
    acquisition = {'lib': 'massbank', 'adduct': '[M+H]+', 'mode': 'pos', 'domain': 'unknown',
        'high_res': True, 'ce_class': [20, None, None, None, None, None], 'actual_peak_count': 17}
    return {'queries': [{'qid': i, 'donor_qid': 1 - i, 'metric_key': str(i),
        'formula': 'C2H6O', 'role': 'evaluation', 'acquisition': copy.deepcopy(acquisition)} for i in range(2)]}


def test_swap_changes_only_peak_values_and_keeps_target_mask_U_raw():
    plan = donor_plan()
    genuine = runtime.feature_owners(plan, [0, 1])
    swap = runtime.feature_owners(plan, [0, 1], swapped=True)
    assert genuine == {name: [0, 1] for name in ('u', 'raw_condition', 'peak_states', 'peak_mask')}
    assert swap == {'u': [0, 1], 'raw_condition': [0, 1], 'peak_states': [1, 0], 'peak_mask': [0, 1]}


@pytest.mark.parametrize('mutation', ['count', 'role', 'formula', 'CE', 'identity'])
def test_swap_rejects_donor_mismatches_before_model(mutation):
    plan = donor_plan()
    donor = plan['queries'][1]
    if mutation == 'count':
        donor['acquisition']['actual_peak_count'] += 1
    elif mutation == 'CE':
        donor['acquisition']['ce_class'][0] += 1
    elif mutation == 'identity':
        donor['metric_key'] = '0'
    elif mutation == 'role':
        donor['role'] = 'selection'
    elif mutation == 'formula':
        donor['formula'] = 'C3H8O'
    with pytest.raises(ValueError, match='matched mutual'):
        runtime.feature_owners(plan, [0], swapped=True)


def test_valid_caseID_cannot_hide_changed_query_or_spelling_owner():
    plan, scores = panel()
    scores[0]['qid'] = 1
    with pytest.raises(ValueError, match='case ownership'):
        runtime.readout(plan, scores)


def test_fixed_width_null_padding_enforces_first_EOS_support():
    plan, scores = panel()
    for row in plan['queries']:
        for identity in row['identities']:
            for spelling in identity['graph']['sequences']:
                spelling['sequence']['max_predictions'] = 5
                spelling['sequence']['score_mask'] += [False, False]
    for score in scores:
        score['token_log_probabilities'] += [None, None]
    runtime.validate_scores(plan, scores)
    scores[0]['token_log_probabilities'][-1] = 0
    with pytest.raises(ValueError, match='explicitly unscored'):
        runtime.validate_scores(plan, scores)


def test_scalar_sum_cannot_hide_missing_or_positive_prefix_scores():
    plan, scores = panel()
    scores[0]['token_log_probabilities'][0] = 1
    with pytest.raises(ValueError, match='nonpositive'):
        runtime.validate_scores(plan, scores)
    plan, scores = panel()
    scores[0]['active_predictions'] = 2
    with pytest.raises(ValueError, match='finite complete'):
        runtime.validate_scores(plan, scores)
    plan, scores = panel()
    scores[0]['sum_log_probability'] -= 1
    with pytest.raises(ValueError, match='first-EOS score arithmetic'):
        runtime.validate_scores(plan, scores)


def test_compact_contract_expand_cache_keeps_only_consumed_arrays():
    calls = []
    def expand_sequence(graph, index, vocabulary, helper):
        calls.append((graph['metric_key'], index))
        return {'input_token_ids': [1], 'target_token_ids': [2], 'active_predictions': 1,
            'max_predictions': 1, 'score_mask': [True], 'remaining_heavy': [[7] * 15] * 162}
    expand = runtime.sequence_expander(SimpleNamespace(expand_sequence=expand_sequence), {}, None)
    graph = {'metric_key': 'a', 'sequences': [{'sequence': {'contract_sha256': 'hash'}}]}
    first = expand(graph, 0)
    assert first is expand(graph, 0)
    assert 'remaining_heavy' not in first
    assert calls == [('a', 0)]
    graph2 = copy.deepcopy(graph)
    graph2['metric_key'] = 'b'
    expand(graph2, 0)
    assert calls == [('a', 0), ('b', 0)]


def test_mechanism_can_pass_while_practical_continuation_fails_if_both_arms_harm_U():
    plan, scores = panel()
    truth_values = {'U': -3, 'direct_genuine': -4, 'direct_swap': -7,
        'pooled_genuine': -6, 'pooled_swap': -6}
    for score in scores:
        if score['identity_key'].startswith('t'):
            score['sum_log_probability'] = truth_values[score['view']]
            score['token_log_probabilities'] = [score['sum_log_probability'] / 3] * 3
    result = runtime.readout(plan, scores)
    assert result['prospective_primary_gate'] is True
    assert result['prospective_practical_continuation_gate'] is False
    assert result['roles']['evaluation']['direct_minus_U'] == {'mean': -1, 'median': -1, 'min': -1, 'max': -1, 'positive': 0}
    assert result['roles']['evaluation']['pooled_minus_U']['mean'] == -3


def test_complete_generator_config_checks_more_than_condition_dimensions():
    expected = {'d': 512, 'd_embed': 512, 'cond_tokens': 4, 'layers': 8, 'max_len': 162}
    runtime.validate_generator_config(copy.deepcopy(expected), expected)
    actual = {**expected, 'layers': 7}
    with pytest.raises(ValueError, match='complete configuration'):
        runtime.validate_generator_config(actual, expected)


@pytest.mark.parametrize('field', ['gradient_audit', 'inverse_compilation', 'runtime_inventory_sha256', 'zero_offset_parity_scope'])
def test_neural_receipt_audit_rejects_missing_or_corrupted_execution_evidence(field):
    parent = {'sources': {'model': {'runtime_sources': {'source.py': 'hash'}}}}
    receipt = {'revised_protocol': runtime.revised_protocol(),
        'frozen_generator_parameter_audit': {'before': {'parameter': 'bound'}, 'after': {'parameter': 'bound'}},
        'gradient_audit': gradient_audit(),
        'inverse_compilation': {**runtime.OPTIONS, 'dynamic': False},
        'runtime_inventory_sha256': runtime.digest(parent['sources']['model']['runtime_sources']),
        'scientific_addendum': runtime.scientific_addendum(),
        'zero_offset_parity_scope': runtime.scientific_addendum()['zero_offset_parity_scope']}
    runtime.validate_neural_receipt(receipt, parent)
    del receipt[field]
    with pytest.raises(ValueError):
        runtime.validate_neural_receipt(receipt, parent)


def test_selection_route_comparison_uses_selected_epoch_and_full128_identity_mean():
    plan, scores = panel()
    result = runtime.readout(plan, scores)
    history = {arm: {'selection_identity_K4_token_nll': [4, 1, 3]} for arm in ('direct', 'pooled')}
    report = runtime.selection_route_diagnostics(result, history, {'direct': 2, 'pooled': 2})
    assert report['arms']['direct']['selected_epoch_factorized_token_nll'] == 1
    assert report['arms']['direct']['final_factorized_token_nll'] == 2
    assert report['arms']['direct']['final_minus_selector'] == 1


def test_zero_offset_diagnostic_reports_memory_error_and_publishes_before_failure(tmp_path):
    original = np.array([[0, 1, -2]], dtype=np.float32)
    adapted = np.array([[0, 1.5, -1]], dtype=np.float32)
    mask = np.array([[True, True, True]])
    report = runtime.zero_offset_memory_diagnostics(original, adapted, mask, mask)
    assert report['gate_mask_exact'] is True
    assert report['gate_memory_exact'] is False
    assert report['memory_different_count'] == 2
    assert report['memory_error']['max_abs'] == 1
    assert report['memory_error']['rms'] == pytest.approx(np.sqrt(1.25 / 3))
    assert report['memory_error']['both_zero_pairs'] == 1
    assert report['memory_error']['symmetric_relative_max'] == 0.5
    output = tmp_path / 'audit.json'
    with pytest.raises(ValueError, match='mask_exact=True, memory_exact=False'):
        runtime.enforce_zero_offset_audit(output, report)
    assert runtime.read(output) == report


def test_zero_offset_exact_zero_diagnostic_has_finite_zero_relative_error(tmp_path):
    zero, mask = np.zeros((2, 3)), np.ones((2, 3), dtype=bool)
    report = runtime.zero_offset_memory_diagnostics(zero, zero.copy(), mask, mask)
    assert report['memory_error']['symmetric_relative_max'] == 0
    assert report['memory_error']['symmetric_relative_rms'] == 0
    assert report['memory_error']['both_zero_pairs'] == 6
    runtime.enforce_zero_offset_audit(tmp_path / 'audit.json', report)


def test_zero_offset_mask_failure_is_distinguished_from_equal_memories(tmp_path):
    memory = np.ones((1, 2))
    report = runtime.zero_offset_memory_diagnostics(memory, memory, np.array([[True, False]]), np.array([[True, True]]))
    assert report['memory_different_count'] == 0
    assert report['mask_different_count'] == 1
    with pytest.raises(ValueError, match='mask_exact=False, memory_exact=True'):
        runtime.enforce_zero_offset_audit(tmp_path / 'audit.json', report)


def test_zero_offset_nonfinite_and_shape_errors_remain_JSON_serializable(tmp_path):
    report = runtime.zero_offset_memory_diagnostics(np.array([np.nan, 0, np.inf]), np.array([0, 2, np.inf]), [True], [True])
    assert report['finite']['original_nonfinite_count'] == 2
    assert report['memory_error']['finite_pairs'] == 1
    assert report['memory_error']['symmetric_relative_max'] == 1
    with pytest.raises(ValueError):
        runtime.enforce_zero_offset_audit(tmp_path / 'nonfinite.json', report)
    assert runtime.read(tmp_path / 'nonfinite.json') == report
    report = runtime.zero_offset_memory_diagnostics(np.zeros((2, 2)), np.zeros((1, 2)), [True], [True, True])
    assert report['memory_error']['max_abs'] is None
    assert report['memory_different_count'] is None
    assert report['mask_different_count'] is None
    with pytest.raises(ValueError):
        runtime.enforce_zero_offset_audit(tmp_path / 'shape.json', report)


def gradient_audit():
    return {arm: {'frozen_generator_gradients': 0, 'connector_nonzero_finite': True,
        'parameters': {'upstream': {'present': True, 'finite': True, 'nonzero_count': 0, 'max_abs': 0},
            'output': {'present': True, 'finite': True, 'nonzero_count': 3, 'max_abs': 0.5}}}
        for arm in ('direct', 'pooled')}


def test_first_backward_allows_zero_upstream_but_requires_both_arms_and_nonzero_aggregate():
    runtime.validate_gradient_audit(gradient_audit())
    for mutation in ('missing_arm', 'all_zero', 'nonfinite', 'generator_gradient'):
        audit = gradient_audit()
        if mutation == 'missing_arm':
            del audit['pooled']
        elif mutation == 'all_zero':
            audit['pooled']['parameters']['output']['nonzero_count'] = 0
        elif mutation == 'nonfinite':
            audit['pooled']['parameters']['upstream']['finite'] = False
        else:
            audit['pooled']['frozen_generator_gradients'] = 1
        with pytest.raises(ValueError):
            runtime.validate_gradient_audit(audit)


def test_original_export_requires_all22_exact_batches_even_last_feature():
    # Generated metadata exercises the export contract without a local historical
    # result packet. These hashes identify synthetic batch/feature labels only.
    expected = [{'start_qid': start, 'queries': 64,
                 'feature_bytes_sha256': {name: runtime.digest({'synthetic_batch': start, 'feature': name})
                                          for name in ('u', 'raw_condition', 'peak_states', 'peak_mask')}}
                for start in range(0, 1408, 64)]
    runtime.validate_export_audit(copy.deepcopy(expected), expected)
    for mutation in ('last_feature', 'row_order', 'short', 'missing_key', 'short_hash'):
        actual = copy.deepcopy(expected)
        if mutation == 'last_feature':
            actual[-1]['feature_bytes_sha256']['peak_states'] = '0' * 64
        elif mutation == 'row_order':
            actual[0], actual[1] = actual[1], actual[0]
        elif mutation == 'short':
            actual.pop()
        elif mutation == 'short_hash':
            actual[-1]['feature_bytes_sha256']['peak_mask'] = 'short'
        else:
            del actual[-1]['feature_bytes_sha256']['peak_mask']
        with pytest.raises(ValueError, match='complete22batch'):
            runtime.validate_export_audit(actual, expected)
        if mutation != 'last_feature':
            with pytest.raises(ValueError, match='complete22batch'):
                runtime.validate_export_audit(actual, actual)


def test_new_budget_preserves_single_attempt_and_full_scientific_exposure():
    protocol = runtime.revised_protocol()
    assert protocol['budget'] == {'total_wall_cap_seconds': 900, 'external_group_guard_seconds': 890,
        'max_attempts': 1, 'max_parallel_runs': 1, 'priority': 0,
        'startup_failures_count': True, 'retry_or_budget_reset': False}
    assert protocol['exposure'] == {'epochs_per_arm': 12, 'updates_per_arm': 192, 'batch_size': 64}
    assert set(runtime.CONSUMED_JOBS) == {13934, 14081, 14085, 14094, 14095, 14112, 14116, 14179}


def test_policy_witness_requires_explicit_before_and_after_same_libdevice():
    witness = {'before': {'emulate_precision_casts': False, 'eager_numerics_use_pytorch_libdevice': False},
        'active': {'emulate_precision_casts': True, 'eager_numerics_use_pytorch_libdevice': False}}
    runtime.validate_policy_witness(witness)
    for mutated in (
        {**witness, 'before': witness['active']},
        {**witness, 'active': {**witness['active'], 'eager_numerics_use_pytorch_libdevice': True}},
        {**witness, 'active': {'emulate_precision_casts': True}},
        {**witness, 'active': {**witness['active'], 'emulate_precision_casts': 1}},
    ):
        with pytest.raises(ValueError, match='policy witness'):
            runtime.validate_policy_witness(mutated)


def test_memory_admission_replay_rejects_nonfinite_wrong_owner_and_dtype():
    memory = np.zeros((64, 5, 512), dtype=np.float32)
    mask = np.ones((64, 5), dtype=bool)
    report = runtime.zero_offset_memory_diagnostics(memory, memory, mask, mask,
        dtypes={'original_memory': 'torch.float32', 'adapted_memory': 'torch.float32',
            'original_mask': 'torch.bool', 'adapted_mask': 'torch.bool'})
    plan = {'roles': {'train': list(range(1024))}}
    report.update({'arm': 'direct', 'qids': list(range(64)), 'queued_job_id': 14200,
        'execution_request_file_sha256': 'request', 'plan_file_sha256': 'plan'})
    runtime.validate_memory_audit(report, 'direct', plan, 14200, 'request', 'plan')
    for field in ('finite', 'dtypes', 'qids', 'gate_memory_exact'):
        mutated = copy.deepcopy(report)
        if field == 'finite':
            mutated[field]['original_nonfinite_count'] = 1
        elif field == 'dtypes':
            mutated[field]['adapted_memory'] = 'torch.bfloat16'
        elif field == 'qids':
            mutated[field] = list(range(1, 65))
        else:
            mutated[field] = False
        with pytest.raises(ValueError, match='memory admission'):
            runtime.validate_memory_audit(mutated, 'direct', plan, 14200, 'request', 'plan')
