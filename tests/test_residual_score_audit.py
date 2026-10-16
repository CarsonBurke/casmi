import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('residual_score_audit', Path(__file__).parents[1]
    / 'scripts/experiments/audit_residual_scores.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    query = {'query_id': 'q', 'cell': 'pub/C2', 'evaluation_role': 'dev',
             'truth_key': 'T', 'spectra': [0]}
    base = [{'metric_key': 'T', 'smiles': 'CC', 'action_score': 3., 'supported': True,
             'eligible_acquisitions': 1, 'total_acquisitions': 1},
            {'metric_key': 'R', 'smiles': 'CCC', 'action_score': 1., 'supported': True,
             'eligible_acquisitions': 1, 'total_acquisitions': 1}]
    residual = [{**base[0], 'action_score': 1.}, {**base[1], 'action_score': 4.}]
    return query, base, residual


def test_known_reversal_has_exact_paired_margin_decomposition():
    q, base, residual = fixture()
    result = module.describe(q, base, residual)
    assert result['baseline_correct_overturned']
    assert result['rr25_delta'] == -.5 and result['top1_delta'] == -1
    assert result['centered_residual_to_baseline_std_ratio'] == 2.5
    pair = result['baseline_hardest_rival_pair']
    assert pair['baseline_true_minus_rival'] == 2
    assert pair['residual_true_minus_rival_change'] == -5
    assert pair['final_true_minus_rival'] == -3
    assert pair['baseline_nonnegative_to_final_negative']


def test_common_score_offsets_cannot_change_centered_diagnosis_or_rank():
    q, base, residual = fixture()
    expected = module.describe(q, base, residual)
    translated_base = [{**r, 'action_score': r['action_score'] + 10} for r in base]
    translated_residual = [{**r, 'action_score': r['action_score'] + 110} for r in residual]
    actual = module.describe(q, translated_base, translated_residual)
    assert actual.pop('common_query_offset') - expected.pop('common_query_offset') == 100
    assert actual == expected


def test_missing_truth_retains_zero_denominator_and_has_no_invented_margin():
    q, base, residual = fixture()
    q['truth_key'] = 'ABSENT'
    result = module.describe(q, base, residual)
    assert result['baseline']['rr25'] == result['residual']['rr25'] == 0
    assert result['baseline_hardest_rival_pair'] is None
    aggregate = module.aggregate([result])
    assert aggregate['queries'] == 1
    assert aggregate['missing_or_unsupported_truth_queries'] == ['q']
    assert aggregate['paired_margin_queries'] == 0


def test_support_mismatch_or_nonfinite_supported_score_fails():
    q, base, residual = fixture()
    residual[0]['supported'] = False
    with pytest.raises(ValueError, match='support differs'):
        module.describe(q, base, residual)
    residual[0]['supported'] = True
    residual[0]['action_score'] = float('nan')
    with pytest.raises(ValueError, match='finite/support'):
        module.describe(q, base, residual)


def test_ties_follow_metric_key_and_constant_spreads_remain_undefined():
    q, base, residual = fixture()
    for rows in (base, residual):
        for row in rows:
            row['action_score'] = 1.
    result = module.describe(q, base, residual)
    assert result['baseline']['rr25'] == .5  # R sorts before T.
    assert result['centered_residual_to_baseline_std_ratio'] is None
    assert result['correlation_centered_delta_baseline_score'] is None
    assert module.aggregate([result])['distribution_summaries'][
        'centered_residual_to_baseline_std_ratio']['available_queries'] == 0


def test_changed_upstream_manifest_is_rejected_before_payload_analysis(tmp_path):
    packet = tmp_path / 'packet'
    packet.mkdir()
    manifest = packet / 'manifest.json'
    manifest.write_text('{}')
    report = tmp_path / 'report.json'
    report.write_text(json.dumps({'sources': {str(manifest): 'different original bytes'}}))
    out = tmp_path / 'audit.json'
    with pytest.raises(ValueError, match='upstream population manifest binding'):
        module.audit(report, packet, out)
    assert not out.exists()
