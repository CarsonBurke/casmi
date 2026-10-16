"""New benchmark identity/acquisition contracts and marginal set reach; no models."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/v13/run_alignment_marginal.py'
spec = importlib.util.spec_from_file_location('alignment_marginal', SCRIPT)
marginal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(marginal)


def test_hash_selection_balances_pools_without_support_or_edit_outcome_selection():
    rows = [{'qid': i + 1000, 'metric_key': f'key{i}', 'pool': 'np' if i < 15 else 'pub',
             'cls': 'C3', 'eligible': bool(i % 2), 'generated': bool(i % 3)} for i in range(30)]
    chosen = marginal.select_rows(rows, 'fixed\n')
    changed = [{**r, 'eligible': not r['eligible'], 'generated': not r['generated']} for r in reversed(rows)]
    again = marginal.select_rows(changed, 'fixed\n')
    assert [r['metric_key'] for r in chosen] == [r['metric_key'] for r in again]
    assert len(chosen) == 24
    assert sum(r['pool'] == 'np' for r in chosen) == 12
    assert [r['qid'] for r in chosen] == list(range(24))
    assert all(r['source_qid'] >= 1000 for r in chosen)
    assert all(r['identity_namespace'] == 'alignment-marginal-first3-v1' for r in chosen)


def test_metric_identity_duplicates_rejected_before_selection():
    with pytest.raises(ValueError, match='unique metric identities'):
        marginal.select_rows([{'metric_key': 'same'}, {'metric_key': 'same'}], 'salt')


def test_first3_eligible_recorded_acquisition_order_and_omitted_lineage():
    row = {'qid': 0, 'mol_id': 4, 'spectra': [0, 1, 2, 3, 4], 'eligible': True}
    metadata = {i: {'mol_id': 4, 'adduct_id': 1, 'n_peaks': 3, 'ppm': 0., 'high_res': True} for i in range(5)}
    metadata[0]['n_peaks'] = 1
    cfg = {'min_peaks': 2, 'max_abs_ppm': 20., 'high_res_only': True}
    result, = marginal.acquisition_rows([row], metadata, cfg)
    assert result['all_listed_acquisitions'] == [0, 1, 2, 3, 4]
    assert result['eligible_acquisitions'] == [1, 2, 3, 4]
    assert result['conditioning_acquisitions'] == [1, 2, 3]
    assert result['omitted_eligible_acquisitions'] == [4]
    metadata[2]['mol_id'] = 9
    with pytest.raises(ValueError, match='ownership'):
        marginal.acquisition_rows([row], metadata, cfg)


def test_no_eligible_acquisition_is_explicit_unsupported_not_dropped():
    row = {'qid': 0, 'mol_id': 4, 'spectra': [0], 'eligible': True}
    metadata = {0: {'mol_id': 4, 'adduct_id': -1, 'n_peaks': 3, 'ppm': 0., 'high_res': True}}
    result, = marginal.acquisition_rows([row], metadata, {'min_peaks': 2, 'max_abs_ppm': 20., 'high_res_only': True})
    assert result['supported'] is False
    assert result['conditioning_acquisitions'] == []


def test_float64_first3_mean_omits_fourth_acquisition():
    vectors = np.array([[1., 0.], [1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32)
    row = {'qid': 0, 'supported': True, 'conditioning_acquisitions': [10, 11, 12]}
    result = marginal.aggregate(vectors, [row], [10, 11, 12, 13])[0]
    assert result.dtype == np.float64
    assert np.allclose(result, np.array([2., 1.]) / np.sqrt(5.))


def test_packed_query_masks_keep_separate_universes_across_byte_boundaries():
    masks = np.zeros((2, 19), dtype=bool)
    masks[0, [0, 7, 8, 18]] = True
    masks[1, [1, 8, 15, 16]] = True
    packed = np.packbits(masks, axis=1, bitorder='little')
    selected = np.array([0, 1, 7, 8, 15, 16, 18])
    for q in range(2):
        assert np.array_equal(marginal.packed_keep(packed, q, selected), ~masks[q, selected])
    assert not np.array_equal(marginal.packed_keep(packed, 0, selected), marginal.packed_keep(packed, 1, selected))


def fixture():
    rows = [{'qid': i, 'metric_key': f'k{i}', 'pool': 'np' if i < 2 else 'pub',
             'supported': i != 3, 'edit_truth_present': i in (0, 3)} for i in range(4)]
    hits = {'U': [True, False, True, False], 'A': [False, True, False, False], 'F': [True, False, False, False]}
    outcomes = {(i, arm): {'qid': i, 'metric_key': f'k{i}', 'arm': arm, 'status': 'unsupported' if i == 3 else 'ok',
        'truth_reach128': hits[arm][i], 'elapsed_seconds': 1.} for i in range(4) for arm in marginal.ARMS}
    return rows, outcomes


def test_marginal_reach_counts_set_union_not_standalone_truth_hits():
    rows, outcomes = fixture()
    result = marginal.marginal_summary(rows, outcomes)
    assert result['all']['edit_hits'] == 2
    assert {a: r['union_hits'] for a, r in result['all']['arms'].items()} == {'U': 3, 'A': 3, 'F': 2}
    assert result['all']['paired_marginal']['A-U'] == {'rescues': ['k1'], 'losses': ['k2'], 'net': 0}
    assert result['np']['paired_marginal']['A-U']['net'] == 1
    assert result['pub']['paired_marginal']['A-U']['net'] == -1
    assert result['all']['arms']['A']['marginal_rescues'] == ['k1']
    assert result['all']['paired_marginal']['A-F']['net'] == 1


def test_incomplete_mismatched_and_unsupported_readouts_fail_closed():
    rows, outcomes = fixture()
    del outcomes[1, 'A']
    with pytest.raises(ValueError, match='complete matched'):
        marginal.marginal_summary(rows, outcomes)
    rows, outcomes = fixture()
    outcomes[3, 'A']['truth_reach128'] = True
    with pytest.raises(ValueError, match='support readout differs'):
        marginal.marginal_summary(rows, outcomes)
    rows, outcomes = fixture()
    outcomes[0, 'U']['metric_key'] = 'gate436-key'
    with pytest.raises(ValueError, match='identity/arm'):
        marginal.marginal_summary(rows, outcomes)


def test_export_admission_checks_new_identity_context_and_U_aggregate():
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1
    recipe = {'rows': [{'qid': 17, 'metric_key': 'new-benchmark', 'supported': True}]}
    conditions = {'qid': np.array([17]), **{a: vector[None] for a in marginal.ARMS}}
    contexts = {17: {'metric_key': 'new-benchmark', 'unadapted': vector.tolist()}}
    marginal.validate_export(recipe, conditions, contexts)
    contexts[17]['metric_key'] = 'old-gate-qid17'
    with pytest.raises(ValueError, match='another identity'):
        marginal.validate_export(recipe, conditions, contexts)


def test_source_verification_rejects_changes_before_any_runtime_load(tmp_path):
    path = tmp_path / 'checkpoint'
    path.write_text('source-bound')
    binding = {'model': marginal.bind(path, tmp_path)}
    marginal.verify(tmp_path, binding)
    path.write_text('different same shape')
    with pytest.raises(ValueError, match='changed source'):
        marginal.verify(tmp_path, binding)


def test_same_size_different_bank_or_mask_order_is_rejected(tmp_path):
    production = {'source_roles': {
        'corpus': {'path': 'corpus.parquet', 'sha256': 'bank'},
        **{n: {'sha256': n} for n in ('tokens', 'counts', 'keys')}}}
    arrays = {'rows': 16, 'inputs': {'corpus.parquet': 'bank'},
              'outputs': {n + '.npy': n for n in ('tokens', 'counts', 'keys')}}
    evaluation = {'path': 'queries.parquet', 'sha256': 'queries'}
    benchmark = {'n_b1': 682, 'n_corpus': 16,
        'masks': {'bitorder': 'little', 'rows': 'b1.parquet order', 'columns': 'corpus.parquet order'},
        'inputs': {str(tmp_path / 'corpus.parquet'): 'bank', str(tmp_path / 'queries.parquet'): 'queries'}}
    marginal.validate_mask_bindings(benchmark, production, arrays, tmp_path, evaluation, 682)
    benchmark['inputs'][str(tmp_path / 'corpus.parquet')] = 'different-bank-same-rowcount'
    with pytest.raises(ValueError, match='corpus-order provenance'):
        marginal.validate_mask_bindings(benchmark, production, arrays, tmp_path, evaluation, 682)
    benchmark['inputs'][str(tmp_path / 'corpus.parquet')] = 'bank'
    benchmark['masks']['bitorder'] = 'big'
    with pytest.raises(ValueError, match='corpus-order provenance'):
        marginal.validate_mask_bindings(benchmark, production, arrays, tmp_path, evaluation, 682)
