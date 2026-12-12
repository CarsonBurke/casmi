"""CPU algebra and indexing contracts; no neural model executes on CPU."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


EXPORT = module('fcp_peak_export', 'src/casmi/models/forward/transfer.py')
READOUT = module('fcp_static_readout', 'scripts/fcp/transfer_readout.py')
RANK = module('fcp_transfer_rank', 'scripts/fcp/transfer_rank.py')
COORDINATOR = module('fcp_transfer_coordinator', 'scripts/fcp/transfer.py')


def test_export_places_split_acquisitions_and_omits_padding():
    real, positions = EXPORT.peak_positions(np.array([0, 0, 1, 1, 1, 3, 3]), np.array([12, 31]))
    np.testing.assert_array_equal(real, [True, True, True, True, True, False, False])
    np.testing.assert_array_equal(positions, [12, 13, 31, 32, 33])


def test_gate_free_density_removes_gate_not_noise_odds():
    # Tensor calculation only: no ForwardModel construction or execution.
    class Measurement:
        offset_ppm = torch.zeros((1, 2))
        log_sigma_ppm = torch.tensor([np.log(4.)])
        log_sigma_abs = torch.tensor(np.log(.0005))
    batch = {'peak_spec': torch.tensor([0, 0]), 'e_peak': torch.tensor([0]),
             'domain_id': torch.tensor([0]), 'mode': torch.tensor([1]), 'e_mz': torch.tensor([100.]),
             'e_dmz': torch.tensor([0.]), 'row_spec': torch.tensor([0]), 'e_item': torch.tensor([0]),
             'log_range': torch.tensor([np.log(202.)])}
    answers = []
    for gate_logit in (-6., 0., 6.):
        t = torch.tensor([gate_logit])
        out = {'log_noise': torch.nn.functional.logsigmoid(t),
               'log_item': torch.tensor([[np.log(.25)]]) + torch.nn.functional.logsigmoid(-t)}
        answers.append(EXPORT.gate_free_density(out, batch, Measurement()))
    for answer in answers:
        torch.testing.assert_close(answer[:1], answers[0][:1], atol=1e-5, rtol=1e-5)
        assert torch.isneginf(answer[1])
    sigma2 = (4 * 100e-6) ** 2 + .0005 ** 2
    expected = np.log(.25) - .5 * np.log(2 * np.pi * sigma2) + np.log(202.)
    assert answers[0][0].item() == pytest.approx(expected, abs=1e-5)


def test_static_listwise_multi_truth_loss_and_padding_gradients():
    scores = torch.tensor([[1., 2., 3.], [0., 0., 0.]], requires_grad=True)
    truth = torch.tensor([[True, False, True], [False, False, False]])
    valid = torch.tensor([[True, True, True], [False, False, False]])
    loss = READOUT.listwise_loss(scores, truth, valid, torch.tensor([2., 0.]))
    expected = torch.logsumexp(scores[0], 0) - torch.logsumexp(scores[0, [0, 2]], 0)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(scores.grad).all()
    torch.testing.assert_close(scores.grad[1], torch.zeros(3))


def test_nested_readout_excludes_outer_and_recipient_labels():
    folds = np.array([0, 1, 2, 3, 4, 0, 3])
    mask = READOUT.exclusion_sets(folds, outer=0, inner=3)
    np.testing.assert_array_equal(mask, [False, True, True, False, True, False, False])
    np.testing.assert_array_equal(READOUT.exclusion_sets(folds, 0, 0), folds != 0)


def test_descriptors_match_archived_isotope_and_mass_semantics():
    desc = EXPORT.peak_descriptors(np.array([100., 101.0033548]), np.array([10., 2.]), 200., 30., .003)
    np.testing.assert_allclose(desc[:, 0], [.5, .505016774])
    np.testing.assert_allclose(desc[:, 1], [1., .989966452])
    np.testing.assert_allclose(desc[:, 2:], [[1., 0.], [.2, 1.]])


def test_jitter_is_keyed_independent_of_column_or_candidate_order():
    keys = [(1, 'a'), (1, 'b'), (2, 'a')]
    deltas = np.arange(17.)
    expected = RANK.paired_jitter(deltas, keys, 'v2', 'fwd_ll', 3)
    RANK.paired_jitter(deltas, keys, 'query', 'fwd_readout', 3)
    np.testing.assert_array_equal(RANK.paired_jitter(deltas, keys[::-1], 'v2', 'fwd_ll', 3)[::-1], expected)
    np.testing.assert_array_equal(RANK.paired_jitter(deltas, keys, 'v2', 'fwd_ll', 0), np.zeros(3))


def test_peak_placement_rejects_interleaved_or_middle_padding():
    with pytest.raises(ValueError, match='contiguous'):
        EXPORT.peak_positions(np.array([0, 1, 0]), np.array([10, 20]))
    with pytest.raises(ValueError, match='contiguous'):
        EXPORT.peak_positions(np.array([0, 2, 1]), np.array([10, 20]))


def test_frozen_coordinator_verifies_queue_contract_without_live_root(tmp_path):
    executor = tmp_path / 'executor'
    executor.mkdir()
    path = executor / 'coordinator.py'
    path.write_bytes((ROOT / 'scripts/fcp/transfer.py').read_bytes())
    queue_api = executor / 'queue_api.py'
    queue_api.write_text('def verify_data_inputs(base, inputs):\n    assert (base / "bound_data").read_text() == inputs["expected"]\n')
    source = tmp_path / 'neural_source'
    source.mkdir()
    (source / 'bound_data').write_text('frozen')
    folds = tmp_path / 'folds.parquet'
    folds.write_bytes(b'fold-binding')
    protocol = tmp_path / 'protocol.json'
    protocol.write_text('{}')
    manifest = {'out': str(tmp_path), 'fcp_source': str(source), 'data_inputs': {'expected': 'frozen'},
        'inputs': {'protocol': {'path': str(protocol), 'sha256': COORDINATOR.digest(protocol)}},
        'source_hashes': {'executor/queue_api.py': COORDINATOR.digest(queue_api)},
        'fcp_source_hashes': {}, 'runtime_versions': {}, 'folds_sha256': COORDINATOR.digest(folds)}
    frozen = module('frozen_fcp_coordinator_test', path)
    frozen.verify(manifest)
    protocol.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='frozen input changed'):
        frozen.verify(manifest)


def test_execution_plan_has_distinct_frozen_workers_and_one_outer_booster_per_fit(tmp_path):
    inputs = {name: {'path': name} for name in ('pool', 'stage1', 'queries', 'shortlist', 'control_checkpoint', 'query_checkpoint')}
    manifest = {'out': str(tmp_path), 'inputs': inputs, 'fcp_source': str(tmp_path / 'neural'),
        'rank_source': str(tmp_path / 'rank'), 'evidence': {name: {'directory': name, 'scores': name}
            for name in ('v2', 'control', 'query')}}
    planned = list(COORDINATOR.stages(manifest))
    assert len(planned) == 251
    assert sum(name.startswith('rank-') for name, _, _ in planned) == 200
    assert sum('-exclude-' in name for name, _, _ in planned) == 45
    assert planned[0][2][0].endswith('executor/peak_export.py')
    assert planned[-1][0] == 'report'
    assert planned[-1][2][0].endswith('executor/transfer_report.py')


def test_single_outer_rank_port_matches_archived_original_and_cleared_worlds():
    archive = ROOT / 'data/organization/v13-20261011/omni/source'
    if not archive.exists():
        pytest.skip('archived W1 APIs not present')
    # Separate process avoids mixing live and archived casmi package modules.
    code = '''
import importlib.util
import numpy as np
import polars as pl
from pathlib import Path
from casmi import rank
from casmi.eval.report import truth_popularity
def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
root = Path.cwd()
fixture = load(root / 'data/organization/v13-20261011/omni/source/tests/test_rank.py')
worker = load(root / 'scripts/fcp/transfer_rank.py')
candidates, queries = fixture._synthetic(n_q=30, n_c=7)
candidates = candidates.with_columns((pl.col('is_true') & (pl.col('qid') % 2 == 0)).alias('in_coconut'))
params = {'num_threads': 5, 'min_data_in_leaf': 2}
original, cleared, boosters = rank.fit_oof(candidates, queries, folds=5, rounds=8, params=params,
    max_neg=3, hard_neg=2, hard_by='inv_mean', non_np_share=.22)
folds = rank.query_folds(30, 5)
for outer in (0, 3):
    actual, actual_clear, booster = worker.fit_outer(rank, candidates, queries, folds, outer,
        truth_popularity(candidates), rounds=8, params=params, max_neg=3, hard_neg=2, hard_by='inv_mean')
    selected = folds[candidates['qid'].to_numpy()] == outer
    np.testing.assert_allclose(actual[selected], original[selected], rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual_clear[selected], cleared[selected], rtol=0, atol=1e-12)
    assert np.isneginf(actual[~selected]).all()
    # Include stage-1 fallback rows and verify relative ordering under outer-local lifting.
    full = candidates.with_columns(pl.Series('rank_score', np.linspace(-3, 3, candidates.height)),
        pl.Series('rank_score_non_np', np.linspace(-2, 2, candidates.height)))
    short = full['ik14'].to_numpy() != 'K006'
    # The test vectors scored every candidate; select the shortlist positions as real worker inputs.
    baseline = rank.above_stage1(full, short, original[short], cleared[short])
    outer_qids = np.flatnonzero(folds == outer)
    merged = worker.merge_outer(rank, full, short, actual[short], actual_clear[short], outer_qids.tolist())
    assert np.isfinite(merged['rank_score'].to_numpy()).all()
    expected = baseline.filter(pl.col('qid').is_in(pl.Series(outer_qids).implode()))
    for score in ('rank_score', 'rank_score_non_np'):
        assert merged.sort(['qid', score, 'ik14']).select('qid', 'ik14').equals(
            expected.sort(['qid', score, 'ik14']).select('qid', 'ik14'))
'''
    subprocess.run([sys.executable, '-c', code], cwd=ROOT,
        env={**os.environ, 'PYTHONPATH': str(archive / 'src'), 'POLARS_MAX_THREADS': '5'},
        check=True, capture_output=True, text=True, timeout=60)


def test_export_progress_replay_assignments_do_not_double_count(tmp_path):
    import json
    ll = np.lib.format.open_memmap(tmp_path / 'll.npy', mode='w+', dtype=np.float64, shape=(3,))
    ll[:] = np.nan
    progress = tmp_path / 'progress.json'
    EXPORT.checkpoint_progress(progress, [ll], set(), {'frozen': 'inputs'})
    # A crash after data assignment but before progress publication repeats this part.
    positions, values = np.array([0, 1]), np.array([2., 3.])
    ll[positions] = values
    ll.flush()
    assert json.loads(progress.read_text())['completed_parts'] == []
    ll[positions] = values
    ll[2] = 4.
    EXPORT.checkpoint_progress(progress, [ll], {'0:0'}, {'frozen': 'inputs'}, {'0': 1})
    np.testing.assert_array_equal(np.load(tmp_path / 'll.npy'), [2., 3., 4.])
    saved = json.loads(progress.read_text())
    assert saved['completed_parts'] == ['0:0']
    assert saved['part_counts'] == {'0': 1}


def test_export_skips_completed_groups_before_recollation(monkeypatch):
    import casmi.forward.train
    class Shape:
        def limits(self):
            return np.ones(9, np.int64)
    class Collator:
        shape = Shape()
    seen = []
    def collate(collator, items):
        seen.append(items[0][0].index)
        return [(items, {'n_spectra': len(items[0][1])})]
    monkeypatch.setattr(casmi.forward.train, 'collate_fitting', collate)
    packed = EXPORT.PackedPeaks(object(), Collator(), [(0, 7, [1]), (1, 9, [3, 4])],
        np.ones((2, 9), np.int64), [np.array([5]), np.array([10, 14])],
        [np.array([20]), np.array([30, 31])], completed_parts={'0:0'}, completed_groups={0})
    rows = list(packed)
    assert seen == [9]
    assert len(rows) == 1
    assert rows[0]['part_key'] == '1:0'
    assert rows[0]['part_count'] == 1
    np.testing.assert_array_equal(rows[0]['spectrum_position'], [30, 31])
    np.testing.assert_array_equal(rows[0]['base'], [10, 14])


def test_export_rejects_same_size_candidate_cache_mutation(tmp_path):
    import json
    smiles = tmp_path / 'smiles.parquet'
    smiles.write_bytes(b'bound-mapping')
    payload = tmp_path / 'status.npy'
    payload.write_bytes(b'original-array')
    stat = payload.stat()
    metadata = {'status': 'complete', 'smiles_sha256': EXPORT.file_hash(smiles),
        'files': {'status.npy': {'sha256': EXPORT.file_hash(payload), 'size': stat.st_size,
                                'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}}}
    manifest = tmp_path / 'transfer_cache.json'
    manifest.write_text(json.dumps(metadata))
    (tmp_path / 'COMPLETED').write_text(EXPORT.file_hash(manifest) + '\n')
    EXPORT.verify_candidate_cache(tmp_path)
    payload.write_bytes(b'modified-array')
    os.utime(payload, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000))
    assert payload.stat().st_size == stat.st_size
    with pytest.raises(ValueError, match='payload metadata changed'):
        EXPORT.verify_candidate_cache(tmp_path)


def test_transfer_exact_random_ties_cross_cutoff_and_top1_probabilities():
    import polars as pl
    rows = [{'qid': 0, 'is_true': False, 'score': 2.} for _ in range(24)]
    rows += [{'qid': 0, 'is_true': True, 'score': 1.},
             {'qid': 0, 'is_true': False, 'score': 1.}, {'qid': 0, 'is_true': False, 'score': 1.}]
    rows += [{'qid': 1, 'is_true': True, 'score': 3.}, {'qid': 1, 'is_true': False, 'score': 3.},
             {'qid': 1, 'is_true': False, 'score': 3.}]
    metric = RANK.exact_query_metrics(pl.DataFrame(rows), 'score', 'default')
    assert metric['rr_default'][0] == pytest.approx(1 / 75)
    assert metric['rank_default'][0] == 26  # reciprocal midrank would incorrectly return zero
    assert metric['top1_default'][0] == 0
    assert metric['rr_default'][1] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    assert metric['top1_default'][1] == pytest.approx(1 / 3)


def test_exact_metric_missing_truth_and_all_inf_status_are_explicit():
    import polars as pl
    frame = pl.DataFrame({'qid': [0, 0, 1, 1, 1], 'is_true': [False, False, True, False, False],
                          'score': [1., 0., -np.inf, -np.inf, -np.inf]})
    metric = RANK.exact_query_metrics(frame, 'score', 'default')
    assert metric['rr_default'][0] == metric['top1_default'][0] == 0
    assert metric['missing_truth_default'].to_list() == [True, False]
    assert metric['all_scores_negative_inf_default'].to_list() == [False, True]
    assert metric['truth_score_nonfinite_default'].to_list() == [False, True]
    assert metric['rr_default'][1] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    assert metric['top1_default'][1] == pytest.approx(1 / 3)


HISTORICAL_QUERY_RR = ROOT / 'data/tmp/fcp_transfer/w1_source/src/casmi/studies/query_rr.py'


@pytest.mark.parametrize('source', [
    Path('src/casmi/lab/studies/query_rr.py'),
    pytest.param(HISTORICAL_QUERY_RR, marks=pytest.mark.skipif(
        not HISTORICAL_QUERY_RR.exists(), reason='optional archived W1 calibration source not present')),
], ids=['maintained-calibration', 'historical-calibration'])
def test_transfer_random_tie_rr_matches_calibration_per_query(source):
    import polars as pl
    # Imports use current casmi only for constants; expected_rr/per_query are pure NumPy.
    calibration = module('fcp_calibration_query_rr', source)
    rng = np.random.default_rng(713)
    qids = np.repeat(np.arange(19), 11)
    truth = np.zeros(len(qids), bool)
    truth[np.arange(0, len(qids), 11)] = True
    truth[::22] = False  # absent truths must retain the all-query zero denominator
    scores = rng.integers(-2, 3, len(qids)).astype(float)
    scores[::13] = np.nan
    starts = np.arange(0, len(qids), 11)
    expected = np.nan_to_num(calibration.per_query(starts, truth, scores), nan=0.)
    actual = RANK.exact_query_metrics(pl.DataFrame({'qid': qids, 'is_true': truth, 'score': scores}), 'score', 'default')
    np.testing.assert_allclose(actual['rr_default'], expected, rtol=0, atol=0)
