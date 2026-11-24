"""Fail-closed capacity and measured production feasibility decision gates."""
import hashlib
import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/run.py'
SPEC = importlib.util.spec_from_file_location('inverse_driver', MODULE)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


@pytest.mark.parametrize('directory,label', [('packed_v2', 'inverse-packed'), ('another_contrast', 'inverse-alternatives')])
def test_prefreeze_submission_names_project_experiment_and_stage(tmp_path, monkeypatch, directory, label):
    out = tmp_path / directory
    out.mkdir()
    # Isolate the orchestration boundary: no snapshot is copied and no job runs.
    (out / 'source_ready.json').touch()
    (out / 'feasibility_source.json').touch()
    snapshot = out / 'feasibility_snapshot'
    training, protocol = capacity_fixture()
    training['upstream_protocol_sha256'] = 'digest'
    protocol.update(status='ready', inputs={'runs/inverse/v3_frag/config.json': {'sha256': 'digest'}})
    training['source_sha256'] = dict.fromkeys(driver.SUPPORT_PATHS, 'digest')
    protocol['executing_source_hashes'] = training['source_sha256']
    ready = {'status': 'ready', 'snapshot': str(out / 'reviewed'), 'source_hashes': {
        'src/casmi/inverse/score.py': 'digest', 'scripts/inverse_architecture/acquisitions.py': 'digest'}}
    values = {
        out / 'protocol.json': protocol,
        out / 'training_capacity/report.json': training,
        out / 'source_ready.json': ready,
        driver.ROOT / 'runs/inverse/v3_frag/config.json': {},
        out / 'feasibility_source.json': {'file_sha256': {}},
    }
    monkeypatch.setattr(driver, 'read', lambda path: values[path])
    monkeypatch.setattr(driver, 'file_digest', lambda _path: 'digest')
    monkeypatch.setattr(sys, 'argv', ['run.py', '--out', str(out), '--experiment-name', label, '--memory', '6G'])
    terminal = json.dumps({'state': 'succeeded', 'attempts': [{'exitCode': 0}]})
    monkeypatch.setattr(driver.subprocess, 'check_output', lambda *_args, **_kwargs: terminal)
    submitted = []

    class SubmissionIntercepted(Exception):
        pass

    def intercept(command, **_kwargs):
        assert command[:3] == ['mlq', 'submit', '--json']
        submitted.append(command)
        raise SubmissionIntercepted

    monkeypatch.setattr(driver.subprocess, 'run', intercept)
    with pytest.raises(SubmissionIntercepted):
        driver.main()

    [command] = submitted
    identity = hashlib.sha256(str(out).encode()).hexdigest()[:16]
    assert command[command.index('--name') + 1] == f'casmi-{label}-frozen-correctness'
    assert command[command.index('--idempotency-key') + 1] == f'inverse-architecture:{identity}:frozen-correctness'
    assert command[command.index('--cwd') + 1] == str(snapshot)
    assert command[command.index('--memory') + 1] == '6G'
    assert '--priority' not in command
    assert not (out / 'experiment.json').exists()
    assert json.loads((out / 'run_state.json').read_text())['experiment_name'] == label


def test_restart_rejects_changed_readable_name_before_submitting(tmp_path, monkeypatch):
    journal = tmp_path / 'run_state.json'
    original = json.dumps({'jobs': {}, 'version': 1, 'experiment_name': 'inverse-packed'})
    journal.write_text(original)
    monkeypatch.setattr(sys, 'argv', ['run.py', '--out', str(tmp_path), '--experiment-name', 'different-study'])
    monkeypatch.setattr(driver.subprocess, 'run', lambda *_args, **_kwargs: pytest.fail('submitted a job'))
    with pytest.raises(ValueError, match='restart experiment name'):
        driver.main()
    assert journal.read_text() == original


def test_coordinator_without_memory_refuses_before_waiting_or_submitting(tmp_path, monkeypatch):
    # mlq caps and charges a job queued without --memory at its 24G default, which holds every start on the host.
    monkeypatch.setattr(sys, 'argv', ['run.py', '--out', str(tmp_path), '--experiment-name', 'inverse-packed'])
    monkeypatch.setattr(driver.subprocess, 'check_output', lambda *_args, **_kwargs: pytest.fail('waited on a job'))
    monkeypatch.setattr(driver.subprocess, 'run', lambda *_args, **_kwargs: pytest.fail('submitted a job'))
    with pytest.raises(SystemExit, match="declare 'memory'"):
        driver.main()
    assert not (tmp_path / 'run_state.json').exists()


def capacity_fixture():
    report = {'pairs': 1000, 'alternatives': 10000, 'capacities': {}}
    for capacity, retained, overflow in ((128, .98, .02), (256, .997, .006), (512, 1., 0.)):
        report['capacities'][str(capacity)] = {'retained_explanation_fraction': retained,
            'overflow_fraction': overflow, 'overflow_pairs': int(1000 * overflow)}
    return {'status': 'ready', 'plans': 256, 'all': report}, {'fragment_audit': {'capacity': deepcopy(report)}}


def test_smallest_capacity_passing_both_populations():
    training, protocol = capacity_fixture()
    assert driver.capacity_choice(training, protocol)['capacity'] == 256
    protocol['fragment_audit']['capacity']['capacities']['256']['retained_explanation_fraction'] = .99
    assert driver.capacity_choice(training, protocol)['capacity'] == 512


def test_capacity_failure_requests_redesign_without_training():
    training, protocol = capacity_fixture()
    protocol['fragment_audit']['capacity']['capacities']['512']['overflow_fraction'] = .1
    protocol['fragment_audit']['capacity']['capacities']['256']['overflow_fraction'] = .1
    assert driver.capacity_choice(training, protocol)['status'] == 'redesign_required'
    training['plans'] = 255
    with pytest.raises(ValueError, match='256-plan'):
        driver.capacity_choice(training, protocol)


def profile_fixture():
    cfg = {'model': {'fragment_alternatives': 0}, 'epochs': 7, 'run_dir': 'control'}
    base = {'config': cfg, 'source_hashes': {'src/a.py': 'abc'}, 'benchmark_sha256': 'abc',
        'protocol_sha256': 'protocol', 'runtime_versions': {'torch': 't'}, 'gpu_name': 'gpu',
        'shape': {'spectra': 256, 'fragment_alternatives': 0}, 'data_inputs': {},
        'training_total_steps': 10000, 'training_steps_per_epoch': 1000, 'ranking_evaluations': 7,
        'finite_parameters': True, 'finite_gradients': True, 'finite_train_statistics': True, 'useful_gradients': True,
        'resident_wall_ms_per_step': 100., 'production_wall_ms_per_step': 100., 'ranking_steady_seconds': 30., 'full_recipe_estimated_seconds': 10000.}
    treatment = deepcopy(base)
    treatment['config']['model']['fragment_alternatives'] = 256
    treatment['config']['run_dir'] = 'treatment'
    treatment['shape']['fragment_alternatives'] = 256
    treatment['alternatives_coverage'] = {'full_explanations': 10000, 'explanation_coverage': .997,
                                         'full_pair_coverage': .994}
    return base, treatment


def test_feasibility_gates_cost_coverage_and_useful_gradients():
    base, treatment = profile_fixture()
    assert driver.feasibility(base, treatment, 256)['passes']
    treatment['ranking_steady_seconds'] = 46.
    assert not driver.feasibility(base, treatment, 256)['passes']
    treatment['ranking_steady_seconds'] = 30.
    treatment['alternatives_coverage']['full_pair_coverage'] = .98
    assert not driver.feasibility(base, treatment, 256)['passes']
    treatment['useful_gradients'] = False
    with pytest.raises(ValueError, match='useful_gradients'):
        driver.feasibility(base, treatment, 256)


def test_feasibility_rejects_changed_recipe_and_missing_immutable_inputs():
    base, treatment = profile_fixture()
    treatment['config']['epochs'] = 6
    with pytest.raises(ValueError, match='recipes'):
        driver.feasibility(base, treatment, 256)
    treatment['config']['epochs'] = 7
    base['data_inputs']['data/corpus/fp/idx.npy'] = {'sha256': 'bytes'}
    with pytest.raises(ValueError, match='immutable training inputs'):
        driver.feasibility(base, treatment, 256)


def test_feasibility_allows_only_declared_added_index_parts():
    base, treatment = profile_fixture()
    key = 'data/cache/rdkit-v/fp/index/part-2.parquet'
    treatment['data_inputs'][key] = {'sha256': 'new', 'append_only_collection_part': True}
    assert driver.feasibility(base, treatment, 256)['passes']
    treatment['data_inputs'][key]['append_only_collection_part'] = False
    with pytest.raises(ValueError, match='declared added'):
        driver.feasibility(base, treatment, 256)
    treatment['data_inputs'][key]['append_only_collection_part'] = True
    base['data_inputs'][key] = {'sha256': 'old', 'append_only_collection_part': True}
    with pytest.raises(ValueError, match='immutable data input'):
        driver.feasibility(base, treatment, 256)


def test_feasibility_rejects_wrong_runtime_or_nonfinite_cost():
    base, treatment = profile_fixture()
    treatment['runtime_versions']['torch'] = 'other'
    with pytest.raises(ValueError, match='runtime_versions'):
        driver.feasibility(base, treatment, 256)
    treatment['runtime_versions'] = deepcopy(base['runtime_versions'])
    treatment['full_recipe_estimated_seconds'] = float('nan')
    with pytest.raises(ValueError, match='measured cost'):
        driver.feasibility(base, treatment, 256)


def development_fixture(tmp_path):
    import json

    import numpy as np
    import polars as pl

    from casmi.forward.ranking import query_ranks
    queries = pl.DataFrame({'qid': [1, 2, 3, 4], 'cell': ['npC2', 'npC3', 'pubC2', 'pubC3'],
                            'metric_key': ['a', 'b', 'c', 'd'], 'formula': ['C2H6O'] * 4})
    qpath = tmp_path / 'queries.parquet'
    queries.write_parquet(qpath)
    records = [{'qid': qid, 'metric_key': truth, 'formula': 'C2H6O'}
               for qid, truth in zip([1, 2, 3, 4], ['a', 'b', 'c', 'd'], strict=True)]
    records += [{'qid': qid, 'metric_key': f'wrong{qid}_{n}', 'formula': 'C2H6O'}
                for qid in range(1, 5) for n in range(26 if qid == 4 else 1)]
    candidates = pl.DataFrame(records)
    ctl = np.array([1., 3., np.nan, 0.] + [2., 2., 2.] + list(np.arange(1., 27.)))
    alt = ctl.copy()
    alt[0] = 3.
    alt[2] = 1.
    for name, scores in (('control', ctl), ('alternatives', alt)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / 'best_metrics.json').write_text(json.dumps({'step': 1000, 'weights': 'ema'}))
        query_ranks(queries, candidates, scores).write_parquet(folder / 'best_ranks.parquet')
        candidates.with_columns(pl.Series('joint_mean', scores)).write_parquet(folder / 'best_scores.parquet')
    ambiguity = pl.DataFrame({'qid': [1, 2, 3], 'truth': [True] * 3,
                              'ambiguous_peaks': [0, 1, 3], 'matched_peaks': [10, 20, 10]})
    apath = tmp_path / 'ambiguity.parquet'
    ambiguity.write_parquet(apath)
    return tmp_path / 'control', tmp_path / 'alternatives', qpath, apath


def test_development_reports_paired_top1_margins_and_ambiguity(tmp_path):
    control, treatment, queries, ambiguity = development_fixture(tmp_path)
    report = driver.development_summary(control, treatment, queries, ambiguity)
    assert report['macro_delta_mrr25'] == .25
    assert report['macro_delta_top1'] == .25
    assert report['paired_top1_90pct_interval'] == [.25, .25]
    assert report['cells']['npC2']['paired_molecule_cluster_90pct_interval'] == [.5, .5]
    assert report['continuation_passes']
    margins = {(row['qid'], row['arm']): row['margin'] for row in report['same_formula_margins']}
    assert margins[(1, 'control')] == -1.
    assert margins[(1, 'alternatives')] == 1.
    assert margins[(3, 'control')] is None
    assert {r['ambiguity_stratum'] for r in report['ambiguity_strata']['cells']} == {'zero', '(0,.1]', '>.1', 'unmeasured'}


def test_development_rejects_mismatched_query_population(tmp_path):
    import polars as pl
    control, treatment, queries, _ = development_fixture(tmp_path)
    path = treatment / 'best_ranks.parquet'
    pl.read_parquet(path).head(3).write_parquet(path)
    with pytest.raises(ValueError, match='unmatched query populations'):
        driver.development_summary(control, treatment, queries)


def test_reviewed_snapshot_is_immutable_despite_later_live_changes(tmp_path):
    root, out = tmp_path / 'live', tmp_path / 'experiment'
    root.mkdir()
    out.mkdir()
    for folder in ('src', 'scripts', 'tests', 'data', 'runs', '.venv'):
        (root / folder).mkdir()
    source = root / 'src/model.py'
    source.write_text('reviewed = True\n')
    (root / 'pyproject.toml').write_text('[project]\nname = "test"\n')
    marker = driver.mark_source_ready(root, out)
    reviewed = Path(marker['snapshot'])
    assert (reviewed / 'src/model.py').read_text() == 'reviewed = True\n'
    assert (reviewed / 'data').resolve() == root / 'data'
    source.write_text('live_changed = True\n')
    assert driver.mark_source_ready(root, out) == marker
    (reviewed / 'src/model.py').write_text('tampered = True\n')
    with pytest.raises(ValueError, match='ready snapshot changed'):
        driver.mark_source_ready(root, out)


def test_capacity_source_guard_checks_only_support_paths(tmp_path):
    from casmi.inverse.provenance import file_digest
    hashes = {}
    for relative in driver.SUPPORT_PATHS:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('audited support\n')
        hashes[relative] = file_digest(path)
    training = {'source_sha256': hashes.copy()}
    protocol = {'executing_source_hashes': hashes.copy()}
    unrelated = tmp_path / 'src/casmi/inverse/model.py'
    unrelated.write_text('new evidence model\n')
    driver.verify_support_bindings(training, protocol, tmp_path)
    (tmp_path / driver.SUPPORT_PATHS[1]).write_text('changed matching support\n')
    with pytest.raises(driver.SupportChanged, match='new capacity audit required'):
        driver.verify_support_bindings(training, protocol, tmp_path)


def test_realized_cost_counts_all_sessions_without_queue_wait():
    journal = {'jobs': [{'arm': arm, 'terminal': {'attempts': [
        {'createdAt': start, 'finishedAt': finish}]}}
        for arm, start, finish in [('control', 1000, 11000), ('control', 90000, 100000),
                                   ('alternatives', 300000, 328000)]]}
    states = {arm: {'step': 100} for arm in ('control', 'alternatives')}
    result = driver.realized_training_cost(journal, states)
    assert result['wall_seconds'] == {'control': 20., 'alternatives': 28.}
    assert result['total_wall_ratio'] == pytest.approx(1.4)
    assert result['cost_passes'] is True
    states['alternatives']['step'] = 50
    assert driver.realized_training_cost(journal, states)['cost_passes'] is None
