import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest


def adapter():
    path = Path(__file__).resolve().parents[1] / 'scripts/v13/baseline_adapter.py'
    spec = importlib.util.spec_from_file_location('v13_baseline_adapter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def base_row():
    return pl.DataFrame({'qid': [7], 'ik14': ['known'], 'smiles': ['CCO'], 'formula': ['C2H6O'],
                         'mono': [46.04186], 'query_mass': [46.0419], 'is_true': [False],
                         'generated': [False], 'learned_generated': [False], 'generator_logp': [None],
                         'generator_rank': [None]},
                        schema_overrides={'qid': pl.UInt32, 'generator_logp': pl.Float64,
                                          'generator_rank': pl.UInt32})


def test_augmentation_preserves_measured_mass_and_requires_mass_window():
    module = adapter()
    truth = {'key': 'truth_key', 'query_mass': 46.0419, 'mass': 123.0}
    products = pl.DataFrame({'qid': [7, 7], 'ik14': ['new', 'outside'], 'metric_key': ['truth_key', 'truth_key'],
                             'smiles': ['OCC', 'CCC'], 'formula': ['C2H6O', 'C3H8'], 'mono': [46.04186, 44.0626],
                             'generator_logp': [-2.0, -1.0], 'generator_rank': [2, 1]},
                            schema_overrides={'qid': pl.UInt32})
    out = module.augment(base_row(), products, truth, learned=True)
    assert out['ik14'].to_list() == ['known', 'new']
    assert out['query_mass'].to_list() == [46.0419, 46.0419]
    assert out['is_true'].to_list() == [False, True]
    assert out['learned_generated'].to_list() == [False, True]


def test_collision_keeps_chemistry_and_combines_truth_label():
    module = adapter()
    products = pl.DataFrame({'qid': [7], 'ik14': ['known'], 'metric_key': ['truth_key'], 'smiles': ['OCC'],
                             'formula': ['C2H6O'], 'mono': [46.04186], 'generator_logp': [-2.0], 'generator_rank': [1]},
                            schema_overrides={'qid': pl.UInt32})
    out = module.augment(base_row(), products, {'key': 'truth_key', 'query_mass': 46.0419}, learned=True)
    assert len(out) == 1
    assert out['smiles'][0] == 'CCO'
    assert out['is_true'][0]
    assert out['generator_logp'][0] == -2


def test_rank_wrapper_preserves_cli_arguments_after_separator(monkeypatch):
    import casmi

    module = adapter()
    calls = []
    monkeypatch.setattr(module, 'install_rank_folds', lambda model, queries: None)
    fake = SimpleNamespace(FLAGS=(), SCORES=(), main=lambda: calls.append(sys.argv[:]))
    monkeypatch.setattr(casmi, 'rank', fake, raising=False)
    monkeypatch.setattr(sys, 'argv', ['adapter', 'rank', '--root', '/repo', '--',
                                    '--pool', '/new/pool.parquet', '--out', '/new/ranked.parquet', '--hard-neg', '500'])
    module.main()
    assert calls == [['rank', '--pool', '/new/pool.parquet', '--out', '/new/ranked.parquet', '--hard-neg', '500']]
    assert 'learned_generated' in fake.FLAGS


def test_formula_selection_metadata_binds_only_control_artifacts(tmp_path):
    module = adapter()
    pool = tmp_path / 'control_pool.parquet'
    ranked = tmp_path / 'ranked_control.parquet'
    pl.DataFrame({'qid': [1, 1, 1], 'ik14': ['a', 'b', 'c'], 'formula': ['C2H6O', 'C3H8', 'C2H6O']}).write_parquet(pool)
    pl.DataFrame({'qid': [1, 1, 1], 'ik14': ['a', 'b', 'c'], 'rank_score': [.1, .3, .4]}).write_parquet(ranked)
    target = tmp_path / 'formulas.parquet'
    module.formulas(SimpleNamespace(pool=pool, ranked=ranked, out=target))
    assert pl.read_parquet(target)['formula'].to_list() == ['C2H6O']
    bound = json.loads(target.with_suffix('.json').read_text())
    assert bound['selection_arm'] == 'control'
    assert bound['pool_sha256'] == module.digest(pool)
    assert bound['ranked_sha256'] == module.digest(ranked)


def test_inference_certificate_rejects_changed_numerical_dependency(tmp_path):
    module = adapter()
    checkpoint = tmp_path / 'checkpoint.pt'
    checkpoint.write_bytes(b'weights')
    files = {}
    dependencies = [f'src/casmi/denovo/{name}.py' for name in ('model', 'tokens', 'sample', 'fast_decode', 'data', 'chemistry', 'evaluate')]
    dependencies += ['src/casmi/transformer.py', 'src/casmi/chem.py', 'src/casmi/batchbuf.py']
    for relative in dependencies:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('original')
        files[relative] = module.digest(path)
    cert = tmp_path / 'certificate.json'
    cert.write_text(json.dumps({'checkpoint_sha256': module.digest(checkpoint), 'source_files': files, 'proof_jobs': [123]}))
    (tmp_path / 'src/casmi/denovo/sample.py').write_text('changed decoder')
    with pytest.raises(ValueError, match='inference source certificate mismatch'):
        module.verify_certificate(cert, checkpoint, tmp_path)


def test_inference_proof_requires_actual_checkpoint_and_chemistry_tests(tmp_path, monkeypatch):
    module = adapter()
    checkpoint = tmp_path / 'checkpoint.pt'
    checkpoint.write_bytes(b'weights')
    files = {}
    dependencies = [f'src/casmi/denovo/{name}.py' for name in ('model', 'tokens', 'sample', 'fast_decode', 'data', 'chemistry', 'evaluate')]
    dependencies += ['src/casmi/transformer.py', 'src/casmi/chem.py', 'src/casmi/batchbuf.py']
    for relative in dependencies:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('original')
        files[relative] = module.digest(path)
    certificate = tmp_path / 'certificate.json'
    certificate.write_text(json.dumps({'checkpoint_sha256': module.digest(checkpoint),
                                      'source_files': files, 'proof_jobs': [123]}))
    monkeypatch.setattr(module, 'queue_json', lambda command: {'state': 'succeeded', 'args':
                        ['-m', 'pytest', 'tests/test_denovo_model.py', 'tests/test_denovo_evaluate.py']})
    with pytest.raises(ValueError, match='complete decoder/evaluator test files'):
        module.verify_certificate(certificate, checkpoint, tmp_path)


@pytest.mark.parametrize('changed, message', [({'production_checkpoint_sha256': 'wrong'}, 'selected production checkpoint'),
                                           ({'relative_count': 0}, 'empty and full relative-context'),
                                           ({'positions': 160}, 'all 161 positions'),
                                           ({'cross_key_dtype': 'torch.float32'}, 'BF16 self/cross caches')])
def test_checkpoint_proof_log_rejects_wrong_target_or_incomplete_coverage(changed, message):
    module = adapter()
    none = {'production_checkpoint_sha256': 'selected', 'relative_count': 0, 'positions': 161,
            'key_dtype': 'torch.bfloat16', 'value_dtype': 'torch.bfloat16', 'cross_key_dtype': 'torch.bfloat16'}
    full = {**none, 'relative_count': 8}
    assert module.verify_checkpoint_proof_log(f'{none}\n{full}\n25 passed', 'selected') == [none, full]
    with pytest.raises(ValueError, match=message):
        module.verify_checkpoint_proof_log(f'{none}\n{dict(full, **changed)}\n25 passed', 'selected')


def test_fold_ids_do_not_shift_when_an_arm_has_no_candidates_for_some_queries():
    import numpy as np

    module = adapter()
    universe = np.arange(20)
    full = module.frozen_fold_subset(universe, universe, 5)
    actual = np.array([0, 3, 8, 19])
    np.testing.assert_array_equal(module.frozen_fold_subset(universe, actual, 5), full[actual])
    with pytest.raises(ValueError, match='outside the frozen universe'):
        module.frozen_fold_subset(universe, np.array([20]), 5)


def test_empty_new_inverse_rows_reuse_schema_without_loading_a_model(tmp_path):
    module = adapter()
    old = tmp_path / 'old.parquet'
    pool = tmp_path / 'new.parquet'
    out = tmp_path / 'out.parquet'
    pl.DataFrame({'qid': [1], 'ik14': ['a'], 'inv_mean': [.1]}).write_parquet(old)
    pl.DataFrame(schema={'qid': pl.Int64, 'ik14': pl.String, 'smiles': pl.String}).write_parquet(pool)
    module.inverse_new(SimpleNamespace(pool=pool, old=old, out=out))
    assert pl.read_parquet_schema(out) == pl.read_parquet_schema(old)
    assert len(pl.read_parquet(out)) == 0


def coordinator_module(monkeypatch, name='run_baseline'):
    scripts = Path(__file__).resolve().parents[1] / 'scripts/v13'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('test_v13_' + name, scripts / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def coordinator_args(tmp_path, phase):
    return SimpleNamespace(**{name: tmp_path / name for name in
                             ('out', 'checkpoint', 'generator_source', 'certificate', 'bench',
                              'arrays', 'conditions', 'corpus', 'cache_dir')},
                           sample_batch=4096, stop_after=phase, notify_session=None, retry_stage=[])


@pytest.mark.parametrize('phase, final_stage, status', [
    ('proposal-gate', 'proposal-gate', 'held_after_proposal_gate'),
    ('diagnostic', 'diagnostic-posterior', 'held_after_diagnostic'),
    ('deployment', 'deployment-posterior', 'full_stack_baseline_complete'),
])
def test_coordinator_holds_at_exact_successful_phase_and_resumes(tmp_path, monkeypatch, phase, final_stage, status):
    module = coordinator_module(monkeypatch)
    args = coordinator_args(tmp_path, phase)
    args.out.mkdir()
    submitted = []

    def queue(command):
        submitted.append(command)
        return {'id': len(submitted)}

    monkeypatch.setattr(module.Coordinator, 'queue_json', staticmethod(queue))
    monkeypatch.setattr(module, 'queue_environment', lambda: [])

    def wait(self, name, job):
        self.state['jobs'][name]['outcome'] = {'state': 'succeeded', 'id': job}
        self.persist()

    def generation(self, full=False, formulas=None):
        self.stage('all-0000' if full else 'b1-0000', ['fixed-generation'], source='generator')
        return self.out / ('all_products.parquet' if full else 'b1_products.parquet')

    monkeypatch.setattr(module.Baseline, 'wait', wait)
    monkeypatch.setattr(module.Baseline, 'generation', generation)
    runner = module.Baseline(args)
    runner.execute()
    assert list(runner.state['jobs'])[-1] == final_stage
    assert runner.state['status'] == status
    assert runner.state['completed_phase'] == phase
    assert ('all-0000' in runner.state['jobs']) == (phase == 'deployment')
    if phase == 'proposal-gate':
        assert list(runner.state['jobs']) == ['bindings-0000', 'b1-0000', 'proposal-gate']
    original = json.loads(json.dumps(runner.state['jobs']))
    args.stop_after = 'deployment'
    recovered = module.Baseline(args)
    recovered.execute()
    assert recovered.state['status'] == 'full_stack_baseline_complete'
    assert recovered.state['completed_phase'] == 'deployment'
    for name, job in original.items():
        assert recovered.state['jobs'][name] == job
    assert len([command for command in submitted if command[command.index('--name') + 1] ==
                'v13-baseline-b1-0000']) == 1
    with pytest.raises(ValueError, match='different command/source'):
        recovered.submit('b1-0000', ['changed-generation'], source='generator')
    with pytest.raises(ValueError, match='different command/source'):
        recovered.submit('b1-0000', ['fixed-generation'], source='w1')


def test_launcher_boundary_changes_resume_existing_certificate_binding(tmp_path, monkeypatch):
    module = coordinator_module(monkeypatch, 'start_baseline')
    args = coordinator_args(tmp_path, 'proposal-gate')
    args.proof_job, args.preparation_job = 11, 12
    args.preparation_report = tmp_path / 'preparation_report'
    args.out.mkdir()
    command = [str(module.ROOT / '.venv/bin/python'), str(Path(module.__file__).resolve()),
               *module.arguments(args), '--proof-job', '11', '--preparation-job', '12',
               '--preparation-report', str(args.preparation_report), '--certificate-only']
    binding = {'command': command, 'proof_jobs': [11, 12]}
    marker = args.out / 'launch.json'
    module.save(marker, {'binding': binding, 'certificate_job': 13})
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if 'run_baseline.py' in command[1]:
            phase = command[command.index('--stop-after') + 1]
            module.save(args.out / 'journal.json', {'completed_phase': phase,
                        'status': 'held_after_' + phase.replace('-', '_')})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, 'run', run)
    monkeypatch.setattr(module.Coordinator, 'queue_json', staticmethod(lambda command: {'state': 'succeeded'}))
    for phase in ('proposal-gate', 'diagnostic'):
        monkeypatch.setattr(sys, 'argv', ['start_baseline', *module.arguments(args), '--proof-job', '11',
                            '--preparation-job', '12', '--preparation-report', str(args.preparation_report),
                            '--stop-after', phase])
        module.main()
        state = json.loads(marker.read_text())
        assert state['binding'] == binding
        assert state['certificate_job'] == 13
        assert state['status'] == 'held_after_' + phase.replace('-', '_')
        assert state['completed_phase'] == phase
        assert calls[-1][-2:] == ['--stop-after', phase]


def test_explicit_stop_blocks_recovery_and_submission(tmp_path, monkeypatch):
    module = coordinator_module(monkeypatch)
    args = coordinator_args(tmp_path, 'deployment')
    args.out.mkdir()
    runner = module.Baseline(args)
    (args.out / 'stop_requested.json').write_text('{"reason":"user stopped baseline"}')
    monkeypatch.setattr(module.Coordinator, 'queue_json', staticmethod(
        lambda command: pytest.fail('stopped baseline must not call the queue')))
    with pytest.raises(RuntimeError, match='explicitly stopped'):
        runner.execute()
    with pytest.raises(RuntimeError, match='explicitly stopped'):
        runner.submit('b1-0010', ['generation'], source='generator')
    launcher = coordinator_module(monkeypatch, 'start_baseline')
    monkeypatch.setattr(sys, 'argv', ['start_baseline', *launcher.arguments(args), '--proof-job', '11',
                        '--preparation-job', '12', '--preparation-report', str(tmp_path / 'report')])
    with pytest.raises(RuntimeError, match='explicitly stopped'):
        launcher.main()
