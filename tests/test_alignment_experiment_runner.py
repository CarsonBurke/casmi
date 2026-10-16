"""Stage orchestration and immutable bindings; no model or GPU execution."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/v13/run_alignment_experiment.py'
spec = importlib.util.spec_from_file_location('alignment_experiment_runner', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def experiment(tmp_path):
    runtime = tmp_path / 'frozen'
    (runtime / 'src/casmi').mkdir(parents=True)
    source = runtime / 'src/casmi/__init__.py'
    source.write_text('# frozen\n')
    (tmp_path / 'recipe.json').write_text('{}')
    packet = runtime / 'packet.json'
    packet.write_text(json.dumps({'status': 'blocked_missing_training_embeddings',
        'runtime_sources': {'src/casmi/__init__.py': runner.digest(source)},
        'data_files': {'recipe': {'path': 'recipe.json', 'sha256': runner.digest(tmp_path / 'recipe.json')}}}))
    return runner.Experiment(tmp_path, packet, tmp_path / 'experiment')


def complete(run, stage, outputs):
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('immutable result')
    runner.publish(run.receipt_path(stage), {'stage': stage, 'binding': run.binding,
        'dependencies': {s: run.bind(run.receipt_path(s)) for s in runner.DEPENDENCIES[stage]},
        'outputs': {run.bind(p)['path']: runner.digest(p) for p in outputs}})


def test_default_inventory_never_executes_or_creates_output(tmp_path, monkeypatch):
    run = experiment(tmp_path)
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **k: pytest.fail('executed'))
    receipt = run.run('export')
    assert receipt['status'] == 'ready'
    assert str(run.runtime / 'src') in receipt['command']
    assert 'casmi.denovo.alignment_export' in receipt['command']
    assert not run.out.exists()
    assert run.run('production') == {'stage': 'production', 'status': 'blocked', 'requires': 'train-A'}


def test_changed_frozen_source_rejected_before_execution(tmp_path):
    run = experiment(tmp_path)
    (run.runtime / 'src/casmi/__init__.py').write_text('changed')
    with pytest.raises(ValueError, match='runtime changed'):
        run.run('export', execute=True)


def test_success_record_reused_and_output_tampering_rejected(tmp_path, monkeypatch):
    run = experiment(tmp_path)
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        (run.out / 'paired').mkdir()
        (run.out / 'paired/embedding_provenance.json').write_text('{}')

    monkeypatch.setattr(runner.subprocess, 'run', execute)
    assert run.run('export', execute=True)['status'] == 'completed'
    assert run.run('export', execute=True)['status'] == 'verified_completed'
    assert len(calls) == 1
    (run.out / 'paired/embedding_provenance.json').write_text('changed')
    with pytest.raises(ValueError, match='output changed'):
        run.run('export')


def test_failed_subprocess_does_not_publish_completion(tmp_path, monkeypatch):
    run = experiment(tmp_path)

    def execute(*args, **kwargs):
        raise runner.subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(runner.subprocess, 'run', execute)
    with pytest.raises(runner.subprocess.CalledProcessError):
        run.run('export', execute=True)
    assert not run.receipt_path('export').exists()


def test_completed_stage_checks_entire_dependency_chain(tmp_path):
    run = experiment(tmp_path)
    export = run.out / 'paired/embedding_provenance.json'
    complete(run, 'export', [export])
    complete(run, 'finalize', [run.packet])
    assert run.completed('finalize')
    export.write_text('changed')
    with pytest.raises(ValueError, match='output changed'):
        run.completed('finalize')


def test_immutable_receipts_and_experiment_inside_source_root(tmp_path):
    run = experiment(tmp_path)
    complete(run, 'export', [run.out / 'paired/provenance.json'])
    with pytest.raises(FileExistsError):
        complete(run, 'export', [run.out / 'paired/provenance.json'])
    with pytest.raises(ValueError):
        runner.Experiment(tmp_path, run.preparation, tmp_path.parent / 'outside')


def test_training_uses_frozen_module_and_same_packet(tmp_path):
    run = experiment(tmp_path)
    run.out.mkdir()
    run.packet.write_text('{}')
    for arm in ('A', 'F'):
        command = run.command('train-' + arm)
        assert 'casmi.denovo.train_alignment' in command
        assert command[command.index('--arm') + 1] == arm
        assert command[command.index('--packet') + 1] == str(run.packet)
        assert command[command.index('--packet-sha256') + 1] == runner.digest(run.packet)


def test_certification_stops_at_failed_latent_gate(tmp_path):
    run = experiment(tmp_path)
    run.out.mkdir()
    run.packet.write_text('{}')
    (run.out / 'production').mkdir()
    (run.out / 'production/receipt.json').write_text('{"status":"stopped_latent_gate_failed"}')
    with pytest.raises(ValueError, match='latent gate failed'):
        run.command('certify')


def test_subprocess_bootstrap_selects_frozen_module_and_arguments(tmp_path):
    run = experiment(tmp_path)
    package = run.runtime / 'src/casmi/denovo'
    package.mkdir()
    (package / '__init__.py').write_text('')
    (package / 'alignment_export.py').write_text(
        'import json,sys\nfrom pathlib import Path\n'
        'assert __name__ == "__main__"\n'
        'args=sys.argv[1:]\n'
        'out=Path(args[args.index("--out")+1]); out.mkdir()\n'
        '(out/"embedding_provenance.json").write_text(json.dumps(args))\n')
    assert run.run('export', execute=True)['status'] == 'completed'
    arguments = json.loads((run.out / 'paired/embedding_provenance.json').read_text())
    assert arguments[arguments.index('--runtime-root') + 1] == str(run.runtime)
    assert arguments[arguments.index('--packet-sha256') + 1] == runner.digest(run.preparation)


def test_finalization_bootstrap_binds_original_recipe_and_new_destination(tmp_path):
    run = experiment(tmp_path)
    package = run.runtime / 'src/casmi/denovo'
    package.mkdir()
    (package / '__init__.py').write_text('')
    (package / 'alignment_packet.py').write_text(
        'import json\n'
        'def verify_training_packet(*args, **kwargs): pass\n'
        'def finalize_packet(preparation, expected_sha256, **kwargs):\n'
        '    assert preparation.parent == kwargs["runtime_root"]\n'
        '    kwargs["output"].write_text(json.dumps({"preparation": str(preparation),'
        '"recipe": str(kwargs["recipe"]), "sha256": expected_sha256}))\n')
    complete(run, 'export', [run.out / 'paired/embedding_provenance.json'])
    assert run.run('finalize', execute=True)['status'] == 'completed'
    result = json.loads(run.packet.read_text())
    assert result['recipe'] == str(tmp_path / 'recipe.json')
    assert result['sha256'] == runner.digest(run.preparation)


def test_partial_export_is_preserved_and_requires_new_attempt(tmp_path, monkeypatch):
    run = experiment(tmp_path)
    paired = run.out / 'paired'
    paired.mkdir(parents=True)
    partial = paired / 'training_embeddings.npz'
    partial.write_bytes(b'partial-immutable-output')
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **k: pytest.fail('executed'))
    with pytest.raises(ValueError, match='fresh --experiment'):
        run.run('export', execute=True)
    assert partial.read_bytes() == b'partial-immutable-output'
    assert not run.receipt_path('export').exists()


def test_frozen_subprocess_does_not_write_bytecode(tmp_path):
    run = experiment(tmp_path)
    assert '-B' in run.command('export')
    assert '-B' in run.command('finalize')


def test_children_explicitly_disable_bytecode_in_environment(tmp_path, monkeypatch):
    run = experiment(tmp_path)

    def execute(command, **kwargs):
        assert kwargs['env']['PYTHONDONTWRITEBYTECODE'] == '1'
        (run.out / 'paired').mkdir()
        (run.out / 'paired/embedding_provenance.json').write_text('{}')

    monkeypatch.setattr(runner.subprocess, 'run', execute)
    run.run('export', execute=True)


def test_runner_source_is_pinned_for_execution(tmp_path):
    run = experiment(tmp_path)
    run.binding['runner_sha256'] = 'different source'
    with pytest.raises(ValueError, match='runner source changed'):
        run.run('export')


def test_atomic_publication_preserves_existing_final_and_orphan_temp(tmp_path, monkeypatch):
    path = tmp_path / 'receipt.json'
    runner.publish(path, {'complete': 1})
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        runner.publish(path, {'complete': 2})
    assert path.read_bytes() == original
    assert len(list(tmp_path.glob('receipt.json.partial-*'))) == 1


def test_interrupted_publication_has_no_partial_final(tmp_path, monkeypatch):
    path = tmp_path / 'receipt.json'

    def interrupt(*args):
        raise InterruptedError('publication interrupted')

    monkeypatch.setattr(runner.os, 'link', interrupt)
    with pytest.raises(InterruptedError):
        runner.publish(path, {'complete': True})
    assert not path.exists()
    orphan, = tmp_path.glob('receipt.json.partial-*')
    assert json.loads(orphan.read_text()) == {'complete': True}


def prepare_orphan(run, stage):
    (run.out / 'paired').mkdir(parents=True)
    (run.out / 'paired/embedding_provenance.json').write_text('{}')
    command = run.command(stage)
    runner.publish(run.out / 'receipts' / (stage + '.started.json'),
                   {'stage': stage, 'binding': run.binding, 'command': command})
    return command


def test_completed_export_recovery_validates_without_reexport(tmp_path, monkeypatch):
    run = experiment(tmp_path)
    prepare_orphan(run, 'export')
    calls = []

    def validate(command, **kwargs):
        calls.append(command)
        assert 'verify_training_packet' in command[3]
        assert 'casmi.denovo.alignment_export' not in command
        candidate = next(Path(p) for p in command if 'recovered-validation-' in p)
        candidate.write_text('{"validated":true}')

    monkeypatch.setattr(runner.subprocess, 'run', validate)
    assert run.run('export', execute=True, recover_completed=True)['status'] == 'completed'
    receipt = runner.document(run.receipt_path('export'))
    assert receipt['recovery_validation']['path'].startswith('experiment/recovered-validation-')
    assert len(calls) == 1


def test_orphan_finalize_reconstructed_and_compared_without_export(tmp_path, monkeypatch):
    run = experiment(tmp_path)
    complete(run, 'export', [run.out / 'paired/embedding_provenance.json'])
    run.packet.write_text('{"deterministic":true}')
    prepare = {'stage': 'finalize', 'binding': run.binding, 'command': run.command('finalize')}
    runner.publish(run.out / 'receipts/finalize.started.json', prepare)

    def validate(command, **kwargs):
        candidate = next(Path(p) for p in command if 'recovered-validation-' in p)
        candidate.write_bytes(run.packet.read_bytes())

    monkeypatch.setattr(runner.subprocess, 'run', validate)
    assert run.run('finalize', execute=True, recover_completed=True)['status'] == 'completed'
    assert run.packet.read_text() == '{"deterministic":true}'


def test_recovery_rejects_missing_certificate_or_changed_start_binding(tmp_path):
    run = experiment(tmp_path)
    prepare_orphan(run, 'export')
    certificate = run.out / 'paired/embedding_provenance.json'
    certificate.unlink()
    with pytest.raises(ValueError, match='certificate required'):
        run.run('export', execute=True, recover_completed=True)
    certificate.write_text('{}')
    start = run.out / 'receipts/export.started.json'
    start.write_text('{}')
    with pytest.raises(ValueError, match='start binding differs'):
        run.run('export', execute=True, recover_completed=True)


def test_orphan_finalize_mismatch_preserves_original_and_reconstruction(tmp_path, monkeypatch):
    run = experiment(tmp_path)
    complete(run, 'export', [run.out / 'paired/embedding_provenance.json'])
    run.packet.write_text('{"original":true}')
    runner.publish(run.out / 'receipts/finalize.started.json',
                   {'stage': 'finalize', 'binding': run.binding, 'command': run.command('finalize')})

    def validate(command, **kwargs):
        candidate = next(Path(p) for p in command if 'recovered-validation-' in p)
        candidate.write_text('{"different":true}')

    monkeypatch.setattr(runner.subprocess, 'run', validate)
    with pytest.raises(ValueError, match='deterministic reconstruction'):
        run.run('finalize', execute=True, recover_completed=True)
    assert run.packet.read_text() == '{"original":true}'
    assert len(list(run.out.glob('recovered-validation-*.json'))) == 1
    assert not run.receipt_path('finalize').exists()


def test_changed_reviewed_recipe_rejected_before_any_subprocess(tmp_path):
    run = experiment(tmp_path)
    (tmp_path / 'recipe.json').write_text('{"different":true}')
    with pytest.raises(ValueError, match='paired recipe changed'):
        run.run('export')
