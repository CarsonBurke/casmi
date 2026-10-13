import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


def module():
    path = Path(__file__).resolve().parents[1] / 'scripts/v13/run.py'
    spec = importlib.util.spec_from_file_location('v13_coordinator', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_queue_timeout_does_not_stop_a_healthy_long_stage(tmp_path, monkeypatch):
    m = module()
    coordinator = object.__new__(m.Coordinator)
    coordinator.out = tmp_path
    coordinator.journal = tmp_path / 'journal.json'
    coordinator.state = {'jobs': {'repair': {'id': 123}}}
    calls = iter([SimpleNamespace(returncode=124), SimpleNamespace(returncode=0)])
    states = iter(['running', 'succeeded'])
    monkeypatch.setattr(m.subprocess, 'run', lambda args, **kwargs: next(calls))
    monkeypatch.setattr(m.subprocess, 'check_output', lambda args, **kwargs: json.dumps({'state': next(states)}))
    coordinator.wait('repair', 123)
    assert json.loads(coordinator.journal.read_text())['jobs']['repair']['outcome']['state'] == 'succeeded'


def test_distinct_run_directories_cannot_reuse_each_others_jobs(tmp_path, monkeypatch):
    m = module()
    calls = []
    def submitted(args, **kwargs):
        calls.append(args)
        return json.dumps({'id': 123 + len(calls)})
    monkeypatch.setattr(m.subprocess, 'check_output', submitted)
    for name in ('a', 'b'):
        c = object.__new__(m.Coordinator)
        c.out = tmp_path / name
        c.out.mkdir()
        c.journal = c.out / 'journal.json'
        c.state = {'jobs': {}}
        c.source = {'path': '/frozen', 'sha256': 'same-source'}
        c.python, c.env = '/python', ['env']
        c.submit('repair', 'casmi.denovo.corpus', ['--out', c.out])
    keys = [call[call.index('--idempotency-key') + 1] for call in calls]
    assert keys[0] != keys[1]


def recovered_coordinator(tmp_path, stage):
    m = module()
    c = object.__new__(m.Coordinator)
    for field in ('corpus', 'arrays', 'conditions', 'bench', 'run', 'evaluation'):
        setattr(c, field, tmp_path / field)
    c.run.mkdir()
    c.evaluation.mkdir()
    c.state = {'jobs': {f'{stage}-0000': {'id': 123}}}
    if stage == 'train':
        (c.run / 'status.json').write_text(json.dumps({'step': 10, 'validated_step': 0, 'training_complete': False}))
    else:
        (c.evaluation / 'b1').mkdir()
        (c.evaluation / 'b1/1.json').write_text('{}')
    return c


def test_recovered_training_job_advances_to_fresh_session(tmp_path):
    c = recovered_coordinator(tmp_path, 'train')
    names = []

    def submit(name, *args, **kwargs):
        names.append(name)
        c.state['jobs'].setdefault(name, {'id': 123 + len(names)})
        return c.state['jobs'][name]['id']

    def wait(name, job):
        c.state['jobs'][name]['outcome'] = {'state': 'succeeded'}
        if name == 'train-0001':
            (c.run / 'status.json').write_text(json.dumps({'step': 20, 'validated_step': 20, 'training_complete': True}))

    c.submit, c.wait = submit, wait
    c.training()
    assert names == ['train-0000', 'train-0001']


def test_fresh_training_stall_remains_an_error_after_recovery(tmp_path):
    import pytest

    c = recovered_coordinator(tmp_path, 'train')
    names = []

    def submit(name, *args, **kwargs):
        names.append(name)
        c.state['jobs'].setdefault(name, {'id': 123 + len(names)})
        return c.state['jobs'][name]['id']

    def wait(name, job):
        c.state['jobs'][name]['outcome'] = {'state': 'succeeded'}

    c.submit, c.wait = submit, wait
    with pytest.raises(RuntimeError, match='training session made no progress'):
        c.training()
    assert names == ['train-0000', 'train-0001']


def test_recovered_generation_job_advances_to_fresh_session(tmp_path):
    c = recovered_coordinator(tmp_path, 'b1')
    names = []

    def submit(name, *args, **kwargs):
        names.append(name)
        c.state['jobs'].setdefault(name, {'id': 123 + len(names)})
        return c.state['jobs'][name]['id']

    def wait(name, job):
        c.state['jobs'][name]['outcome'] = {'state': 'succeeded'}
        if name == 'b1-0001':
            (c.evaluation / 'b1.json').write_text('{}')

    c.submit, c.wait = submit, wait
    c.generate('b1')
    assert names == ['b1-0000', 'b1-0001']


def test_fresh_generation_stall_remains_an_error_after_recovery(tmp_path):
    import pytest

    c = recovered_coordinator(tmp_path, 'b1')
    names = []

    def submit(name, *args, **kwargs):
        names.append(name)
        c.state['jobs'].setdefault(name, {'id': 123 + len(names)})
        return c.state['jobs'][name]['id']

    def wait(name, job):
        c.state['jobs'][name]['outcome'] = {'state': 'succeeded'}

    c.submit, c.wait = submit, wait
    with pytest.raises(RuntimeError, match='b1 generation session made no progress'):
        c.generate('b1')
    assert names == ['b1-0000', 'b1-0001']


def test_queue_disconnect_does_not_imply_job_failure(tmp_path, monkeypatch):
    import subprocess

    m = module()
    c = object.__new__(m.Coordinator)
    c.journal = tmp_path / 'journal.json'
    c.state = {'jobs': {'baseline': {'id': 123}}}
    replies = iter([subprocess.CalledProcessError(1, ['mlq'], stderr='cannot reach mlqd: Connection refused'),
                    json.dumps({'state': 'queued'}), json.dumps({'state': 'succeeded'})])
    def output(args, **kwargs):
        value = next(replies)
        if isinstance(value, Exception):
            raise value
        return value
    monkeypatch.setattr(m.subprocess, 'check_output', output)
    monkeypatch.setattr(m.subprocess, 'run', lambda args, **kwargs: SimpleNamespace(returncode=1))
    monkeypatch.setattr(m.time, 'sleep', lambda seconds: None)
    c.wait('baseline', 123)
    assert c.state['jobs']['baseline']['outcome']['state'] == 'succeeded'


def test_submission_retry_preserves_idempotency_after_lost_response(tmp_path, monkeypatch):
    import subprocess

    m = module()
    c = object.__new__(m.Coordinator)
    c.out, c.journal = tmp_path, tmp_path / 'journal.json'
    c.state, c.source = {'jobs': {}}, {'path': '/frozen', 'sha256': 'same-source'}
    c.python, c.env = '/python', ['env']
    calls = []
    def output(args, **kwargs):
        calls.append(list(args))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(args, 30)
        return json.dumps({'id': 123})
    monkeypatch.setattr(m.subprocess, 'check_output', output)
    monkeypatch.setattr(m.time, 'sleep', lambda seconds: None)
    assert c.submit('repair', 'casmi.denovo.corpus') == 123
    assert calls[0] == calls[1]
    assert '--idempotency-key' in calls[0]


def test_real_job_failure_still_stops_coordinator(tmp_path, monkeypatch):
    import pytest

    m = module()
    c = object.__new__(m.Coordinator)
    c.journal = tmp_path / 'journal.json'
    c.state = {'jobs': {'baseline': {'id': 123}}}
    monkeypatch.setattr(m.subprocess, 'run', lambda args, **kwargs: SimpleNamespace(returncode=1))
    monkeypatch.setattr(m.subprocess, 'check_output', lambda args, **kwargs: json.dumps({'state': 'failed'}))
    with pytest.raises(RuntimeError, match='did not succeed'):
        c.wait('baseline', 123)


def test_nontransport_queue_error_is_not_retried(monkeypatch):
    import subprocess

    import pytest

    m = module()
    c = object.__new__(m.Coordinator)
    def output(args, **kwargs):
        raise subprocess.CalledProcessError(1, args, stderr='job 123 not found')
    monkeypatch.setattr(m.subprocess, 'check_output', output)
    monkeypatch.setattr(m.time, 'sleep', lambda seconds: pytest.fail('must not retry permanent errors'))
    with pytest.raises(subprocess.CalledProcessError):
        c.queue_json(['mlq', 'show', '123', '--json'])


def test_worker_override_rejects_modified_source(tmp_path, monkeypatch):
    import hashlib

    import pytest

    m = module()
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'sample.py').write_text('modified')
    manifest = tmp_path / 'override.json'
    manifest.write_text(json.dumps({'path': str(source), 'sha256': 'repair',
                                   'hashes': {'sample.py': hashlib.sha256(b'original').hexdigest()}}))
    (tmp_path / 'journal.json').write_text(json.dumps({'jobs': {}, 'status': 'created',
                                                    'worker_source_override': str(manifest)}))
    monkeypatch.setattr(m, 'freeze', lambda out: {'sha256': 'base'})
    with pytest.raises(ValueError, match='repair source changed'):
        m.Coordinator(tmp_path)


def test_required_proof_gates_preparation_before_submissions():
    import pytest

    m = module()
    c = object.__new__(m.Coordinator)
    c.state = {'required_proofs': ['startup-proof'], 'jobs': {'startup-proof': {'id': 123}}}
    def wait(name, job):
        assert (name, job) == ('startup-proof', 123)
        raise RuntimeError('proof failed')
    c.wait = wait
    c.submit = lambda *args, **kwargs: pytest.fail('submission before required proof')
    with pytest.raises(RuntimeError, match='proof failed'):
        c.preparation()
