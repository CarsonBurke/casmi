"""The adopted condition launcher must prepare by default without scheduling work."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest


def launcher(monkeypatch):
    root = Path(__file__).resolve().parents[1] / 'scripts/v13'
    run_spec = importlib.util.spec_from_file_location('run', root / 'run.py')
    run = importlib.util.module_from_spec(run_spec)
    run_spec.loader.exec_module(run)
    monkeypatch.setitem(sys.modules, 'run', run)
    spec = importlib.util.spec_from_file_location('condition_launcher', root / 'run_condition_factorial.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def arguments(tmp_path):
    values = ['launcher']
    for name in ('checkpoint', 'corpus', 'arrays', 'conditions', 'embeddings', 'out', 'source'):
        values += ['--' + name, str(tmp_path / name)]
    return values


def test_default_only_prepares_and_records_reviewable_commands(tmp_path, monkeypatch):
    module = launcher(monkeypatch)
    calls = []
    monkeypatch.setattr(sys, 'argv', arguments(tmp_path))
    monkeypatch.setattr(module.subprocess, 'run', lambda args, **kwargs: calls.append(args))
    monkeypatch.setattr(module.Coordinator, 'queue_json', lambda args: pytest.fail('unexpected queue call'))
    module.main()
    assert len(calls) == 1 and '--prepare' in calls[0]
    saved = json.loads((tmp_path / 'out/launch.json').read_text())
    assert saved['command'][:2] == ['mlq', 'submit']
    assert saved['correctness_dependency_required'] is True
    assert '--certify' in saved['certificate_command']
    assert not (tmp_path / 'out/jobs.json').exists()


def test_submission_without_success_dependency_cannot_queue(tmp_path, monkeypatch):
    module = launcher(monkeypatch)
    calls = []
    monkeypatch.setattr(sys, 'argv', arguments(tmp_path) + ['--submit'])
    monkeypatch.setattr(module.subprocess, 'run', lambda args, **kwargs: calls.append(args))
    monkeypatch.setattr(module.Coordinator, 'queue_json', lambda args: pytest.fail('unexpected queue call'))
    with pytest.raises(ValueError, match='after-success'):
        module.main()
    assert len(calls) == 2
    assert '--verify-certificate' in calls[1]
    assert not (tmp_path / 'out/jobs.json').exists()
