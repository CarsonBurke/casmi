"""Exercise rival-view routing without constructing or running a neural model."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from casmi.action_evidence import runtime


def dataset(monkeypatch, tmp_path, view=None):
    (tmp_path / 'manifest.json').write_text(json.dumps({'negative_count': 2, 'acquisition_window': 2}))
    queries = [
        {'query_id': 'train:a', 'split': 'train', 'truth_key': 'truth', 'spectra': [1, 2, 3]},
        {'query_id': 'eval:a', 'split': 'evaluation', 'truth_key': 'held', 'spectra': [4]}]
    groups = {'train:a': [
        {'metric_key': 'truth', 'smiles': 'C'}, {'metric_key': 'rival', 'smiles': 'O'}],
        'eval:a': [{'metric_key': 'held', 'smiles': 'N'}]}
    monkeypatch.setattr(runtime, 'FrozenStore', lambda packet: SimpleNamespace(count=lambda s: 1))
    monkeypatch.setattr(runtime, 'ObservationStore', lambda packet: object())
    monkeypatch.setattr(runtime, 'load_groups', lambda packet: (queries, groups))
    monkeypatch.setattr(runtime, 'load_baseline', lambda path, packet: SimpleNamespace(
        lookup=lambda q, rows, specs, start: (None, np.ones((len(rows), len(specs)), bool))))
    return runtime.Episodes(tmp_path, tmp_path, False, tmp_path, view), groups


def test_view_routing_preserves_identity_and_acquisition_weight(monkeypatch, tmp_path):
    selected = [{'metric_key': 'rival', 'smiles': 'O'}, {'metric_key': 'truth', 'smiles': 'C'}]
    verified = []
    view = SimpleNamespace(groups={'train:a': selected}, verify=lambda: verified.append(True))
    episodes, original = dataset(monkeypatch, tmp_path, view)
    assert verified == [True]
    assert len(episodes) == 2 and episodes.identities == 1
    assert episodes.k == 2
    assert [e[2] for e in episodes.episodes] == [[1, 2], [3]]
    assert sum(e[4] for e in episodes.episodes) == 1
    assert all(e[3] == 1 and e[1] == selected for e in episodes.episodes)
    assert original['eval:a'] == [{'metric_key': 'held', 'smiles': 'N'}]
    assert original['train:a'][0]['metric_key'] == 'truth'


def test_default_keeps_original_candidate_order(monkeypatch, tmp_path):
    episodes, original = dataset(monkeypatch, tmp_path)
    assert episodes.episodes[0][1] == original['train:a']
    assert episodes.episodes[0][3] == 0
    assert episodes.k == 3


@pytest.mark.parametrize('ids', [set(), {'train:a', 'eval:a'}])
def test_view_cannot_drop_train_or_inject_eval(monkeypatch, tmp_path, ids):
    view = SimpleNamespace(groups={q: [] for q in ids}, verify=lambda: None)
    with pytest.raises(ValueError, match='every training query'):
        dataset(monkeypatch, tmp_path, view)


def test_view_cannot_overflow_population_candidate_capacity(monkeypatch, tmp_path):
    view = SimpleNamespace(groups={'train:a': [
        {'metric_key': k, 'smiles': 'C'} for k in ('truth', 'r1', 'r2', 'r3')]}, verify=lambda: None)
    with pytest.raises(ValueError, match='declared candidate capacity'):
        dataset(monkeypatch, tmp_path, view)


def test_incomplete_view_fails_before_cuda_admission(monkeypatch, tmp_path):
    config = tmp_path / 'config.json'
    config.write_text('{}')

    def reject(*args):
        raise ValueError('rival expansion is incomplete')

    monkeypatch.setitem(sys.modules, 'casmi.action_evidence.rival_selection',
                        SimpleNamespace(TrainingView=SimpleNamespace(load=reject)))
    monkeypatch.setattr(runtime, 'require_cuda_bf16', lambda: pytest.fail('CUDA admission was reached'))
    with pytest.raises(ValueError, match='expansion is incomplete'):
        runtime.train(tmp_path, tmp_path, config, tmp_path / 'unused', 'residual-full',
                      baseline_path=tmp_path, training_view_path=tmp_path / 'incomplete')


def test_completion_recovery_rejects_changed_training_view(monkeypatch, tmp_path):
    plan = {'recipe': {'epochs': 1}, 'model': {}, 'training_view': {'path': 'changed'}}
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    checkpoint = tmp_path / 'final.pt'
    checkpoint.write_bytes(b'preserved checkpoint')
    receipt = {**plan, 'epochs': [{'epoch': 1}]}

    def reject(binding):
        raise ValueError('training view changed')

    monkeypatch.setitem(sys.modules, 'casmi.action_evidence.rival_selection',
                        SimpleNamespace(verify_training_view_binding=reject))
    completed = {'receipt': receipt, 'config': {}, 'plan_sha256': runtime.sha256(tmp_path / 'plan.json')}
    with pytest.raises(ValueError, match='training view changed'):
        runtime.publish_training_completion(tmp_path, plan, completed)
    assert checkpoint.read_bytes() == b'preserved checkpoint'
    assert not (tmp_path / 'checkpoint.json').exists()
