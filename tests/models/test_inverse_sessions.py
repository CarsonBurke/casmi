"""Session and matched initializer invariants without any model execution."""
import json

import pytest
import torch

from casmi.inverse.train import transfer_common_state, write_run_state


def test_common_initialization_transfers_exact_common_tensors(tmp_path):
    source = torch.nn.Linear(4, 3)
    target = torch.nn.Linear(4, 3)
    path = tmp_path / 'init.pt'
    torch.save({'model': source.state_dict(), 'tensor_shapes':
                {n: list(v.shape) for n, v in source.state_dict().items()}}, path)
    assert transfer_common_state(target, path) == ['bias', 'weight']
    for name, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[name])


def test_common_initialization_rejects_shape_changes(tmp_path):
    path = tmp_path / 'init.pt'
    source = torch.nn.Linear(4, 3).state_dict()
    torch.save({'model': source, 'tensor_shapes': {n: list(v.shape) for n, v in source.items()}}, path)
    with pytest.raises(ValueError, match='unmatched common'):
        transfer_common_state(torch.nn.Linear(4, 2), path)


def test_run_state_is_finite_and_atomic(tmp_path):
    write_run_state(tmp_path, 'paused', 123, 456, float('-inf'))
    assert json.loads((tmp_path / 'run_state.json').read_text()) == {
        'status': 'paused', 'step': 123, 'total_steps': 456, 'best': None, 'reason': ''}
    assert not (tmp_path / 'run_state.json.tmp').exists()


def test_common_initialization_requires_all_frozen_tensors(tmp_path):
    path = tmp_path / 'init.pt'
    source = torch.nn.Linear(4, 3).state_dict()
    expected = {name: list(value.shape) for name, value in source.items()}
    del source['bias']
    torch.save({'model': source, 'tensor_shapes': expected}, path)
    with pytest.raises(ValueError, match='names/shapes'):
        transfer_common_state(torch.nn.Linear(4, 3), path)
