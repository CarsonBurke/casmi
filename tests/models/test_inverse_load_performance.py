"""Checkpoint placement preserves parameters and both random-number streams."""
from pathlib import Path

import pytest
import torch

from casmi.inverse.model import InverseConfig, InverseModel
from casmi.inverse.score import load_inverse


@pytest.mark.gpu
def test_real_checkpoint_load_preserves_parameters_and_rng():
    checkpoint = Path(__file__).resolve().parents[2] / 'runs/inverse/v3_mined8x/best.pt'
    if not checkpoint.exists():
        pytest.skip('real inverse checkpoint unavailable')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    torch.cuda.init()
    torch.manual_seed(317)
    reference = InverseModel(InverseConfig(**state['config']['model']))
    expected_cpu_rng = torch.get_rng_state().clone()
    del reference
    torch.manual_seed(317)
    expected_cuda_rng = torch.cuda.get_rng_state().clone()
    model, cfg = load_inverse(checkpoint, 'cuda')
    assert cfg == state['config']
    assert torch.equal(torch.get_rng_state(), expected_cpu_rng)
    assert torch.equal(torch.cuda.get_rng_state(), expected_cuda_rng)
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter.detach().cpu(), state['model'][name]), name
