"""CPU qualification without executing a neural model on CPU.

Tensor arithmetic and mocked composition establish contracts. Actual numerical
parity, gradients, and compiled BF16 execution remain mandatory in-lease checks.
"""
from __future__ import annotations

import ast
import inspect
import textwrap
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

import casmi.denovo.spectral_connector as sc
from casmi.denovo.model import Generator


@pytest.mark.parametrize('kwargs', [{'arm': 'invalid'}, {'arm': 'direct', 'heads': 3},
                                    {'arm': 'pooled', 'max_peaks': 0}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        sc.ConnectorConfig(**kwargs)


def test_matched_capacity_and_zero_output_initialization():
    # Construction initializes parameters; no forward or neural operator runs.
    direct = sc.SpectralConnector(sc.ConnectorConfig('direct'))
    pooled = sc.SpectralConnector(sc.ConnectorConfig('pooled'))
    assert [(n, p.shape) for n, p in direct.named_parameters()] == [
        (n, p.shape) for n, p in pooled.named_parameters()]
    assert sum(p.numel() for p in direct.parameters()) == sum(p.numel() for p in pooled.parameters())
    assert direct.queries.shape == (4, 256)
    assert direct.output.weight.shape == (512, 256)
    for model in (direct, pooled):
        assert torch.count_nonzero(model.output.weight).item() == 0
        assert torch.count_nonzero(model.output.bias).item() == 0
        assert all(p.requires_grad for p in model.parameters())
        assert not any(isinstance(m, nn.Dropout) for m in model.modules())


def test_cpu_forward_fails_before_any_neural_operation():
    connector = sc.SpectralConnector(sc.ConnectorConfig('direct'))
    with pytest.raises(RuntimeError, match='CPU model execution is forbidden'):
        connector(torch.empty(2, 512), torch.empty(2, 384), torch.empty(2, 128, 384),
                  torch.ones(2, 128, dtype=torch.bool))


def test_guard_requires_compilation_and_bf16(monkeypatch):
    value = SimpleNamespace(device=SimpleNamespace(type='cuda'))
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: False)
    with pytest.raises(RuntimeError, match='torch.compile'):
        sc.require_compiled_cuda_bf16(value)
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: True)
    monkeypatch.setattr(torch, 'is_autocast_enabled', lambda device: True)
    monkeypatch.setattr(torch, 'get_autocast_dtype', lambda device: torch.float32)
    with pytest.raises(RuntimeError, match='BF16 autocast'):
        sc.require_compiled_cuda_bf16(value)
    monkeypatch.setattr(torch, 'get_autocast_dtype', lambda device: torch.bfloat16)
    sc.require_compiled_cuda_bf16(value)


class FrozenStub(nn.Module):
    def __init__(self, **overrides):
        super().__init__()
        self.config = SimpleNamespace(d_embed=512, d=512, cond_tokens=4, **overrides)
        self.parameter = nn.Parameter(torch.ones(1))


def test_generator_frozen_and_eval_without_disabling_connector_gradients():
    wrapper = sc.FrozenGeneratorConnector(FrozenStub(), sc.ConnectorConfig('pooled'))
    wrapper.train()
    assert wrapper.training and wrapper.connector.training
    assert not wrapper.generator.training
    assert all(not p.requires_grad for p in wrapper.generator.parameters())
    assert all(p.requires_grad for p in wrapper.connector.parameters())
    wrapper.eval()
    assert not wrapper.connector.training


def test_incompatible_generator_rejected():
    generator = FrozenStub()
    generator.config.d = 128
    with pytest.raises(ValueError, match='dimensions differ'):
        sc.FrozenGeneratorConnector(generator, sc.ConnectorConfig('direct'))


def test_exact_no_relative_zero_noise_encoder_composition(monkeypatch):
    monkeypatch.setattr(sc, 'require_compiled_cuda_bf16', lambda value: None)
    # Each neural operation is replaced by a deterministic arithmetic stub. Invoke
    # the production encode source on the same stub to detect route divergence.
    u = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    condition = u.repeat(1, 2).reshape(2, 2, 3)
    formula_calls, noise_calls, masks = [], [], []

    def formula(value):
        formula_calls.append(value.clone())
        return value[:, :3] * 2

    def noise(value):
        noise_calls.append(value.clone())
        # Nonzero bias verifies zero noise is not confused with absent noise layer.
        return value.expand(-1, 3) + 7

    def block(value, mask):
        masks.append(mask.clone())
        return value + 2

    generator = SimpleNamespace(
        config=SimpleNamespace(cond_tokens=2, d=3),
        formula=formula, noise=noise, condition=lambda value: value.repeat(1, 2),
        encoder=[block], encoder_norm=lambda value: value * 3)
    heavy = torch.tensor([[2, 4], [5, 7]])
    hydrogen, mass = torch.tensor([3, 9]), torch.tensor([240., 320.])
    baseline_memory, baseline_mask = Generator.encode(generator, u, heavy, hydrogen, mass)
    actual_memory, actual_mask = sc.encode_with_condition_tokens(
        generator, u, condition, heavy, hydrogen, mass)
    assert torch.equal(baseline_memory, actual_memory)
    assert torch.equal(baseline_mask, actual_mask)
    assert torch.equal(formula_calls[0], formula_calls[1])
    assert all(torch.count_nonzero(value) == 0 for value in noise_calls)
    assert all(torch.equal(value, baseline_mask[:, None, None]) for value in masks)


def test_wrapper_routes_offsets_and_remaining_atoms_without_detaching(monkeypatch):
    monkeypatch.setattr(sc, 'require_compiled_cuda_bf16', lambda value: None)
    u = torch.tensor([[1., 2.]])
    condition = torch.tensor([[10., 20., 30., 40.]])
    offsets = torch.tensor([[[2., 3.], [5., 7.]]], requires_grad=True)
    memory, mask = object(), object()
    encode = Mock(return_value=(memory, mask))
    monkeypatch.setattr(sc, 'encode_with_condition_tokens', encode)
    decode = Mock(return_value='logits')
    generator = SimpleNamespace(config=SimpleNamespace(cond_tokens=2, d=2),
                                condition=Mock(return_value=condition), decode=decode)
    connector = Mock(return_value=offsets)
    wrapper = SimpleNamespace(generator=generator, connector=connector)
    wrapper.encode = MethodType(sc.FrozenGeneratorConnector.encode, wrapper)
    tokens = torch.tensor([[0, 1, 2]])
    atoms = torch.tensor([[0, 0], [1, 0], [0, 2]])
    heavy, hydrogen, mass = torch.tensor([[3, 4]]), torch.tensor([5]), torch.tensor([100.])
    raw, peaks, peak_mask = object(), object(), object()
    assert sc.FrozenGeneratorConnector.forward(
        wrapper, tokens, u, raw, peaks, peak_mask, heavy, hydrogen, mass, atoms) == 'logits'
    connector.assert_called_once_with(u, raw, peaks, peak_mask)
    passed_condition = encode.call_args.args[2]
    assert torch.equal(passed_condition, condition.view(1, 2, 2) + offsets)
    assert passed_condition.requires_grad
    passed_condition.sum().backward()  # Arithmetic graph only, no neural forward.
    assert torch.equal(offsets.grad, torch.ones_like(offsets))
    assert torch.equal(decode.call_args.args[1], torch.tensor([[[3, 4], [2, 4], [2, 2]]]))
    assert decode.call_args.args[2:] == (memory, mask)


def test_pooled_slot_values_independent_of_peak_values_and_same_covariates():
    raw = torch.tensor([[2., -3.], [4., 7.]])
    peaks = torch.arange(12, dtype=torch.float32).view(2, 3, 2)
    mask = torch.tensor([[True, False, True], [True, True, False]])
    peaks[~mask] = float('nan')
    direct, direct_mask = sc.connector_slot_states(raw, peaks, mask, 'direct')
    pooled, pooled_mask = sc.connector_slot_states(raw, peaks, mask, 'pooled')
    perturbed, perturbed_mask = sc.connector_slot_states(raw, peaks * 100, mask, 'pooled')
    assert torch.equal(pooled, perturbed)
    assert torch.equal(direct_mask, pooled_mask)
    assert torch.equal(pooled_mask, perturbed_mask)
    assert torch.equal(direct[:, 0], raw)
    assert torch.equal(pooled[:, 0], raw)
    assert torch.equal(pooled[:, 1:][mask], raw[:, None].expand_as(peaks)[mask])
    assert torch.equal(direct[:, 1:][mask], peaks[mask])
    assert torch.count_nonzero(direct[:, 1:][~mask]) == 0
    assert torch.count_nonzero(pooled[:, 1:][~mask]) == 0
    assert pooled_mask[:, 0].all()
    assert torch.equal(pooled_mask[:, 1:], mask)


def test_pooled_gradient_has_no_peak_value_path():
    raw = torch.ones(1, 2, requires_grad=True)
    peaks = torch.ones(1, 3, 2, requires_grad=True)
    mask = torch.tensor([[True, False, True]])
    slots, _ = sc.connector_slot_states(raw, peaks, mask, 'pooled')
    slots.sum().backward()  # Pure tensor assembly only.
    assert peaks.grad is None
    assert torch.equal(raw.grad, torch.full_like(raw, 3))


def test_frozen_composition_preserves_autograd():
    for function in (sc.encode_with_condition_tokens, sc.FrozenGeneratorConnector.encode,
                     sc.FrozenGeneratorConnector.forward):
        source = inspect.getsource(function)
        tree = ast.parse(textwrap.dedent(source))
        attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        assert not {'detach', 'no_grad', 'inference_mode'} & attrs
