"""Opt-in pair LSE contracts; tiny CPU math/collation and META loading, no neural forwards."""
import subprocess
import sys
from dataclasses import asdict, fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.forward import reductions, score
from casmi.forward.data import BatchShape, Collator, MoleculeSource, SegmentBatchShape
from casmi.forward.likelihood import scatter_lse
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.reductions import ValidatedSegments, dense_segment_lse, validate_segment_fields
from casmi.molstore import MAX_K
from casmi.spectra import MAX_CE_VALUES, AdductVocab


def shape(cls=BatchShape):
    return cls(rows=2, row_len=8, mols=4, chunks=4, chunk_len=8, bonds=4, formulas=4,
               spectra=4, item_rows=8, pairs=8, peaks=8, edges=64)


def metadata(index, size):
    descriptor = ValidatedSegments.build(np.asarray(index, dtype=np.int32), size)
    return torch.from_numpy(descriptor.order.copy()), torch.from_numpy(descriptor.lengths.copy())


@torch.no_grad()
def test_dense_segments_all_pairs_empty_and_all_inf_groups():
    index = torch.tensor([3, 0, 3, 7, 0, 9, 9, 9])
    src = torch.tensor([[-torch.inf, 2.], [2., -1.], [-torch.inf, 0.], [-4., 3.],
                        [1., 4.], [.5, -2.], [.5, -2.], [.5, -2.]])
    order, lengths = metadata(index, 12)
    output = dense_segment_lse(src, index, order, lengths)
    reference = scatter_lse(src, index, 12)
    assert output.dtype == torch.float32 and output.shape == (12, 2)
    assert torch.equal(torch.isneginf(output), torch.isneginf(reference))
    assert torch.isfinite(output[9]).all()  # finite padding is retained, not silently dropped
    assert torch.isneginf(output[1]).all() and torch.isneginf(output[3, 0])
    assert not torch.isnan(output).any()
    torch.testing.assert_close(output, reference, rtol=4 * torch.finfo(torch.float32).eps,
                               atol=4 * torch.finfo(torch.float32).eps)


@pytest.mark.parametrize('which', ['duplicate', 'unstable', 'counts', 'negative', 'range', 'dtype'])
def test_invalid_descriptors_are_rejected(which):
    index = np.array([2, 0, 2, 0], np.int32)
    original = ValidatedSegments.build(index, 4)
    order, lengths = original.order.copy(), original.lengths.copy()
    if which == 'duplicate':
        order[1] = order[0]
    elif which == 'unstable':
        order[:2] = order[:2][::-1]
    elif which == 'counts':
        lengths[0] -= 1
        lengths[1] += 1
    elif which == 'negative':
        lengths[0] = -1
    elif which == 'range':
        order[0] = len(index)
    else:
        order = order.astype(np.int32)
    with pytest.raises(ValueError):
        ValidatedSegments.check(index, order, lengths)


def test_cpu_descriptor_proof_is_not_a_forgeable_gpu_stamp():
    with pytest.raises(TypeError):
        ValidatedSegments()
    descriptor = ValidatedSegments.build(np.array([1, 0, 1]), 3)
    with pytest.raises(ValueError):
        descriptor.order[0] = 0
    with pytest.raises(ValueError, match='missing'):
        validate_segment_fields({'pair_row': np.array([0])})


def test_base_serialization_and_layout_prefix_stay_exact():
    base, segmented = shape(), shape(SegmentBatchShape)
    assert asdict(base) == asdict(segmented)
    assert [f.name for f in fields(base)] == [f.name for f in fields(segmented)]
    before, nbytes = base.layout()
    after, extended = segmented.layout()
    assert {k: after[k] for k in before} == before
    assert list(after)[:len(before)] == list(before)
    assert after['pair_segment_order'][2] == nbytes and extended > nbytes
    assert 'pair_lse_backend' not in asdict(ForwardConfig())


def toy_inputs():
    formula = np.zeros((1, len(ELEMENTS)), np.int16)
    formula[0, ELEMENT_INDEX['C']], formula[0, ELEMENT_INDEX['H']] = 1, 4
    store = SimpleNamespace(atom_off=np.array([0, 1]),
        atoms=lambda i: np.zeros((1, 9), np.uint8),
        bond_arrays=lambda i: (np.empty((0, 2), np.int32), np.empty((0, 3), np.uint8)),
        formula_table=lambda i: (formula, np.array([16.0313])),
        fragments=lambda i: (np.array([1], np.uint64), np.array([0], np.uint64), np.array([0], np.uint8),
                             np.full((1, MAX_K), -1, np.int32), np.array([0], np.int32)))
    ce = np.full((1, MAX_CE_VALUES), np.nan, np.float32)
    ce[0, 0] = 30
    spectra = SimpleNamespace(adducts=AdductVocab(['[M+H]+']), adduct_id=np.array([0]),
        lib_id=np.array([0]), domain_id=np.array([0]), precursor_mz=np.array([17.0386]), ce=ce,
        peaks=lambda i: (np.array([17.0386]), np.array([1.], np.float32)))
    return store, spectra


def test_actual_collation_appends_valid_all_pair_descriptors_only():
    store, spectra = toy_inputs()
    base, segmented = shape(), shape(SegmentBatchShape)
    before = Collator(spectra, base)([(MoleculeSource(store, 0), [0])])
    after = Collator(spectra, segmented)([(MoleculeSource(store, 0), [0])])
    assert torch.equal(before['buf'], after['buf'][:len(before['buf'])])
    v = segmented.views(after['buf'])
    assert validate_segment_fields(v) is None
    assert v['pair_segment_lengths'][-1] == segmented.pairs - 1
    assert v['pair_segment_lengths'].sum() == segmented.pairs
    v['pair_segment_order'][0] = v['pair_segment_order'][1]
    with pytest.raises(ValueError, match='permutation'):
        validate_segment_fields(v)


def test_meta_state_schema_unchanged_and_backend_not_checkpoint_config(deny_cuda):
    cfg = ForwardConfig(n_adducts=22)
    with torch.device('meta'):
        default = ForwardModel(cfg)
        experimental = ForwardModel(cfg, pair_lse_backend='experimental_segments')
        assert default.pair_lse_backend == 'scatter'
        assert default.state_dict().keys() == experimental.state_dict().keys()
        assert all(default.state_dict()[k].shape == v.shape and v.device.type == 'meta'
                   for k, v in experimental.state_dict().items())
        result = experimental.load_state_dict(default.state_dict(), strict=True)
        assert not result.missing_keys and not result.unexpected_keys


def test_inference_grad_and_unknown_backend_guards(monkeypatch):
    with pytest.raises(ValueError, match='unknown'):
        reductions.check_pair_lse_backend('silently-fallback')
    with pytest.raises(RuntimeError, match='inference-only'):
        reductions.require_segment_inference(True, torch.device('cuda'))
    index = torch.tensor([0])
    order, lengths = metadata(index, 2)
    with pytest.raises(RuntimeError, match='grad-enabled'):
        dense_segment_lse(torch.zeros((1, 1)), index, order, lengths)
    with torch.no_grad(), pytest.raises(RuntimeError, match='no CPU model fallback'):
        reductions.require_segment_inference(False, torch.device('cpu'))
    monkeypatch.setattr(torch, 'are_deterministic_algorithms_enabled', lambda: False)
    with pytest.raises(RuntimeError, match='strict numerics'):
        reductions.require_strict_numerics()


def test_strict_startup_is_explicit_and_refuses_late_cuda(monkeypatch):
    monkeypatch.setattr(reductions, '_STRICT_STARTUP_ADMITTED', False)
    calls = []
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch, 'use_deterministic_algorithms', lambda *a, **k: calls.append((a, k)))
    reductions.configure_strict_numerics(False)
    assert not calls
    with pytest.raises(RuntimeError, match='before CUDA'):
        reductions.configure_strict_numerics(True)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', 'temporary-test-value')
    reductions.configure_strict_numerics(True)
    assert calls == [((True,), {'warn_only': False})]
    assert reductions.os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'


def test_api_rejects_bad_or_unconfigured_backend_before_cache_or_model(monkeypatch):
    monkeypatch.setattr(score, 'candidate_store', lambda *a, **k: pytest.fail('touched cache'))
    with pytest.raises(ValueError, match='unknown'):
        score.forward_scores(None, None, None, None, 1, pair_lse_backend='invalid')
    monkeypatch.setattr(torch, 'are_deterministic_algorithms_enabled', lambda: False)
    with pytest.raises(RuntimeError, match='strict numerics'):
        score.forward_scores(None, None, None, None, 1, pair_lse_backend='experimental_segments')


def test_experimental_loader_refuses_cpu_before_checkpoint_read(monkeypatch):
    monkeypatch.setattr(torch, 'load', lambda *a, **k: pytest.fail('read checkpoint'))
    with pytest.raises(RuntimeError, match='no CPU model fallback'):
        score.load_model(None, torch.device('cpu'), pair_lse_backend='experimental_segments')


def test_overflowing_lengths_rejected_before_sum():
    index = np.array([0, 0], np.int32)
    with pytest.raises(ValueError, match='safe count range'):
        ValidatedSegments.check(index, np.array([0, 1], np.int64),
                                np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).max, 4], np.int64))


def test_late_valid_globals_without_startup_admission_cannot_load(monkeypatch):
    monkeypatch.setattr(reductions, '_STRICT_STARTUP_ADMITTED', False)
    monkeypatch.setattr(torch, 'are_deterministic_algorithms_enabled', lambda: True)
    monkeypatch.setattr(torch, 'is_deterministic_algorithms_warn_only_enabled', lambda: False)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    monkeypatch.setattr(torch, 'load', lambda *a, **k: pytest.fail('read checkpoint'))
    with pytest.raises(RuntimeError, match='startup admission'):
        score.load_model(None, torch.device('cuda'), pair_lse_backend='experimental_segments')


def test_experimental_route_rejects_non_native_bf16_before_checkpoint(monkeypatch):
    monkeypatch.setattr(reductions, '_STRICT_STARTUP_ADMITTED', True)
    monkeypatch.setattr(torch, 'are_deterministic_algorithms_enabled', lambda: True)
    monkeypatch.setattr(torch, 'is_deterministic_algorithms_warn_only_enabled', lambda: False)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    called = []
    def capability(*, including_emulation):
        called.append(including_emulation)
        return False
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', capability)
    monkeypatch.setattr(torch, 'load', lambda *a, **k: pytest.fail('read checkpoint'))
    with pytest.raises(RuntimeError, match='native BF16'):
        score.load_model(None, torch.device('cuda'), pair_lse_backend='experimental_segments')
    assert called == [False]


class TinyAdmissionHook:
    """Compiler composition fixture: scalar math only, no CASMI neural forward."""
    def __init__(self):
        self.training = False
        self.allowed = True
        self.policy = 'tiny'
        self.checks = []

    def eval(self):
        self.training = False

    def train(self, training):
        self.training = training

    def validate(self, batch, *, amp_dtype=None):
        # This native boolean-return API caused graph breaks when traced in15153.
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        self.checks.append((self.training, torch.is_grad_enabled(), amp_dtype, warn_only))
        if not self.allowed or self.training or torch.is_grad_enabled() or warn_only:
            raise RuntimeError('host admission refused')
        return self.policy

    def tensor_body(self, batch):
        return {'x': batch['x'] + 1}

    def _static_forward(self):
        return self.tensor_body, self.validate


def _exercise_isolated_tiny_compile():
    from casmi import cuda_graph
    original_compile = torch.compile
    graphs = []
    def backend(graph, example_inputs, **kwargs):
        graphs.append(graph)
        return graph.forward
    targets = []
    def compile_target(target, **kwargs):
        targets.append((target, kwargs))
        return original_compile(target, backend=backend, **kwargs)
    before_breaks = dict(torch._dynamo.utils.counters['graph_break'])
    toy = TinyAdmissionHook()
    with patch.object(cuda_graph.torch, 'compile', compile_target):
        compiled = cuda_graph.compile_static(toy, fullgraph=True)
        assert targets[0][0].__self__ is toy and targets[0][0].__name__ == 'tensor_body'
        assert targets[0][1]['fullgraph'] is True
        with torch.no_grad():
            assert compiled({'x': torch.tensor(1.)})['x'].item() == 2
            assert compiled({'x': torch.tensor(1.)})['x'].item() == 2
            toy.allowed = False
            with pytest.raises(RuntimeError, match='admission refused'):
                compiled({'x': torch.tensor(1.)})
    assert len(toy.checks) == 3 and len(graphs) == 1
    assert dict(torch._dynamo.utils.counters['graph_break']) == before_breaks
    assert all('deterministic' not in str(node.target) and 'bf16_supported' not in str(node.target)
               for node in graphs[0].graph.nodes)
    assert not torch.cuda.is_initialized()


def test_fullgraph_compiles_only_tiny_tensor_body_host_guard_fresh_every_call():
    # Even a CPU custom Dynamo backend initialized a CUDA context in the first
    # unisolated attempt. Never retry that route: hide CUDA before importing Torch
    # in a fresh child and trap any attempted context initialization.
    script = f"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '4'
import torch
import importlib.util
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
def deny_cuda():
    raise AssertionError('CPU compiler fixture attempted CUDA initialization')
torch.cuda._lazy_init = deny_cuda
spec = importlib.util.spec_from_file_location('isolated_segments_fixture', {str(Path(__file__).resolve())!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._exercise_isolated_tiny_compile()
assert not torch.cuda.is_initialized()
print('isolated CPU compiler fixture passed without CUDA initialization')
"""
    # Allow the fresh Torch import and Dynamo startup under shared disk load.
    result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'passed without CUDA initialization' in result.stdout


def test_generic_compile_default_route_and_malformed_hooks_fail_closed(monkeypatch):
    from casmi import cuda_graph
    calls = []
    def generic(batch):
        return batch
    monkeypatch.setattr(cuda_graph.torch, 'compile', lambda *a, **k: calls.append((a, k)) or 'compiled')
    out = cuda_graph.compile_static(generic)  # `compiled`'s route: the model's default declaration of 2
    if cuda_graph._REGION_BUDGETS:
        assert out == 'compiled'
        assert calls == [((generic,), {'mode': 'default', 'fullgraph': False, 'dynamic': False,
                                       'recompile_limit': 2, 'isolate_recompiles': True})]
    else:
        assert out._compiled == 'compiled'
        assert calls == [((generic,), {'mode': 'default', 'fullgraph': False, 'dynamic': False})]
    with pytest.raises(ValueError, match='explicit admitted'):
        cuda_graph.compile_static(generic, fullgraph=True)
    invalid = SimpleNamespace(_static_forward=lambda: (generic, None))
    with pytest.raises(TypeError, match='host validator'):
        cuda_graph.compile_static(invalid, fullgraph=True)


def test_graph_observer_delegates_actual_inductor_and_retains_host_checks(monkeypatch):
    from casmi import cuda_graph
    events = []
    toy = TinyAdmissionHook()
    graph, inputs = object(), [object()]

    def make_inductor(mode, options, dynamic):
        assert (mode, options, dynamic) == ('default', None, False)

        def inductor(received_graph, received_inputs):
            assert received_graph is graph and received_inputs is inputs
            events.append('inductor')
            return lambda batch: batch
        return inductor

    def compile_mock(target, **kwargs):
        assert target.__self__ is toy and target.__name__ == 'tensor_body'
        assert kwargs['fullgraph'] is True and kwargs['dynamic'] is False
        return kwargs['backend'](graph, inputs)

    def observer(received_graph, received_inputs):
        assert received_graph is graph and received_inputs is inputs
        events.append('observer')

    monkeypatch.setattr(torch, '_TorchCompileInductorWrapper', make_inductor)
    monkeypatch.setattr(torch, 'compile', compile_mock)
    compiled = cuda_graph.compile_static(toy, fullgraph=True, graph_observer=observer)
    assert events == ['observer', 'inductor']
    batch = {'x': object()}
    with torch.no_grad():
        assert compiled(batch) is batch
        toy.allowed = False
        with pytest.raises(RuntimeError, match='admission refused'):
            compiled(batch)
    assert len(toy.checks) == 2

    events.clear()

    def refuse(graph, inputs):
        raise RuntimeError('FX provenance failed')

    with pytest.raises(RuntimeError, match='FX provenance failed'):
        cuda_graph.compile_static(toy, fullgraph=True, graph_observer=refuse)
    assert events == []  # no lowering after observer failure


def test_graph_observer_rejects_unsupported_admission_before_compile(monkeypatch):
    from casmi import cuda_graph

    def never_compile(*args, **kwargs):
        raise AssertionError('unsupported observer route reached compiler')

    monkeypatch.setattr(torch, 'compile', never_compile)
    toy = TinyAdmissionHook()
    with pytest.raises(TypeError, match='callable'):
        cuda_graph.compile_static(toy, fullgraph=True, graph_observer=True)
    for model, options in (
        (toy, {}),
        (toy, {'mode': 'max-autotune-no-cudagraphs', 'fullgraph': True}),
        (lambda x: x, {'fullgraph': True}),
    ):
        with pytest.raises(ValueError, match='graph observation requires'):
            cuda_graph.compile_static(model, graph_observer=lambda *a: None, **options)


def test_public_replay_validates_fresh_policy_before_every_mock_replay(monkeypatch):
    from casmi.cuda_graph import GraphedForward, GraphedStep
    toy = TinyAdmissionHook()
    toy.training = True  # GraphedForward deliberately evaluates, then restores this.
    replay_count = []
    class FakeGraph:
        def replay(self):
            replay_count.append(1)
    def captured_call(self, buf):
        if self.graph is None:
            self.graph = FakeGraph()
        self.graph.replay()
    monkeypatch.setattr(GraphedStep, '__call__', captured_call)
    forward = object.__new__(GraphedForward)
    forward.model, forward.batch = toy, SimpleNamespace(views={'x': torch.tensor(0.)})
    forward.amp_dtype, forward.out, forward.graph = torch.bfloat16, {'x': torch.tensor(1.)}, None
    forward._captured_forward_policy = None
    forward(None)
    assert len(replay_count) == 1 and toy.training is True
    assert toy.checks[-1][:3] == (False, False, torch.bfloat16)
    toy.allowed = False
    with pytest.raises(RuntimeError, match='admission refused'):
        forward(None)
    assert len(replay_count) == 1 and toy.training is True
    toy.allowed = True
    toy.policy = 'different-backend'
    with pytest.raises(RuntimeError, match='policy changed'):
        forward(None)
    assert len(replay_count) == 1
    toy.policy = 'tiny'
    forward.amp_dtype = torch.float16
    with pytest.raises(RuntimeError, match='policy changed'):
        forward(None)
    assert len(replay_count) == 1


def test_experimental_host_guard_requires_actual_or_declared_bf16_no_neural_forward(monkeypatch, deny_cuda):
    monkeypatch.setattr(reductions, '_STRICT_STARTUP_ADMITTED', True)
    monkeypatch.setattr(torch, 'are_deterministic_algorithms_enabled', lambda: True)
    monkeypatch.setattr(torch, 'is_deterministic_algorithms_warn_only_enabled', lambda: False)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda **k: True)
    with torch.device('meta'):
        model = ForwardModel(ForwardConfig(), pair_lse_backend='experimental_segments').eval()
    # Host-policy metadata only. Neither the model's forward nor tensor body is called.
    batch = {'pair_row': SimpleNamespace(device=torch.device('cuda')),
             'pair_segment_order': None, 'pair_segment_lengths': None}
    monkeypatch.setattr(torch, 'is_autocast_enabled', lambda *a: False)
    with torch.no_grad(), pytest.raises(RuntimeError, match='actual BF16'):
        model._validate_forward(batch)
    with torch.no_grad():
        assert model._validate_forward(batch, amp_dtype=torch.bfloat16) == 'experimental_segments'
        with pytest.raises(RuntimeError, match='declared BF16'):
            model._validate_forward(batch, amp_dtype=torch.float16)
    monkeypatch.setattr(torch, 'is_autocast_enabled', lambda *a: True)
    monkeypatch.setattr(torch, 'get_autocast_dtype', lambda *a: torch.bfloat16)
    with torch.no_grad():
        assert model._validate_forward(batch) == 'experimental_segments'
        model.train()
        with pytest.raises(RuntimeError, match='inference-only'):
            model._validate_forward(batch)
    model.eval()
    with torch.enable_grad(), pytest.raises(RuntimeError, match='inference-only'):
        model._validate_forward(batch)
