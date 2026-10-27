"""Opt-in pair LSE contracts; tiny CPU math/collation and META loading, no neural forwards."""
from dataclasses import asdict, fields
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.forward import reductions, score
from casmi.forward.data import BatchShape, Collator, MoleculeSource, SegmentBatchShape
from casmi.forward.model import ForwardConfig, ForwardModel, scatter_lse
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


def test_meta_state_schema_unchanged_and_backend_not_checkpoint_config():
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
    assert not torch.cuda.is_initialized()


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
