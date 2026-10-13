"""Queued integration proof for the migrated inverse molecule adapter."""
import os
from pathlib import Path

import polars as pl
import pytest
import torch


@pytest.mark.skipif(os.environ.get('CASMI_QUEUED_GPU_TESTS') != '1', reason='requires queued CUDA')
def test_migrated_embedding_adapter_loads_v3_and_preserves_molecule_order():
    from casmi.denovo.embed import TowerChunks, tower_shape
    from casmi.inverse.score import load_inverse

    root = Path(__file__).resolve().parents[1]
    model, _ = load_inverse(root / 'runs/inverse/v3_frag/best.pt', 'cuda')
    shape = tower_shape()

    @torch.compile(dynamic=False, fullgraph=True)
    def encode(batch):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return model.mol(batch, shape.mols)[0].float()

    molecules = TowerChunks(pl.Series(['CCO', 'CCN', 'OCC']), chunk=4096)
    with torch.inference_mode():
        embedding = torch.cat([encode(shape.views(buf.cuda()))[:n] for buf, n in molecules[0]])
    assert embedding.shape == (3, model.cfg.d_embed)
    assert embedding.isfinite().all()
    torch.testing.assert_close(embedding.norm(dim=-1), torch.ones(3, device='cuda'), atol=.01, rtol=.01)
    torch.testing.assert_close(embedding[0], embedding[2], atol=.01, rtol=.01)
    assert not torch.allclose(embedding[0], embedding[1], atol=.001, rtol=.001)


@pytest.mark.skipif(os.environ.get('CASMI_QUEUED_GPU_TESTS') != '1', reason='requires queued CUDA')
def test_spectrum_conditions_cover_more_than_eight_compact_batch_shapes():
    import numpy as np

    from casmi.denovo.prepare import spectrum_conditions
    from casmi.inverse.score import load_inverse
    from casmi.spectra import SpectrumStore

    root = Path(__file__).resolve().parents[1]
    model, cfg = load_inverse(root / 'runs/inverse/v3_frag/best.pt', 'cuda')
    spectra = SpectrumStore()
    from types import SimpleNamespace

    from casmi.training import eligible_spectra

    validation = np.load(root / 'data/splits/val_spectra.npy')
    eligible = eligible_spectra(spectra, None, SimpleNamespace(**cfg))
    ids = validation[eligible[validation]][:89]
    assert len(ids) == 89
    original = model.spec
    reference = None
    for size in (1, 2, 3, 5, 8, 13, 21, 34, 55, 89):
        encoded = spectrum_conditions(model, cfg, spectra, ids[:size])
        assert model.spec is original
        assert encoded.shape == (size, model.cfg.d_embed)
        assert np.isfinite(encoded).all()
        np.testing.assert_allclose(np.linalg.norm(encoded, axis=-1), 1, atol=.01, rtol=.01)
        if reference is not None:
            np.testing.assert_allclose(encoded[:len(reference)], reference, atol=.01, rtol=.01)
        reference = encoded


def test_query_conditions_accept_unsigned_counts_and_preserve_order():
    import numpy as np

    from casmi.denovo.prepare import query_conditions

    spectra = np.array([[1., 0.], [0., 1.], [0., 1.]], dtype=np.float32)
    result = query_conditions(spectra, np.array([2, 1], dtype=np.uint32))
    np.testing.assert_allclose(result, [[2 ** -.5, 2 ** -.5], [0., 1.]])
    with pytest.raises(ValueError, match='positive and cover'):
        query_conditions(spectra, np.array([0, 3], dtype=np.uint32))
    with pytest.raises(ValueError, match='positive and cover'):
        query_conditions(spectra, np.array([2], dtype=np.uint32))


@pytest.mark.skipif(os.environ.get('CASMI_QUEUED_GPU_TESTS') != '1', reason='requires queued CUDA visibility')
def test_fresh_training_import_leaves_allocator_configuration_possible():
    import subprocess
    import sys

    code = """
import os
import torch
assert torch.cuda.is_available()
assert not torch.cuda.is_initialized()
import casmi.denovo.train
assert not torch.cuda.is_initialized(), 'training import initialized CUDA'
from casmi.cuda_graph import use_expandable_segments
use_expandable_segments()
assert os.environ['PYTORCH_CUDA_ALLOC_CONF']
assert not torch.cuda.is_initialized()
"""
    subprocess.run([sys.executable, '-c', code], check=True, timeout=60)
