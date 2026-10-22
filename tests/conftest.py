import os

import pytest

# Deterministic cuBLAS for tests that compare runs bitwise (`deterministic`); set before CUDA initialises.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@pytest.fixture
def deterministic():
    """Deterministic kernels (no atomics in reductions), so identical computations agree bitwise."""
    import torch

    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


@pytest.fixture(autouse=True)
def _private_caches(tmp_path, monkeypatch):
    """Tests never read or extend the repository's cross-run caches (`casmi.cache`)."""
    import casmi.chem as chem
    import casmi.eval.candidates as candidates
    import casmi.generate.pipeline as pipeline
    import casmi.inverse.data as inverse_data
    import casmi.molgraph as molgraph
    import casmi.molstore as molstore

    cache = tmp_path / "cache"
    monkeypatch.setattr(candidates, "KEY_CACHE", cache / "metric_keys")
    monkeypatch.setattr(pipeline, "IDENTITY_CACHE", cache / "identities")
    monkeypatch.setattr(pipeline, "EDIT_CACHE", cache / "edit_products")
    monkeypatch.setattr(inverse_data, "CACHE", cache)
    monkeypatch.setattr(chem, "CACHE", cache)
    monkeypatch.setattr(molgraph, "CACHE", cache)
    monkeypatch.setattr(molstore, "CACHE", cache)
