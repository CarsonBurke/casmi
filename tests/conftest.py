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
    import casmi.data.corpus as corpus
    import casmi.data.gnps as gnps
    import casmi.eval.candidates as candidates
    import casmi.generate.pipeline as pipeline
    import casmi.inverse.data as inverse_data
    import casmi.molgraph as molgraph
    import casmi.molstore as molstore
    import casmi.structure.graph as structure_graph

    cache = tmp_path / "cache"
    monkeypatch.setattr(candidates, "KEY_CACHE", cache / "metric_keys")
    monkeypatch.setattr(corpus, "INFO_CACHE", cache / "structure_info")
    monkeypatch.setattr(gnps, "INCHI_CACHE", cache / "smiles_of_inchi")
    monkeypatch.setattr(pipeline, "IDENTITY_CACHE", cache / "identities")
    monkeypatch.setattr(pipeline, "EDIT_CACHE", cache / "edit_products")
    monkeypatch.setattr(inverse_data, "CACHE", cache)
    monkeypatch.setattr(chem, "CACHE", cache)
    monkeypatch.setattr(molgraph, "CACHE", cache)
    monkeypatch.setattr(molstore, "CACHE", cache)
    monkeypatch.setattr(structure_graph, "CACHE", cache)


@pytest.fixture
def deny_cuda(monkeypatch):
    """The test's code path must not touch CUDA. Other tests in the same process may already have initialised it,
    so trap any attempt (`torch.cuda._lazy_init` is called on every CUDA entry) instead of reading the global flag."""
    import torch

    was = torch.cuda.is_initialized()

    def deny():
        raise AssertionError("code path attempted CUDA initialisation")

    monkeypatch.setattr(torch.cuda, "_lazy_init", deny)
    yield
    assert torch.cuda.is_initialized() == was


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    """Compiled code objects and their recompile counts are process-global: without a reset, one test's compiles
    count against another's `recompile_limit` (a hard failure under fullgraph)."""
    yield
    import sys

    if "torch" in sys.modules:
        sys.modules["torch"]._dynamo.reset()
