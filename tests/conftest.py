import os

# Tests must be near-free on a shared machine: native thread pools default to every core, so a single test process
# (or several in parallel) would otherwise run dozens of threads. Set before numpy, torch, polars or numba load.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS", "NUMBA_NUM_THREADS",
             "RAYON_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS"):
    os.environ.setdefault(_var, "2")

# GPU work goes through mlq, which sets MLQ_JOB_ID in every job; a local run hides the devices, so GPU-marked tests
# skip. Set before anything initialises CUDA, which reads the variable then. CASMI_ALLOW_LOCAL_GPU=1 overrides it.
GPU_HIDDEN = "MLQ_JOB_ID" not in os.environ and os.environ.get("CASMI_ALLOW_LOCAL_GPU") != "1"
if GPU_HIDDEN:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # Triton kernels then run in Triton's interpreter on host tensors (it decides when a kernel is decorated).
    os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402

# Deterministic cuBLAS for tests that compare runs bitwise (`deterministic`); set before CUDA initialises.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def pytest_report_header(config) -> str | None:
    return "GPU hidden: not an mlq job (no MLQ_JOB_ID); GPU tests skip" if GPU_HIDDEN else None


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
    import casmi.generate.pipeline as pipeline
    import casmi.inverse.data as inverse_data
    import casmi.molgraph as molgraph
    import casmi.molstore as molstore
    import casmi.structure.graph as structure_graph

    cache = tmp_path / "cache"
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
