import contextlib
import inspect
import os
import shutil
import sys
import tempfile
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
THREADS = os.environ.get("CASMI_TEST_THREADS", "1")
for _var in (
    "CASMI_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "POLARS_MAX_THREADS",
    "NUMBA_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "TORCHINDUCTOR_COMPILE_THREADS",
):
    os.environ[_var] = THREADS
os.environ.pop("CASMI_SRC", None)
os.environ["CASMI_PARENT_SRC"] = str(TREE / "src")
os.environ["PYTHONPATH"] = os.pathsep.join([str(TREE / "src"), *filter(None, [os.environ.get("PYTHONPATH")])])
if (_hook := sys.modules.get("casmi_tree")) is not None:
    _hook.SRC, _hook.WHY = str(TREE / "src"), "tests/conftest.py"
sys.path += [str(p) for p in sorted((TREE / "tests").iterdir()) if p.is_dir() and not p.name.startswith(("_", "."))]

_CACHES = Path(tempfile.mkdtemp(prefix=f"casmi-test-caches-{os.getpid()}-"))
_CACHE_LINK = _CACHES / "cache"
(_CACHES / "session").mkdir()
_CACHE_LINK.symlink_to(_CACHES / "session")
os.environ["CASMI_CACHE_ROOT"] = str(_CACHE_LINK)


def gpu_admitted(environ, cgroup: str) -> bool:
    return "MLQ_JOB_ID" in environ or any(
        line.rpartition("/")[2].startswith("casmi-gpu-") for line in cgroup.splitlines()
    )


def _own_cgroup() -> str:
    try:
        return Path("/proc/self/cgroup").read_text()
    except OSError:
        return ""


GPU_ADMITTED = gpu_admitted(os.environ, _own_cgroup())
GPU_HIDDEN = not GPU_ADMITTED and os.environ.get("CASMI_ALLOW_LOCAL_GPU") != "1"


def _hide_gpu() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("TRITON_INTERPRET", "1")


if GPU_HIDDEN:
    _hide_gpu()

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest  # noqa: E402


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "slow(reason): slow test")


def pytest_sessionfinish(session, exitstatus) -> None:
    shutil.rmtree(_CACHES, ignore_errors=True)


_PATH_MEMOS: dict[str, list] = {}


def _takes_path(f) -> bool:
    try:
        return any("Path" in str(p.annotation) for p in inspect.signature(f).parameters.values())
    except (TypeError, ValueError):
        return False


def _clear_path_memos() -> None:
    roots = (str(_CACHE_LINK), str(_CACHES))
    for name, module in list(sys.modules.items()):
        if not name.startswith("casmi") or module is None:
            continue
        if name not in _PATH_MEMOS:
            _PATH_MEMOS[name] = [
                f
                for f in vars(module).values()
                if callable(getattr(f, "cache_clear", None))
                and getattr(f, "__module__", None) == name
                and _takes_path(f)
            ]
        for f in _PATH_MEMOS[name]:
            f.cache_clear()
        for value in list(vars(module).values()):
            if type(value) is dict and value:
                for key in [k for k in value if isinstance(k, (str, Path)) and str(k).startswith(roots)]:
                    del value[key]


def _point_cache_link(target: Path) -> None:
    link = _CACHES / f".link-{target.name}"
    os.symlink(target, link)
    if os.path.isdir(_CACHE_LINK) and not os.path.islink(_CACHE_LINK):
        shutil.rmtree(_CACHE_LINK)
    os.replace(link, _CACHE_LINK)


@pytest.fixture(autouse=True)
def _private_caches():
    target = Path(tempfile.mkdtemp(dir=_CACHES, prefix="t-"))
    _point_cache_link(target)
    yield
    _point_cache_link(_CACHES / "session")
    _clear_path_memos()
    shutil.rmtree(target, ignore_errors=True)


@pytest.fixture
def deterministic():
    import torch

    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


@pytest.fixture
def deny_cuda(monkeypatch):
    import torch

    was = torch.cuda.is_initialized()

    def deny():
        raise AssertionError("code path attempted CUDA initialisation")

    monkeypatch.setattr(torch.cuda, "_lazy_init", deny)
    yield
    assert torch.cuda.is_initialized() == was


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    yield
    torch = sys.modules.get("torch")
    if torch is not None and "torch._dynamo" in sys.modules:
        torch._dynamo.reset()


def pytest_runtest_setup(item) -> None:
    gpu = item.get_closest_marker("gpu") is not None
    if gpu and GPU_HIDDEN:
        pytest.skip("a GPU test: queue it through mlq or gpuscope")
    if gpu:
        import torch

        if not torch.cuda.is_available():
            pytest.skip("a GPU test: this mlq job has no CUDA device")
        with contextlib.suppress(AttributeError):
            torch.utils._triton.has_triton.cache_clear()
