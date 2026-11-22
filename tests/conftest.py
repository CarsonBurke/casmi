"""The suite runs on a shared machine, so every test must be near-free, and tests the code of the tree they sit in.

Set here, before anything imports numpy, torch, polars, numba or casmi, for this process and every subprocess a test
starts (they inherit the environment):
- Native thread pools: CASMI_TEST_THREADS each (default 1), set outright. The venv's casmi_threads.pth has already
  set them to its own default at interpreter start, so a default here would never apply.
- This tree's code: CASMI_SRC and PYTHONPATH name its src (pyproject's `pythonpath = ["src"]` covers this process,
  however pytest is started), so a subprocess, even one run with `python -I`, imports this tree's casmi and not the
  venv's (scripts/host/casmi_tree.py). A test that runs another tree's code sets both for its subprocess.
- Caches: CASMI_CACHE_ROOT is a private link that each test repoints to an empty directory of its own
  (`_private_caches`), so no test reads or extends the repository's cross-run caches (`casmi.cache`), and no test
  sees another's rows: every cache path any module derives (constants, defaults, subprocesses') goes through it.
  The path is the same in every test, so after each test the memoised readers keyed by a path (a function under
  `functools.cache` taking a `Path`) are cleared, and a subprocess still running after its test is reported: it
  would write into the next test's directory.

Per test, outside imports, the call phase's CPU time (all threads, plus waited-for subprocesses) is measured against
CASMI_TEST_CPU_BUDGET seconds (default 2). The tests over it are listed after the run; with CASMI_TEST_CPU_STRICT=1
they fail, unless marked `@pytest.mark.slow(reason=...)`. CPU, not wall time: wall time on a loaded host measures
the host.
"""

import contextlib
import inspect
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
THREADS = os.environ.get("CASMI_TEST_THREADS", "1")
for _var in ("CASMI_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "NUMEXPR_MAX_THREADS", "POLARS_MAX_THREADS", "NUMBA_NUM_THREADS", "RAYON_NUM_THREADS",
             "TORCHINDUCTOR_COMPILE_THREADS"):
    os.environ[_var] = THREADS
os.environ["CASMI_SRC"] = str(TREE / "src")
os.environ["PYTHONPATH"] = os.pathsep.join([str(TREE / "src"), *filter(None, [os.environ.get("PYTHONPATH")])])

_CACHES = Path(tempfile.mkdtemp(prefix="casmi-test-caches-"))
_CACHE_LINK = _CACHES / "cache"
os.environ["CASMI_CACHE_ROOT"] = str(_CACHE_LINK)

# GPU work goes through mlq, which sets MLQ_JOB_ID in every job; a local run hides the devices, so GPU-marked tests
# skip. Set before anything initialises CUDA, which reads the variable then. CASMI_ALLOW_LOCAL_GPU=1 overrides it.
GPU_HIDDEN = "MLQ_JOB_ID" not in os.environ and os.environ.get("CASMI_ALLOW_LOCAL_GPU") != "1"
if GPU_HIDDEN:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Deterministic cuBLAS for tests that compare runs bitwise (`deterministic`); set before CUDA initialises.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import importlib._bootstrap as _bootstrap  # noqa: E402

import pytest  # noqa: E402

CPU_BUDGET = float(os.environ.get("CASMI_TEST_CPU_BUDGET", "2"))
CPU_STRICT = os.environ.get("CASMI_TEST_CPU_STRICT") == "1"
_OVER: list[tuple[str, float]] = []  # (test, CPU-s) over the budget and not marked slow
_STRAYS: list[tuple[str, list[int]]] = []  # (test, pids of its subprocesses still running after it)


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "slow(reason): over the per-test CPU budget, for the reason given")


def pytest_report_header(config) -> list[str]:
    lines = [f"casmi from {TREE / 'src'}; {THREADS} thread(s) per native pool; CPU budget {CPU_BUDGET:g} s a test"
             f" ({'enforced' if CPU_STRICT else 'reported'})"]
    if GPU_HIDDEN:
        lines.append("GPU hidden: not an mlq job (no MLQ_JOB_ID); GPU tests skip")
    return lines


def pytest_sessionfinish(session, exitstatus) -> None:
    shutil.rmtree(_CACHES, ignore_errors=True)


def pytest_terminal_summary(terminalreporter) -> None:
    if _OVER:
        terminalreporter.section(f"over the {CPU_BUDGET:g} CPU-s budget, not marked slow ({len(_OVER)})")
        for nodeid, spent in sorted(_OVER, key=lambda t: -t[1]):
            terminalreporter.line(f"{spent:8.2f}  {nodeid}")
    if _STRAYS:
        terminalreporter.section(f"subprocesses left running after their test ({len(_STRAYS)})")
        for nodeid, pids in _STRAYS:
            terminalreporter.line(f"{nodeid}: {pids}")


def _children() -> set[int]:
    """This process's live child processes, but multiprocessing's forkserver and resource tracker (they serve every
    test)."""
    pids = set()
    for task in Path("/proc/self/task").iterdir():
        with contextlib.suppress(OSError):  # a thread that ended
            pids.update(int(p) for p in (task / "children").read_text().split())
    for name, attr in (("multiprocessing.forkserver", "_forkserver"), ("multiprocessing.resource_tracker",
                                                                         "_resource_tracker")):
        server = getattr(sys.modules.get(name), attr, None)
        pids.discard(getattr(server, "_forkserver_pid", None) or getattr(server, "_pid", None))
    return pids


_PATH_MEMOS: dict[str, list] = {}  # module -> its functools-cached functions taking a Path


def _clear_path_memos() -> None:
    for name, module in list(sys.modules.items()):
        if not name.startswith("casmi") or module is None:
            continue
        if name not in _PATH_MEMOS:
            _PATH_MEMOS[name] = [f for f in vars(module).values() if callable(getattr(f, "cache_clear", None))
                                 and getattr(f, "__module__", None) == name and _takes_path(f)]
        for f in _PATH_MEMOS[name]:
            f.cache_clear()


def _takes_path(f) -> bool:
    try:
        return any("Path" in str(p.annotation) for p in inspect.signature(f).parameters.values())
    except (TypeError, ValueError):
        return False


@pytest.fixture(autouse=True)
def _private_caches(request):
    """Point the cache link at a fresh directory for this test, and remove it after (module docstring)."""
    target = Path(tempfile.mkdtemp(dir=_CACHES, prefix="t-"))
    link = _CACHES / f".{target.name}"
    link.symlink_to(target)
    os.replace(link, _CACHE_LINK)
    before = _children()
    yield
    _clear_path_memos()
    if strays := sorted(_children() - before):
        _STRAYS.append((request.node.nodeid, strays))
    shutil.rmtree(target, ignore_errors=True)


@pytest.fixture
def deterministic():
    """Deterministic kernels (no atomics in reductions), so identical computations agree bitwise."""
    import torch

    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


def pytest_runtest_setup(item) -> None:
    """Every test not marked gpu runs with deterministic algorithms where torch is loaded (every test module that
    uses torch imports it at collection): CPU float accumulation through `index_put_(accumulate=True)` (the backward
    of an indexed gather, `x[idx]`) otherwise adds in parallel with atomics, and the same backward differed run to
    run by a few ulp (omni2, data/tmp/omni2_20261121/flaky: up to 1.09 of test_omni_loss_is_the_same_in_a_padded_shape's
    tolerance, 1 in 12 runs). A CPU test's comparisons are then of the arithmetic it claims to test, not of thread
    timing. GPU tests choose for themselves (the flag changes Inductor's kernels and refuses some CUDA ops). Torch is
    never imported for this."""
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.use_deterministic_algorithms(item.get_closest_marker("gpu") is None)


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
    torch = sys.modules.get("torch")
    if torch is not None and "torch._dynamo" in sys.modules:
        torch._dynamo.reset()


class _Imports:
    """CPU time spent loading modules (the outermost `import` only): a module's first import is paid by whichever
    test happens to run first, so the budget leaves it out."""

    def __init__(self):
        self.cpu, self._depth, self._find_and_load = 0.0, 0, _bootstrap._find_and_load
        _bootstrap._find_and_load = self._timed

    def _timed(self, name, import_):
        if self._depth:
            return self._find_and_load(name, import_)
        self._depth, start = 1, time.process_time()
        try:
            return self._find_and_load(name, import_)
        finally:
            self._depth = 0
            self.cpu += time.process_time() - start


_IMPORTS = _Imports()


def _cpu() -> float:
    t = os.times()
    return time.process_time() + t.children_user + t.children_system - _IMPORTS.cpu


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    start = _cpu()
    try:
        return (yield)
    finally:
        item.user_properties.append(("cpu_s", round(_cpu() - start, 3)))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Measure a test's call phase against the CPU budget (outside imports): listed after the run, failed under
    CASMI_TEST_CPU_STRICT=1, unless marked slow."""
    report = yield
    if call.when == "setup":
        item.stash[_SETUP] = _cpu()
    elif call.when == "call" and report.passed and CPU_BUDGET > 0:
        spent = _cpu() - item.stash.get(_SETUP, _cpu())
        slow = item.get_closest_marker("slow")
        if slow is None and spent > CPU_BUDGET:
            _OVER.append((item.nodeid, spent))
        if slow is None and spent > CPU_BUDGET and CPU_STRICT:
            report.outcome = "failed"
            report.longrepr = (f"{item.nodeid} used {spent:.2f} CPU-s outside imports, over the {CPU_BUDGET:g} s "
                               f"budget: make it cheaper (smaller fixture, no compile, no subprocess) or mark it "
                               f"@pytest.mark.slow(reason=...)")
        elif slow is not None and not (slow.kwargs.get("reason") or slow.args):
            report.outcome = "failed"
            report.longrepr = f"{item.nodeid}: @pytest.mark.slow needs a reason"
    return report


_SETUP = pytest.StashKey[float]()
