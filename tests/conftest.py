"""The suite runs on a shared machine, so every test must be near-free, and tests the code of the tree they sit in.

Set here, before anything imports numpy, torch, polars, numba or casmi, for this process and every subprocess a test
starts (they inherit the environment):
- Native thread pools: CASMI_TEST_THREADS each (default 1), set outright. The venv's casmi_threads.pth has already
  set them to its own default at interpreter start, so a default here would never apply.
- This tree's code: pyproject's `pythonpath = ["src"]` puts its src first in this process however pytest is started
  (and this sets the venv hook's `SRC` to it); PYTHONPATH and CASMI_PARENT_SRC name it for subprocesses, so one run
  with `python -I` imports this tree's casmi too, not the venv's (scripts/host/casmi_tree.py). A subprocess running
  another tree's script runs that tree's; one meant to run another tree's code by its cwd alone sets PYTHONPATH.
- Caches: CASMI_CACHE_ROOT is a private link that each test repoints to an empty directory of its own
  (`_private_caches`), so no test reads or extends the repository's cross-run caches (`casmi.cache`), and no test
  sees another's rows: every cache path any module derives (constants, defaults, subprocesses') goes through it.
  The path is the same in every test, so after each test the memoised readers keyed by it are dropped (functions
  under `functools.cache` taking a `Path`; entries of module-level dicts keyed by a path under it), and a subprocess
  still running after its test is listed: it would write into the session directory. Outside tests (module and
  session fixtures) the link names a session directory; what a module fixture writes there through it is not seen
  by its tests, which each get an empty one.

A test that needs a CUDA device is marked `@pytest.mark.gpu` and declares nothing else: it runs in an mlq job with a
device and skips anywhere else, and a test not so marked that initialises CUDA fails (`pytest_runtest_call`), so
`-m gpu` is every GPU test and `-m "not gpu"` touches no GPU.

Per test, the call phase's CPU time (all threads, waited-for subprocesses and forkserver workers) outside imports
and numba compiles (first-use costs, paid by whichever test runs first) is measured against CASMI_TEST_CPU_BUDGET
seconds (default 2). The tests over it are listed after the run; with CASMI_TEST_CPU_STRICT=1 they fail, unless
marked `@pytest.mark.slow(reason=...)`. CPU, not wall time: wall time on a loaded host measures the host.

Per test, too, the peak memory over its start, less what module loads add (first uses again), is measured against
CASMI_TEST_MEM_BUDGET MB (default 300), and the tests over it are listed after the run (report only). The peak is the
larger of this process's (`VmHWM`, reset per test through `/proc/self/clear_refs`) and, when the run has a cgroup to
itself (`scripts/host/cpujob`, `systemd-run --scope`), the cgroup's (`memory.peak`, reset per test), which counts its
subprocesses, pool workers and the tmpfs files it writes. After the run come the files costing the most CPU and memory.
With CASMI_TEST_USAGE=path, every test's CPU, peak and the resident size after it go to that TSV as each test ends, so
a run killed for its memory still names the tests before it and shows what they left resident.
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
os.environ.pop("CASMI_SRC", None)  # it would override the script rule in every subprocess
os.environ["CASMI_PARENT_SRC"] = str(TREE / "src")
os.environ["PYTHONPATH"] = os.pathsep.join([str(TREE / "src"), *filter(None, [os.environ.get("PYTHONPATH")])])
if (_hook := sys.modules.get("casmi_tree")) is not None:
    _hook.SRC, _hook.WHY = str(TREE / "src"), "tests/conftest.py"
# Test files sit in areas (tests/core, tests/models, ...: `casmi.lab.layout`) but share one module namespace, as when
# they all sat in tests/: a test imports another's helpers by its bare name (`from test_e2s_kpack import ...`).
sys.path += [str(p) for p in sorted((TREE / "tests").iterdir()) if p.is_dir() and not p.name.startswith(("_", "."))]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


for _old in Path(tempfile.gettempdir()).glob("casmi-test-caches-*-*"):  # left by an interrupted session
    with contextlib.suppress(ValueError):
        if not _alive(int(_old.name.split("-")[3])):
            shutil.rmtree(_old, ignore_errors=True)
_CACHES = Path(tempfile.mkdtemp(prefix=f"casmi-test-caches-{os.getpid()}-"))
_CACHE_LINK = _CACHES / "cache"
(_CACHES / "session").mkdir()
_CACHE_LINK.symlink_to(_CACHES / "session")
os.environ["CASMI_CACHE_ROOT"] = str(_CACHE_LINK)



def gpu_admitted(environ, cgroup: str) -> bool:
    """Whether a process with this environment and /proc/self/cgroup was admitted to the card: an mlq job (mlq sets
    MLQ_JOB_ID in every job), or one in a scope gpuscope's ledger admitted outside mlq (`casmi-gpu-*`,
    scripts/host/gpuscope's SCOPE_PREFIX; read from the cgroup, not the environment, so a process that left the
    scope is not taken for one in it)."""
    return "MLQ_JOB_ID" in environ or any(line.rpartition("/")[2].startswith("casmi-gpu-")
                                          for line in cgroup.splitlines())


def _own_cgroup() -> str:
    try:
        return Path("/proc/self/cgroup").read_text()
    except OSError:
        return ""


# GPU work goes through mlq or gpuscope; any other run hides the devices, so GPU-marked tests skip. Set before
# anything initialises CUDA, which reads the variable then. CASMI_ALLOW_LOCAL_GPU=1 overrides it.
GPU_ADMITTED = gpu_admitted(os.environ, _own_cgroup())
GPU_HIDDEN = not GPU_ADMITTED and os.environ.get("CASMI_ALLOW_LOCAL_GPU") != "1"


def _hide_gpu() -> None:
    """Hide the devices; Triton kernels then run in Triton's interpreter on host tensors (it decides when a kernel is
    decorated, so this runs before collection imports them)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("TRITON_INTERPRET", "1")


if GPU_HIDDEN:
    _hide_gpu()

# Deterministic cuBLAS for tests that compare runs bitwise (`deterministic`); set before CUDA initialises.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import importlib._bootstrap as _bootstrap  # noqa: E402

import pytest  # noqa: E402

CPU_BUDGET = float(os.environ.get("CASMI_TEST_CPU_BUDGET", "2"))
CPU_STRICT = os.environ.get("CASMI_TEST_CPU_STRICT") == "1"
MEM_BUDGET = float(os.environ.get("CASMI_TEST_MEM_BUDGET", "300"))  # MB
_OVER: list[tuple[str, float]] = []  # (test, CPU-s) over the budget and not marked slow
_USAGE: list[tuple[str, float, float, float | None]] = []  # (test, CPU-s, own peak MB, cgroup peak MB) of every test
_STRAYS: list[tuple[str, list[int]]] = []  # (test, pids of its subprocesses still running after it)


_USAGE_TSV = None  # CASMI_TEST_USAGE's file, a row written as each test ends


def _selects_no_gpu_test(markexpr: str) -> bool:
    """Whether `-m markexpr` deselects every test marked gpu, whatever other marks it carries."""
    if not markexpr:
        return False
    from _pytest.mark.expression import Expression

    expr = Expression.compile(markexpr)
    return not any(expr.evaluate(lambda name, others=others, **_: name == "gpu" or others) for others in (False, True))


def pytest_configure(config) -> None:
    """A run that selects no GPU test (`-m "not gpu"`) hides the devices even in an mlq job: torch.compile saves and
    restores the CUDA RNG state around every frame it compiles when a device is visible, which initialises CUDA in a
    CPU-only test (mlq 23211: two CPU tests compiling on the CPU, failed by `pytest_runtest_call`), and a CPU job,
    admitted with no VRAM, would hold a CUDA context. Set here, before collection imports torch's users; conftest
    itself imports torch only inside hooks."""
    global _USAGE_TSV, GPU_HIDDEN
    if not GPU_HIDDEN and _selects_no_gpu_test(config.getoption("markexpr") or ""):
        GPU_HIDDEN = True
        _hide_gpu()
    config.addinivalue_line("markers", "slow(reason): over the per-test CPU budget, for the reason given")
    if out := os.environ.get("CASMI_TEST_USAGE"):
        _USAGE_TSV = open(out, "w", buffering=1)  # noqa: SIM115 (open for the session, closed at its finish)
        _USAGE_TSV.write("test\tcpu_s\tmb\tcgroup_mb\trss_mb\n")


def pytest_report_header(config) -> list[str]:
    lines = [f"casmi from {TREE / 'src'}; {THREADS} thread(s) per native pool; CPU budget {CPU_BUDGET:g} s a test"
             f" ({'enforced' if CPU_STRICT else 'reported'}); memory budget {MEM_BUDGET:g} MB a test (reported, "
             f"{'this process and its cgroup' if _CGROUP.fd is not None else 'this process only: no cgroup of its own'})"]
    if GPU_HIDDEN:
        lines.append("GPU hidden: " + ("not an mlq job or a gpuscope scope; GPU tests skip" if not GPU_ADMITTED
                                       else "this run selects no GPU test"))
    return lines


def pytest_sessionfinish(session, exitstatus) -> None:
    shutil.rmtree(_CACHES, ignore_errors=True)
    if _USAGE_TSV is not None:
        _USAGE_TSV.close()


def pytest_terminal_summary(terminalreporter) -> None:
    if _OVER:
        terminalreporter.section(f"over the {CPU_BUDGET:g} CPU-s budget, not marked slow ({len(_OVER)})")
        for nodeid, spent in sorted(_OVER, key=lambda t: -t[1]):
            terminalreporter.line(f"{spent:8.2f}  {nodeid}")
    heavy = sorted(((max(own, group or 0), nodeid) for nodeid, _, own, group in _USAGE
                    if max(own, group or 0) > MEM_BUDGET), reverse=True)
    if heavy:
        terminalreporter.section(f"over the {MEM_BUDGET:g} MB memory budget ({len(heavy)})")
        for mb, nodeid in heavy:
            terminalreporter.line(f"{mb:8.0f}  {nodeid}")
    files: dict[str, list[float]] = {}
    for nodeid, cpu, own, group in _USAGE:
        total = files.setdefault(nodeid.split("::")[0], [0.0, 0.0])
        total[0], total[1] = total[0] + cpu, max(total[1], own, group or 0)
    if len(files) > 1:
        terminalreporter.section("the costliest files: CPU-s (all tests), MB (largest test's peak)")
        top = sorted(files, key=lambda f: -files[f][0])[:10]
        top += [f for f in sorted(files, key=lambda f: -files[f][1])[:10] if f not in top]
        for name in top:
            terminalreporter.line(f"{files[name][0]:8.2f} {files[name][1]:8.0f}  {name}")
    if _STRAYS:
        terminalreporter.section(f"subprocesses left running after their test ({len(_STRAYS)})")
        for nodeid, pids in _STRAYS:
            terminalreporter.line(f"{nodeid}: {pids}")


def _forkserver() -> int | None:
    server = getattr(sys.modules.get("multiprocessing.forkserver"), "_forkserver", None)
    return getattr(server, "_forkserver_pid", None)


# The hooks below read /proc with os-level calls, not pathlib: a test may patch Path's methods (`Path.open`) for the
# duration of its call, which these run within.


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _children(pid: int | str = "self") -> set[int]:
    """The live (not zombie) child processes of `pid`."""
    pids = set()
    with contextlib.suppress(OSError):  # gone
        for task in os.listdir(f"/proc/{pid}/task"):
            with contextlib.suppress(OSError):  # a thread that ended
                pids.update(int(p) for p in _read(f"/proc/{pid}/task/{task}/children").split())
    return {p for p in pids if _state(p) not in ("Z", None)}


def _stat(pid: int) -> list[str] | None:
    """/proc/`pid`/stat's fields after the command name (field 3 on), or None if it is gone."""
    try:
        return _read(f"/proc/{pid}/stat").rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None


def _state(pid: int) -> str | None:
    fields = _stat(pid)
    return fields[0] if fields else None


def _strays() -> set[int]:
    """Processes that may outlive a test: this process's children, but multiprocessing's forkserver and resource
    tracker (they serve every test), and the forkserver's workers."""
    server = _forkserver()
    tracker = getattr(getattr(sys.modules.get("multiprocessing.resource_tracker"), "_resource_tracker", None), "_pid",
                      None)
    return (_children() - {server, tracker}) | (_children(server) if server else set())


_PATH_MEMOS: dict[str, list] = {}  # module -> its functools-cached functions taking a Path


def _clear_path_memos() -> None:
    """Drop what casmi's modules memoised by a path: functools caches of functions taking a Path (all their
    entries), and the entries of module-level dicts keyed by a path under the cache link (`molstore._GRAPHS`)."""
    roots = (str(_CACHE_LINK), str(_CACHES))
    for name, module in list(sys.modules.items()):
        if not name.startswith("casmi") or module is None:
            continue
        if name not in _PATH_MEMOS:
            _PATH_MEMOS[name] = [f for f in vars(module).values() if callable(getattr(f, "cache_clear", None))
                                 and getattr(f, "__module__", None) == name and _takes_path(f)]
        for f in _PATH_MEMOS[name]:
            f.cache_clear()
        for value in list(vars(module).values()):
            if type(value) is dict and value:
                for key in [k for k in value if isinstance(k, (str, Path)) and str(k).startswith(roots)]:
                    del value[key]


def _takes_path(f) -> bool:
    try:
        return any("Path" in str(p.annotation) for p in inspect.signature(f).parameters.values())
    except (TypeError, ValueError):
        return False


def _point_cache_link(target: Path) -> None:
    """Repoint the cache link at `target` in one step (a link renamed over it)."""
    link = _CACHES / f".link-{target.name}"
    os.symlink(target, link)
    if os.path.isdir(_CACHE_LINK) and not os.path.islink(_CACHE_LINK):  # something replaced the link with a directory
        shutil.rmtree(_CACHE_LINK)
    os.replace(link, _CACHE_LINK)


@pytest.fixture(autouse=True)
def _private_caches(request):
    """Point the cache link at a fresh directory for this test, and back at the session directory after it (module
    and session fixtures set up between tests write there), then remove the test's (module docstring)."""
    target = Path(tempfile.mkdtemp(dir=_CACHES, prefix="t-"))
    _point_cache_link(target)
    before = _strays()
    yield
    _point_cache_link(_CACHES / "session")
    _clear_path_memos()
    if strays := sorted(_strays() - before):
        _STRAYS.append((request.node.nodeid, strays))
    shutil.rmtree(target, ignore_errors=True)


@pytest.fixture
def kin_checkpoint():
    """`kin_checkpoint(path, cfg, adducts, seed=1)` writes a rung 2 kinetics checkpoint (test_omni_train's and
    test_omni_density_floor's)."""
    return _kin_checkpoint


def _kin_checkpoint(path, cfg, adducts, seed=1):
    """A rung 2 kinetics checkpoint as `ktrain` writes it (`KNet`'s forward model under `f.`, its library weights
    with it), from a Q-off kinetics omni model's S and E (perturbed: zero-initialised outputs would hide a miss)."""
    import dataclasses

    import torch

    from casmi.omni.model import OmniConfig, OmniModel

    torch.manual_seed(seed)
    src = OmniModel(OmniConfig(cfg, emission="kinetics", adducts=adducts, prior="none"))
    for p in src.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    f = {f"f.{k}": t for k, t in src.structure.encoder.state_dict().items()}
    f |= {f"f.kinetics.{k}": t for k, t in src.structure.rows.state_dict().items()}
    f |= {f"f.{k}": t for k, t in src.emission.state_dict().items()}
    lib = {"f.cond.lib.weight": torch.randn(3, cfg.d_model), "f.acquisition.r_lib": torch.randn(3),
           "f.acquisition.log_t_lib": torch.randn(3)}
    torch.save({"model": f | lib, "weights": "ema", "step": 7, "config": {},
                "model_config": dataclasses.asdict(cfg) | {"library": True, "head": "kinetics", "adducts": adducts}}, path)
    return src


@pytest.fixture
def deterministic():
    """Deterministic kernels (no atomics in reductions), so identical computations agree bitwise."""
    import torch

    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


def pytest_runtest_setup(item) -> None:
    """A test marked gpu runs only in an mlq job with a CUDA device, and skips anywhere else: the mark is the whole
    of what a GPU test declares (no skipif of its own), so `-m gpu` selects every GPU test and `-m "not gpu"` none.

    Every test not marked gpu runs with deterministic algorithms where torch is loaded (every test module that
    uses torch imports it at collection): CPU float accumulation through `index_put_(accumulate=True)` (the backward
    of an indexed gather, `x[idx]`) otherwise adds in parallel with atomics, and the same backward differed run to
    run by a few ulp (omni2, data/tmp/omni2_20261121/flaky: up to 1.09 of test_omni_loss_is_the_same_in_a_padded_shape's
    tolerance, 1 in 12 runs). A CPU test's comparisons are then of the arithmetic it claims to test, not of thread
    timing. GPU tests choose for themselves (the flag changes Inductor's kernels and refuses some CUDA ops). Torch is
    imported for a GPU test only."""
    gpu = item.get_closest_marker("gpu") is not None
    if gpu and GPU_HIDDEN:
        pytest.skip("a GPU test: queue it through mlq or gpuscope")
    if gpu:
        import torch

        if not torch.cuda.is_available():
            pytest.skip("a GPU test: this mlq job has no CUDA device")
        # Cached for the process, and False if first asked while a CPU test stubbed `torch.cuda.is_available`
        # (test_cuda_graph's host_dynamo, ...): every later GPU test's Inductor compile would then fail TritonMissing.
        torch.utils._triton.has_triton.cache_clear()
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.use_deterministic_algorithms(not gpu)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """A test not marked gpu that initialises CUDA fails: it would use a GPU in a run with no admission for one (a
    CPU runner inside an mlq job, `-m "not gpu"`). CUDA's first initialisation in a process goes through
    `torch.cuda._lazy_init`, which refuses for the call; a test that imports torch in its body is caught after it."""
    if item.get_closest_marker("gpu") is not None:
        return (yield)
    torch = sys.modules.get("torch")
    was = torch is not None and torch.cuda.is_initialized()
    if torch is not None:
        lazy_init, initialized = torch.cuda._lazy_init, torch.cuda.is_initialized  # the real ones: a test may patch

        def refuse():
            raise AssertionError(f"{item.nodeid} initialises CUDA without the gpu mark: mark it @pytest.mark.gpu")

        torch.cuda._lazy_init = refuse
    try:
        result = yield
    finally:
        if torch is not None:
            torch.cuda._lazy_init = lazy_init
    if torch is None and (torch := sys.modules.get("torch")) is not None:
        initialized = torch.cuda.is_initialized  # torch imported in the test body: read as the test left it
    if not was and torch is not None and initialized():
        raise AssertionError(f"{item.nodeid} initialised CUDA without the gpu mark: mark it @pytest.mark.gpu")
    return result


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


class _FirstUse:
    """CPU time spent loading modules and compiling numba functions (the outermost only): first-use costs, paid by
    whichever test happens to run first, so the budget leaves them out."""

    def __init__(self):
        self.cpu, self.rss, self._depth, self._numba = 0.0, 0, 0, False
        _bootstrap._find_and_load = self.timed(_bootstrap._find_and_load)

    def timed(self, f):
        def timed(*args, **kwargs):
            if self._depth:
                return f(*args, **kwargs)
            self._depth, start, rss = 1, time.process_time(), _rss()
            try:
                return f(*args, **kwargs)
            finally:
                self._depth = 0
                self.cpu += time.process_time() - start
                self.rss += max(0, _rss() - rss)
        return timed

    def watch_numba(self) -> None:
        dispatcher = sys.modules.get("numba.core.dispatcher")
        if dispatcher is not None and not self._numba:
            self._numba = True
            dispatcher.Dispatcher.compile = self.timed(dispatcher.Dispatcher.compile)


_PAGE = os.sysconf("SC_PAGE_SIZE")
_MB = 1e6


def _rss() -> int:
    """This process's resident bytes now."""
    return int(_read("/proc/self/statm").split()[1]) * _PAGE


def _own_peak_reset() -> int:
    """Reset this process's peak resident size (`VmHWM`) to its current one, and return that."""
    fd = os.open("/proc/self/clear_refs", os.O_WRONLY)
    try:
        os.write(fd, b"5")
    finally:
        os.close(fd)
    return _rss()


def _own_peak() -> int:
    for line in _read("/proc/self/status").splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return 0


def _descends(pid: int, ancestor: int) -> bool:
    while pid > 1:
        if pid == ancestor:
            return True
        fields = _stat(pid)
        if not fields:
            return False
        pid = int(fields[1])
    return False


class _CgroupPeak:
    """The peak memory of this run's cgroup since the last `reset`, when the cgroup holds this process and its
    descendants only (a `systemd-run --scope` of its own). `memory.peak` resets for reads through the descriptor
    that wrote to it (Linux 6.12 and later); `fd` is None where the cgroup is shared or the kernel cannot."""

    def __init__(self):
        self.fd, self.path = None, None
        with contextlib.suppress(OSError, ValueError, IndexError):
            path = "/sys/fs/cgroup" + _read("/proc/self/cgroup").split("::", 1)[1].strip()
            if all(_descends(int(pid), os.getpid()) for pid in _read(path + "/cgroup.procs").split()):
                fd = os.open(path + "/memory.peak", os.O_RDWR)
                try:
                    os.write(fd, b"reset")
                except OSError:
                    os.close(fd)
                    return
                self.fd, self.path = fd, path

    def reset(self) -> int:
        """Reset the peak to the cgroup's current memory, and return that."""
        os.write(self.fd, b"reset")
        return int(_read(self.path + "/memory.current"))

    def peak(self) -> int:
        return int(os.pread(self.fd, 64, 0))


_FIRST_USE = _FirstUse()
_CGROUP = _CgroupPeak()
_TICK = os.sysconf("SC_CLK_TCK")


def _waited_cpu(pid: int) -> float:
    """CPU of the children `pid` has waited for (/proc stat cutime + cstime)."""
    fields = _stat(pid)
    return (int(fields[13]) + int(fields[14])) / _TICK if fields else 0.0


def _cpu() -> float:
    """This process's CPU, its waited-for children's and the forkserver's reaped workers', less first uses."""
    t, server = os.times(), _forkserver()
    workers = _waited_cpu(server) if server else 0.0
    return time.process_time() + t.children_user + t.children_system + workers - _FIRST_USE.cpu


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    _FIRST_USE.watch_numba()
    item.stash[_START] = _cpu()
    item.stash[_MEM] = (_own_peak_reset(), _CGROUP.reset() if _CGROUP.fd is not None else None, _FIRST_USE.rss)
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Measure a test's call phase against the CPU budget (outside imports): listed after the run, failed under
    CASMI_TEST_CPU_STRICT=1, unless marked slow."""
    report = yield
    if call.when == "teardown":  # the whole test, fixtures included; on the report, where the junit xml reads it
        own, group, loads = item.stash[_MEM]
        loads = _FIRST_USE.rss - loads
        cpu, own = _cpu() - item.stash[_START], max(0, _own_peak() - own - loads) / _MB
        group = None if group is None else max(0, _CGROUP.peak() - group - loads) / _MB
        _USAGE.append((item.nodeid, cpu, own, group))
        if _USAGE_TSV is not None:
            _USAGE_TSV.write(f"{item.nodeid}\t{cpu:.3f}\t{own:.1f}\t{'' if group is None else f'{group:.1f}'}"
                             f"\t{_rss() / _MB:.0f}\n")
        report.user_properties += [("cpu_s", round(cpu, 3)), ("mb", round(own, 1))] + (
            [] if group is None else [("cgroup_mb", round(group, 1))])
    elif call.when == "setup":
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
_START = pytest.StashKey[float]()
_MEM = pytest.StashKey[tuple[int, int | None, int]]()
