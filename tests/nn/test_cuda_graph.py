"""CUDA graph dispatch and cross-stream input transfer correctness."""
import gc

import numpy as np
import pytest
import torch

from casmi.batchbuf import layout, views
from casmi.cuda_graph import _REGION_BUDGETS, StaticBatch, capture, eager


@pytest.mark.parametrize('deferred', [False, True])
def test_capture_waits_for_dependency_without_adding_or_skipping_calls(monkeypatch, deferred):
    """An early evaluation must not create its own pool before training captures.

    Dispatch is tested with fake streams/graphs and an integer body, without a
    model forward or any CUDA operation. The default eager/capture schedule is
    covered as well as a pool that becomes available after several calls.
    """
    from types import SimpleNamespace

    import casmi.cuda_graph as graphs

    events, bodies, loaded = [], [], []
    ready = False
    shared_pool = object()
    monkeypatch.setattr(torch.cuda, 'Stream', lambda: object())
    monkeypatch.setattr(graphs, 'eager', lambda fn, stream: (events.append('eager'), fn()))

    def capture(fn, pool):
        events.append(('capture', pool))
        return SimpleNamespace(replay=fn)

    monkeypatch.setattr(graphs, 'capture', capture)

    class Step(graphs.GraphedStep):
        def _body(self):
            bodies.append(loaded[-1])

    options = {'capture_ready': lambda: ready} if deferred else {}
    step = Step(SimpleNamespace(load=loaded.append), warmup=1,
                pool=lambda: shared_pool if ready else None, **options)
    for item in range(3):
        step(item)
    assert events == (['eager'] * 3 if deferred else ['eager', ('capture', None)])
    assert bodies == [0, 1, 2]
    ready = True
    step(3)
    step(4)
    assert bodies == [0, 1, 2, 3, 4]
    assert step.calls == 5
    if deferred:
        assert events == ['eager'] * 3 + [('capture', shared_pool)]


class ByteShape:
    def __init__(self, size):
        self.fields = {'bytes': (np.uint8, (size,))}

    def layout(self):
        return layout(self.fields)

    def views(self, buffer):
        return views(buffer, self.layout()[0])


@pytest.mark.gpu
def test_first_host_copy_follows_pending_writes_to_recycled_staging_allocation():
    """Pending allocation-stream writes cannot overwrite the first staged input.

    Deleting tensors permits same-stream allocator reuse while their writes are
    still pending. A new copy stream must wait for that allocation stream even
    though its destination tensor has no initialized contents to preserve.
    """
    size = 1 << 20
    device = torch.device('cuda')
    host = torch.full((size,), 73, dtype=torch.uint8).pin_memory()
    # Other tests may leave equal-sized unused blocks in the cache. Remove
    # those so the two allocations below are the blocks subsequently reused.
    torch.cuda.empty_cache()
    first = torch.empty(size, dtype=torch.uint8, device=device)
    second = torch.empty_like(first)
    pointers = {first.data_ptr(), second.data_ptr()}
    # Queue enough work to let the independent copy stream finish H2D first.
    # This diagnostic uses byte buffers only, without executing a model.
    torch.cuda._sleep(100_000_000)
    first.fill_(11)
    second.fill_(19)
    del first, second
    batch = StaticBatch(ByteShape(size), device)
    batch.load(host)  # makes the staging buffer, on the first host batch
    assert batch.staging.data_ptr() in pointers, 'regression must exercise allocator reuse'
    assert torch.equal(batch.buf.cpu(), host)
    assert torch.equal(batch.staging.cpu(), host)


class FloatShape:
    def __init__(self, rows, cols):
        self.fields = {'x': (np.float32, (rows, cols))}

    def layout(self):
        return layout(self.fields)

    def views(self, buffer):
        return views(buffer, self.layout()[0])


def _mlp_loss(net, x):
    """A forward and backward whose activations dominate memory: the loss and its gradient norm."""
    loss = net(x).square().mean()
    grads = torch.autograd.grad(loss, list(net.parameters()))
    return torch.stack([loss.detach(), torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))])


@pytest.mark.gpu
def test_prewarmed_shapes_share_one_pool_at_the_largest_shapes_memory():
    """Two shapes' graphs warmed (`prewarm`) before either captures into one pool replay what the eager body
    computes, and hold under 1.3x the memory of the larger alone; in a pool each, the same two hold well over it
    (the measure tells the two apart)."""
    import gc

    from casmi.cuda_graph import GraphedStep, prewarm

    device = torch.device('cuda')
    torch.manual_seed(0)
    width = 2048
    net = torch.nn.Sequential(*[m for _ in range(4) for m in (torch.nn.Linear(width, width), torch.nn.GELU())]).to(device)

    class Step(GraphedStep):
        def _body(self):
            self.out = _mlp_loss(net, self.batch.views['x'])

    rows = (16384, 12288)
    hosts = [torch.randn(r, width).numpy().view(np.uint8).reshape(-1) for r in rows]
    hosts = [torch.from_numpy(h.copy()).pin_memory() for h in hosts]

    def graphs(shared):
        handle = torch.cuda.graph_pool_handle()
        return [Step(StaticBatch(FloatShape(r, width), device), warmup=2,
                     pool=(lambda: handle) if shared else (lambda: None)) for r in rows]

    def reserved_after(steps):
        """Memory reserved by the steps' captures (and their static batches), from a clean allocator."""
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved(device)
        made = steps()
        prewarm([(s, h) for s, h in zip(made, hosts, strict=False)])
        for s, h in zip(made, hosts, strict=False):
            s(h)  # captures, then replays
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        used = torch.cuda.memory_reserved(device) - before
        return used, made

    _, made = reserved_after(lambda: graphs(True)[:1])  # one-time costs (cuBLAS workspaces) out of the figures
    del made
    single, made = reserved_after(lambda: graphs(True)[:1])
    del made
    both, made = reserved_after(lambda: graphs(True))
    assert all(s.graph is not None for s in made)
    for s, h in zip(made, hosts, strict=True):  # replays compute what the body computes eagerly
        s(h)
        torch.cuda.synchronize()
        want = _mlp_loss(net, s.batch.views['x'])
        torch.testing.assert_close(s.out, want, rtol=1e-5, atol=1e-6)
    del made
    apart, made = reserved_after(lambda: graphs(False))
    del made
    assert both < 1.3 * single, (both / 2**20, single / 2**20)
    assert apart > 1.5 * single, (apart / 2**20, single / 2**20)
    with pytest.raises(RuntimeError, match='prewarm after a capture'):
        g = graphs(True)[:1]
        prewarm([(g[0], hosts[0])])
        g[0](hosts[0])
        prewarm([(g[0], hosts[0])])


@pytest.mark.gpu
def test_a_call_without_a_buffer_replays_on_inputs_written_in_place():
    """`step(None)` loads nothing: after capture, values written into `batch.views` in place on the current stream
    (as score.py's `index_select(out=)` gathers) are what the replay reads, and `after_load` still sees each call."""
    from casmi.cuda_graph import GraphedStep

    device = torch.device('cuda')

    class Step(GraphedStep):
        def _body(self):
            self.out = self.batch.views['x'].sum(1) * 2

    step = Step(StaticBatch(FloatShape(64, 32), device), warmup=1)
    seen = []
    step.after_load = lambda buf: seen.append(buf.view(torch.float32)[:1].clone())
    source = torch.randn(256, 32, device=device)
    for call in range(4):  # eager, capture, then replays
        rows = torch.randint(0, 256, (64,), device=device)
        torch.cuda._sleep(5_000_000)  # the gather queued behind other work, as a pipeline's is
        torch.index_select(source, 0, rows, out=step.batch.views['x'])
        step(None)
        torch.testing.assert_close(step.out, source[rows].sum(1) * 2, rtol=0, atol=0)
        assert torch.equal(seen[-1], source[rows[:1], :1].reshape(1))
        assert (step.graph is not None) == (call >= 1)
    assert len(seen) == 4 and step.calls == 4


def test_a_second_model_load_finds_the_allocator_setting_in_effect(monkeypatch):
    """`use_expandable_segments` before CUDA starts sets it; a later call (a second model loaded in the process)
    passes when it is set, and fails only when CUDA started without it."""
    import os

    import torch

    from casmi.cuda_graph import use_expandable_segments

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    use_expandable_segments()
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    use_expandable_segments()
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF")
    with pytest.raises(AssertionError, match="precede"):
        use_expandable_segments()


@pytest.mark.gpu
def test_blocking_sync_takes_on_the_primary_context_and_a_late_call_checks_it():
    import os
    import subprocess
    import sys
    from pathlib import Path

    import casmi

    env = os.environ | {"CASMI_SRC": str(Path(casmi.__file__).parents[1])}  # the children import this tree
    probe = ("import ctypes, torch\n"
             "from casmi.cuda_graph import use_blocking_sync\n"
             "use_blocking_sync()\n"
             "torch.ones(1, device='cuda')\n"
             "use_blocking_sync()  # after initialisation: checks the context took the flag\n"
             "flags = ctypes.c_uint()\n"
             "cudart = ctypes.CDLL(f\"libcudart.so.{torch.version.cuda.split('.')[0]}\")\n"
             "assert cudart.cudaGetDeviceFlags(ctypes.byref(flags)) == 0\n"
             "print(flags.value & 7)\n")
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-1] == "4"  # cudaDeviceScheduleBlockingSync
    late = "import torch\nfrom casmi.cuda_graph import use_blocking_sync\ntorch.ones(1, device='cuda')\nuse_blocking_sync()\n"
    late_run = subprocess.run([sys.executable, "-c", late], capture_output=True, text=True, env=env)
    assert late_run.returncode != 0 and "before CUDA initialisation" in late_run.stderr




def _graph_broken(x):
    torch._dynamo.graph_break()  # its resume function is one frame every caller's specialisations add to
    return x + 1


def _toy_classes():
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(()))

        def forward(self, x):
            return x * self.w + 1

    class Sub(Toy):
        pass

    class P(torch.nn.Module):
        def forward(self, x):
            return _graph_broken(x * 2) - 1

    class Q(torch.nn.Module):
        def forward(self, x):
            return _graph_broken(x * 3) - 1

    return Toy, Sub, P, Q


@pytest.fixture
def host_dynamo(monkeypatch):
    """Dynamo's accounting alone, on the host: the eager backend, and no device (Dynamo saves CUDA's RNG state around
    each frame it compiles when a device is visible, which would initialise CUDA in a test without the gpu mark).
    Dynamo's default limit, casmi's fail flag, a fresh cache and no declarations."""
    from casmi import cuda_graph

    compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, mode=None, **kw: compile(fn, backend="eager", **kw))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 8)
    monkeypatch.setattr(torch._dynamo.config, "fail_on_recompile_limit_hit", True)  # casmi's, at import
    monkeypatch.setattr(cuda_graph, "_DECLARED", 0)
    monkeypatch.setattr(cuda_graph, "_REGIONS", {})
    torch._dynamo.reset()
    yield cuda_graph
    torch._dynamo.reset()


@pytest.mark.skipif(not _REGION_BUDGETS, reason="per-region recompile budgets need torch >= 2.11")
def test_each_compiled_region_runs_its_declared_shapes_then_fails_and_nothing_else_changes(host_dynamo):
    """Each region counts its own specialisations (torch >= 2.11): instances of one class (kaggle v7: rebuilt Scorers
    past Dynamo's per-code-object limit), a subclass inheriting the forward, and regions sharing a helper's
    graph-break resume frame each run their declared shapes, together far past Dynamo's default of 8, and the first
    shape past its own declaration fails at once, whatever the others left unused. An undeclared `torch.compile`
    in the process fails past Dynamo's default of 8, as casmi sets at import."""
    cuda_graph = host_dynamo
    Toy, Sub, P, Q = _toy_classes()
    lengths = iter(range(3, 1000))
    toys = [cuda_graph.compile_static(m, variants=3) for m in (*(Toy() for _ in range(5)), Sub())]
    p, q = cuda_graph.compile_static(P(), variants=3), cuda_graph.compile_static(Q(), variants=3)
    for region in (*toys, p, q):  # 24 shapes over one forward and one shared resume frame
        for _ in range(3):
            n = next(lengths)
            assert region(torch.zeros(n)).shape == (n,)
    assert torch._dynamo.config.recompile_limit == 8
    for region in (toys[0], toys[5], p):
        with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
            region(torch.zeros(next(lengths)))
    fn = cuda_graph.compiled(lambda x: x * 2, variants=2, fullgraph=True)  # fullgraph raises past its own limit
    fn(torch.zeros(1)), fn(torch.zeros(2))
    with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
        fn(torch.zeros(3))

    plain = torch.compile(lambda x: x - 1, dynamic=False)  # undeclared: Dynamo's 8, then an error
    for n in range(1, 9):
        assert torch.equal(plain(torch.zeros(n)), -torch.ones(n))
    with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
        plain(torch.zeros(9))


def test_without_region_budgets_compiled_regions_share_the_summed_declaration(host_dynamo, monkeypatch):
    """torch 2.10 (Kaggle's image) has no per-region budget: every `compiled` call runs under the sum of all
    declarations (`_Budgeted`), so regions that keep to theirs run past Dynamo's default of 8, shared frames included,
    and a shape no declaration covers fails at the latest once the sum is spent. The sum is scoped to those calls:
    an undeclared compile keeps Dynamo's default of 8."""
    cuda_graph = host_dynamo
    monkeypatch.setattr(cuda_graph, "_REGION_BUDGETS", False)
    Toy, Sub, P, Q = _toy_classes()
    lengths = iter(range(3, 1000))
    # 2 variants each: 12 over one forward (five Toys and a Sub), 4 over P and Q's shared resume frame; 16 in all.
    toys = [cuda_graph.compile_static(m) for m in (*(Toy() for _ in range(5)), Sub())]
    p, q = cuda_graph.compile_static(P()), cuda_graph.compile_static(Q())
    for region in (*toys, p, q):
        for _ in range(2):
            n = next(lengths)
            assert region(torch.zeros(n)).shape == (n,)
    assert torch._dynamo.config.recompile_limit == 8
    for _ in range(4):  # Toy's forward takes what the declarations leave (12 used of 16), then fails
        toys[0](torch.zeros(next(lengths)))
    with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
        toys[0](torch.zeros(next(lengths)))

    plain = torch.compile(lambda x: x - 1, dynamic=False)  # undeclared: Dynamo's 8, then an error
    for n in range(1, 9):
        assert torch.equal(plain(torch.zeros(n)), -torch.ones(n))
    with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
        plain(torch.zeros(9))


@pytest.mark.skipif(not _REGION_BUDGETS, reason="per-region recompile budgets need torch >= 2.11")
def test_a_site_compiled_anew_at_every_call_reuses_its_region_and_its_entries(host_dynamo):
    """A site that compiles a new instance per call (`forward_scores`, `fast_decode`'s workspaces) takes over the
    region its dead predecessor left: its shapes hit the entries there, as instances of a plain `torch.compile`
    share one cache, so its rebuilds compile once (a region per rebuild would retrace each time, and fail at Dynamo's
    256th compile of one code object). Instances alive together keep regions, and budgets, of their own."""
    import gc

    from torch._dynamo import eval_frame
    from torch._dynamo.utils import counters

    cuda_graph = host_dynamo
    Toy, *_ = _toy_classes()

    def double(x):
        return x * 2

    counters.clear()
    for _ in range(10):
        fn = cuda_graph.compiled(double, variants=2, fullgraph=True)
        assert torch.equal(fn(torch.ones(3)), torch.full((3,), 2.0))
        toy = cuda_graph.compile_static(Toy())
        toy(torch.zeros(4))
        del fn, toy
        gc.collect()
    assert counters["stats"]["unique_graphs"] == 2
    assert eval_frame._get_total_cache_entry_count(double.__code__) == 1
    assert eval_frame._get_total_cache_entry_count(Toy.forward.__code__) == 1

    a, b = cuda_graph.compile_static(Toy(), variants=2), cuda_graph.compile_static(Toy(), variants=2)
    for region, lengths in ((a, (5, 6)), (b, (7, 8))):  # together 4 shapes; each its own 2
        for n in lengths:
            region(torch.zeros(n))
    for region in (a, b):
        with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
            region(torch.zeros(9))


@pytest.mark.skipif(not _REGION_BUDGETS, reason="per-region recompile budgets need torch >= 2.11")
def test_a_stand_in_compile_at_a_site_with_a_free_region_leaves_the_region_free(host_dynamo, monkeypatch):
    """A test's stand-in for `torch.compile` (one returning the function itself) at a site whose region a real compile
    left free is no Dynamo region: it runs as given and claims nothing, as at a site with no region yet, and the next
    real compile there still takes over the free region and its entries. (A stand-in there once raised "torch.compile
    no longer takes its region id", in tests/scripts/test_inverse_scoring_context.py after a GPU test had compiled scoring's
    bodies, which depended on whether a visible GPU had run that test and on when its region's users were collected.)"""
    import gc

    from torch._dynamo import eval_frame

    cuda_graph = host_dynamo

    def double(x):
        return x * 2

    fn = cuda_graph.compiled(double, variants=2, fullgraph=True)
    fn(torch.ones(3))
    (region,) = next(iter(cuda_graph._REGIONS.values()))
    del fn
    gc.collect()
    compile = torch.compile
    with monkeypatch.context() as patch:
        patch.setattr(torch, "compile", lambda fn, **kw: fn)
        assert cuda_graph.compiled(double, variants=2, fullgraph=True) is double
    assert not region.users
    again = cuda_graph.compiled(double, variants=2, fullgraph=True)
    assert again.__wrapped__ is double and torch.equal(again(torch.ones(3)), torch.full((3,), 2.0))
    assert set(region.users) == {again} and torch.compile is compile
    assert eval_frame._get_total_cache_entry_count(double.__code__) == 1


def test_without_region_budgets_a_compiled_function_inlines_into_a_compiled_caller(host_dynamo, monkeypatch):
    """torch 2.10: a `compiled` region called while Dynamo traces another (`fragset._flex` inside a compiled model)
    is its source in the caller's graph, as the plain `torch.compile` it replaces is, not a graph break (an error
    under the caller's fullgraph)."""
    cuda_graph = host_dynamo
    monkeypatch.setattr(cuda_graph, "_REGION_BUDGETS", False)
    inner = cuda_graph.compiled(lambda x: x.sin(), variants=2, fullgraph=True)
    outer = torch.compile(lambda x: inner(x) * 2, fullgraph=True)
    x = torch.linspace(0, 1, 5)
    assert torch.allclose(outer(x), x.sin() * 2)
    assert torch.allclose(inner(x), x.sin())  # and called eagerly, its own compiled region


def test_with_failing_off_a_fullgraph_region_runs_eager_past_its_limit(host_dynamo, monkeypatch):
    """CASMI_RECOMPILE_FAIL=0 (`FAIL_PAST_LIMIT` off) degrades every region past its limit to eager, fullgraph ones
    included, which Dynamo would fail whatever the flag."""
    cuda_graph = host_dynamo
    monkeypatch.setattr(cuda_graph, "FAIL_PAST_LIMIT", False)
    monkeypatch.setattr(torch._dynamo.config, "fail_on_recompile_limit_hit", False)
    fn = cuda_graph.compiled(lambda x: x + 1, variants=2, fullgraph=True)
    for n in range(1, 6):
        assert torch.equal(fn(torch.zeros(n)), torch.ones(n))


# Raw `torch.compile` calls left in src/casmi, each with why it is not `cuda_graph.compiled`: ahead-of-time compiles
# (`.aot_compile`: one fixed signature, no recompile path).
RAW_COMPILES = {
    "f0_runtime.py": 1,
    "one/fread_fixed.py": 1,
    "one/fread_runtime.py": 2,
}


def test_every_compile_in_casmi_goes_through_the_one_budgeted_entry():
    """Every `torch.compile` in src/casmi is `cuda_graph.compiled` (or `compile_static` over it), so every compiled
    region declares its variants and fails past them rather than running eager; the few exceptions are listed.
    (`nn.Module.compile` is not looked for: a method call is not told from `re.compile` by syntax.)"""
    import ast
    from pathlib import Path

    import casmi

    root = Path(casmi.__file__).parent
    found = {}
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        text = path.read_text()
        if rel == "cuda_graph.py" or "compile" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            # torch.compile and torch._dynamo.optimize, called or as a bare decorator, and either imported by name
            if isinstance(node, ast.Attribute) and (
                    (node.attr == "compile" and isinstance(node.value, ast.Name) and node.value.id == "torch")
                    or (node.attr == "optimize" and isinstance(node.value, ast.Attribute)
                        and node.value.attr == "_dynamo")):
                found[rel] = found.get(rel, 0) + 1
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
                assert not {a.name for a in node.names} & {"compile", "optimize"}, (rel, node.lineno)
    assert found == RAW_COMPILES


def test_a_served_kernel_can_run_eager_past_the_limit_instead_of_failing():
    """casmi fails past a region's recompile limit by default (set at import); CASMI_RECOMPILE_FAIL=0, set before
    casmi starts (a served kernel that must degrade, not fail), leaves Dynamo's eager fall back in place."""
    from casmi import cuda_graph

    assert cuda_graph.fail_past_limit({}) and cuda_graph.fail_past_limit({"CASMI_RECOMPILE_FAIL": "1"})
    assert not cuda_graph.fail_past_limit({"CASMI_RECOMPILE_FAIL": "0"})
    assert torch._dynamo.config.fail_on_recompile_limit_hit == cuda_graph.FAIL_PAST_LIMIT


def test_one_libdevice_is_pinned_at_import_and_an_explicit_one_is_kept(monkeypatch):
    """`pin_libdevice` (at import) fixes Triton's bundled libdevice before anything compiles, so the fused EMA's
    `emulate_precision_casts` cannot switch later compiles to the toolkit's (FX cache keys record it); an explicit
    TRITON_LIBDEVICE_PATH stays, and a CPU-only build sets nothing."""
    from pathlib import Path

    from casmi import cuda_graph

    kept = {"TRITON_LIBDEVICE_PATH": "/given/libdevice.10.bc"}
    cuda_graph.pin_libdevice(kept)
    assert kept == {"TRITON_LIBDEVICE_PATH": "/given/libdevice.10.bc"}
    monkeypatch.setattr(torch.version, "cuda", None)
    cpu = {}
    cuda_graph.pin_libdevice(cpu)
    assert cpu == {}
    monkeypatch.undo()
    if torch.version.cuda is None:
        return
    env = {}
    cuda_graph.pin_libdevice(env)
    import triton

    want = Path(triton.__file__).parent / "backends" / "nvidia" / "lib" / "libdevice.10.bc"
    assert env == {"TRITON_LIBDEVICE_PATH": str(want)} and want.is_file()
    import os

    assert os.environ.get("TRITON_LIBDEVICE_PATH")  # this process's, pinned at import


@pytest.mark.gpu
def test_capture_collects_a_dead_cycle_that_holds_a_default_stream_graph():
    """A dead cycle that holds a non-leaf tensor (as a compile's garbage holds a region's inputs) keeps its
    parameters' AccumulateGrad nodes, made on the default stream, alive through side-stream warm-ups. `capture`
    collects the cycle first, so the capture makes its own nodes and succeeds. The collector is off throughout, as
    it may be between any two allocations."""
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    side = torch.cuda.Stream()

    def body():
        lin.weight.grad = lin.bias.grad = None
        lin(x).square().sum().backward()

    was = gc.isenabled()
    gc.disable()
    try:
        cycle = [lin(x)]
        cycle.append(cycle)
        del cycle
        for _ in range(2):
            eager(body, side)
        graph = capture(body)
    finally:
        if was:
            gc.enable()
    graph.replay()
    torch.cuda.synchronize()
    with torch.no_grad():
        expected = (2 * lin(x)).sum(0)  # the bias's gradient of sum(y^2): sum over rows of 2y
    torch.testing.assert_close(lin.bias.grad, expected, rtol=1e-5, atol=1e-6)
