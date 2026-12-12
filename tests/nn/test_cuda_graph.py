import gc

import numpy as np
import pytest
import torch

from casmi.batchbuf import layout, views
from casmi.cuda_graph import _REGION_BUDGETS, StaticBatch, capture, eager


@pytest.mark.parametrize('deferred', [False, True])
def test_capture_waits_for_dependency_without_adding_or_skipping_calls(monkeypatch, deferred):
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
    size = 1 << 20
    device = torch.device('cuda')
    host = torch.full((size,), 73, dtype=torch.uint8).pin_memory()
    torch.cuda.empty_cache()
    first = torch.empty(size, dtype=torch.uint8, device=device)
    second = torch.empty_like(first)
    pointers = {first.data_ptr(), second.data_ptr()}
    torch.cuda._sleep(100_000_000)
    first.fill_(11)
    second.fill_(19)
    del first, second
    batch = StaticBatch(ByteShape(size), device)
    batch.load(host)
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
    loss = net(x).square().mean()
    grads = torch.autograd.grad(loss, list(net.parameters()))
    return torch.stack([loss.detach(), torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))])


@pytest.mark.gpu
def test_prewarmed_shapes_share_one_pool_at_the_largest_shapes_memory():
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
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved(device)
        made = steps()
        prewarm([(s, h) for s, h in zip(made, hosts, strict=False)])
        for s, h in zip(made, hosts, strict=False):
            s(h)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        used = torch.cuda.memory_reserved(device) - before
        return used, made

    _, made = reserved_after(lambda: graphs(True)[:1])
    del made
    single, made = reserved_after(lambda: graphs(True)[:1])
    del made
    both, made = reserved_after(lambda: graphs(True))
    assert all(s.graph is not None for s in made)
    for s, h in zip(made, hosts, strict=True):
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
    from casmi.cuda_graph import GraphedStep

    device = torch.device('cuda')

    class Step(GraphedStep):
        def _body(self):
            self.out = self.batch.views['x'].sum(1) * 2

    step = Step(StaticBatch(FloatShape(64, 32), device), warmup=1)
    seen = []
    step.after_load = lambda buf: seen.append(buf.view(torch.float32)[:1].clone())
    source = torch.randn(256, 32, device=device)
    for call in range(4):
        rows = torch.randint(0, 256, (64,), device=device)
        torch.cuda._sleep(5_000_000)
        torch.index_select(source, 0, rows, out=step.batch.views['x'])
        step(None)
        torch.testing.assert_close(step.out, source[rows].sum(1) * 2, rtol=0, atol=0)
        assert torch.equal(seen[-1], source[rows[:1], :1].reshape(1))
        assert (step.graph is not None) == (call >= 1)
    assert len(seen) == 4 and step.calls == 4


def test_a_second_model_load_finds_the_allocator_setting_in_effect(monkeypatch):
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

    env = os.environ | {"CASMI_SRC": str(Path(casmi.__file__).parents[1])}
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
    assert out.stdout.split()[-1] == "4"
    late = "import torch\nfrom casmi.cuda_graph import use_blocking_sync\ntorch.ones(1, device='cuda')\nuse_blocking_sync()\n"
    late_run = subprocess.run([sys.executable, "-c", late], capture_output=True, text=True, env=env)
    assert late_run.returncode != 0 and "before CUDA initialisation" in late_run.stderr


def _graph_broken(x):
    torch._dynamo.graph_break()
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
    from casmi import cuda_graph

    compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, mode=None, **kw: compile(fn, backend="eager", **kw))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 8)
    monkeypatch.setattr(torch._dynamo.config, "fail_on_recompile_limit_hit", True)
    monkeypatch.setattr(cuda_graph, "_DECLARED", 0)
    monkeypatch.setattr(cuda_graph, "_REGIONS", {})
    torch._dynamo.reset()
    yield cuda_graph
    torch._dynamo.reset()


@pytest.mark.skipif(not _REGION_BUDGETS, reason="per-region recompile budgets need torch >= 2.11")
def test_each_compiled_region_runs_its_declared_shapes_then_fails_and_nothing_else_changes(host_dynamo):
    cuda_graph = host_dynamo
    Toy, Sub, P, Q = _toy_classes()
    lengths = iter(range(3, 1000))
    toys = [cuda_graph.compile_static(m, variants=3) for m in (*(Toy() for _ in range(5)), Sub())]
    p, q = cuda_graph.compile_static(P(), variants=3), cuda_graph.compile_static(Q(), variants=3)
    for region in (*toys, p, q):
        for _ in range(3):
            n = next(lengths)
            assert region(torch.zeros(n)).shape == (n,)
    assert torch._dynamo.config.recompile_limit == 8
    for region in (toys[0], toys[5], p):
        with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
            region(torch.zeros(next(lengths)))
    fn = cuda_graph.compiled(lambda x: x * 2, variants=2, fullgraph=True)
    fn(torch.zeros(1)), fn(torch.zeros(2))
    with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
        fn(torch.zeros(3))

    plain = torch.compile(lambda x: x - 1, dynamic=False)
    for n in range(1, 9):
        assert torch.equal(plain(torch.zeros(n)), -torch.ones(n))
    with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
        plain(torch.zeros(9))


def test_without_region_budgets_compiled_regions_share_the_summed_declaration(host_dynamo, monkeypatch):
    cuda_graph = host_dynamo
    monkeypatch.setattr(cuda_graph, "_REGION_BUDGETS", False)
    Toy, Sub, P, Q = _toy_classes()
    lengths = iter(range(3, 1000))
    toys = [cuda_graph.compile_static(m) for m in (*(Toy() for _ in range(5)), Sub())]
    p, q = cuda_graph.compile_static(P()), cuda_graph.compile_static(Q())
    for region in (*toys, p, q):
        for _ in range(2):
            n = next(lengths)
            assert region(torch.zeros(n)).shape == (n,)
    assert torch._dynamo.config.recompile_limit == 8
    for _ in range(4):
        toys[0](torch.zeros(next(lengths)))
    with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
        toys[0](torch.zeros(next(lengths)))

    plain = torch.compile(lambda x: x - 1, dynamic=False)
    for n in range(1, 9):
        assert torch.equal(plain(torch.zeros(n)), -torch.ones(n))
    with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
        plain(torch.zeros(9))


@pytest.mark.skipif(not _REGION_BUDGETS, reason="per-region recompile budgets need torch >= 2.11")
def test_a_site_compiled_anew_at_every_call_reuses_its_region_and_its_entries(host_dynamo):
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
    for region, lengths in ((a, (5, 6)), (b, (7, 8))):
        for n in lengths:
            region(torch.zeros(n))
    for region in (a, b):
        with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
            region(torch.zeros(9))


@pytest.mark.skipif(not _REGION_BUDGETS, reason="per-region recompile budgets need torch >= 2.11")
def test_a_stand_in_compile_at_a_site_with_a_free_region_leaves_the_region_free(host_dynamo, monkeypatch):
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
    cuda_graph = host_dynamo
    monkeypatch.setattr(cuda_graph, "_REGION_BUDGETS", False)
    inner = cuda_graph.compiled(lambda x: x.sin(), variants=2, fullgraph=True)
    outer = torch.compile(lambda x: inner(x) * 2, fullgraph=True)
    x = torch.linspace(0, 1, 5)
    assert torch.allclose(outer(x), x.sin() * 2)
    assert torch.allclose(inner(x), x.sin())


def test_with_failing_off_a_fullgraph_region_runs_eager_past_its_limit(host_dynamo, monkeypatch):
    cuda_graph = host_dynamo
    monkeypatch.setattr(cuda_graph, "FAIL_PAST_LIMIT", False)
    monkeypatch.setattr(torch._dynamo.config, "fail_on_recompile_limit_hit", False)
    fn = cuda_graph.compiled(lambda x: x + 1, variants=2, fullgraph=True)
    for n in range(1, 6):
        assert torch.equal(fn(torch.zeros(n)), torch.ones(n))


RAW_COMPILES = {
    "f0_runtime.py": 1,
    "one/fread_fixed.py": 1,
    "one/fread_runtime.py": 2,
}


def test_every_compile_in_casmi_goes_through_the_one_budgeted_entry():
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
            if isinstance(node, ast.Attribute) and (
                    (node.attr == "compile" and isinstance(node.value, ast.Name) and node.value.id == "torch")
                    or (node.attr == "optimize" and isinstance(node.value, ast.Attribute)
                        and node.value.attr == "_dynamo")):
                found[rel] = found.get(rel, 0) + 1
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
                assert not {a.name for a in node.names} & {"compile", "optimize"}, (rel, node.lineno)
    assert found == RAW_COMPILES


def test_a_served_kernel_can_run_eager_past_the_limit_instead_of_failing():
    from casmi import cuda_graph

    assert cuda_graph.fail_past_limit({}) and cuda_graph.fail_past_limit({"CASMI_RECOMPILE_FAIL": "1"})
    assert not cuda_graph.fail_past_limit({"CASMI_RECOMPILE_FAIL": "0"})
    assert torch._dynamo.config.fail_on_recompile_limit_hit == cuda_graph.FAIL_PAST_LIMIT


def test_one_libdevice_is_pinned_at_import_and_an_explicit_one_is_kept(monkeypatch):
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

    assert os.environ.get("TRITON_LIBDEVICE_PATH")


@pytest.mark.gpu
def test_capture_collects_a_dead_cycle_that_holds_a_default_stream_graph():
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
        expected = (2 * lin(x)).sum(0)
    torch.testing.assert_close(lin.bias.grad, expected, rtol=1e-5, atol=1e-6)
