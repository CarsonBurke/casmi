"""CUDA graph dispatch and cross-stream input transfer correctness."""
import numpy as np
import pytest
import torch

from casmi.batchbuf import layout, views
from casmi.cuda_graph import StaticBatch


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


def test_compiled_forwards_run_to_their_declared_budget_then_fail_and_nothing_else_changes(monkeypatch):
    """Dynamo counts specialisations per code object, across every instance of a class, every subclass inheriting
    its forward (kaggle v7: rebuilt Scorers past a per-instance limit of 3) and every frame several forwards share (a
    helper's graph-break resume). `compile_static`'s calls run under the sum of every declaration, so forwards that
    keep to theirs run past Dynamo's default of 8, shared frames included, and one more specialisation fails loudly.
    The budget is scoped to those calls: Dynamo's settings stay as they were, and a plain `torch.compile` in the
    process still falls back to eager past its own limit."""
    from casmi import cuda_graph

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

    # Dynamo's accounting alone, on the host: the eager backend, and no device (Dynamo saves CUDA's RNG state around
    # each frame it compiles when a device is visible, which would initialise CUDA in a test without the gpu mark).
    compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, mode=None, **kw: compile(fn, backend="eager", **kw))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 8)
    monkeypatch.setattr(torch._dynamo.config, "fail_on_recompile_limit_hit", False)
    monkeypatch.setattr(cuda_graph, "_DECLARED", 0)
    torch._dynamo.reset()
    try:
        lengths = iter(range(3, 1000))
        # 2 variants each: 12 over one forward (five Toys and a Sub), 4 over P and Q's shared resume frame; 16 in all.
        toys = [cuda_graph.compile_static(m) for m in (*(Toy() for _ in range(5)), Sub())]
        p, q = cuda_graph.compile_static(P()), cuda_graph.compile_static(Q())
        for compiled in (*toys, p, q):
            for _ in range(2):
                n = next(lengths)
                assert compiled(torch.zeros(n)).shape == (n,)
        assert torch._dynamo.config.recompile_limit == 8 and not torch._dynamo.config.fail_on_recompile_limit_hit
        for _ in range(4):  # Toy's forward takes what the declarations leave (12 used of 16), then fails
            toys[0](torch.zeros(next(lengths)))
        with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
            toys[0](torch.zeros(next(lengths)))

        plain = torch.compile(lambda x: x - 1, dynamic=False)  # undeclared: past 8 lengths, eager, no error
        for n in range(1, 12):
            assert torch.equal(plain(torch.zeros(n)), -torch.ones(n))
    finally:
        torch._dynamo.reset()
