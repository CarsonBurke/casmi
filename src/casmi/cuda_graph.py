"""Train steps and forward passes as single CUDA graphs over a static batch buffer.

Every batch is padded to one static shape and arrives as one flat host buffer (casmi.batchbuf); it
is copied into a fixed device buffer whose named views are the model's inputs, and the captured graph
is replayed. A step costs one copy and one launch and never synchronises with the host; schedules reach
the graph through device tensors (e.g. optimisers' learning rates).

The first calls run eagerly on a side stream (compilation, optimiser state, cuBLAS workspaces); these
are real calls. Then the next call is captured and replayed. Graphs of several shapes share one pool
(`torch.cuda.graph_pool_handle`; they never replay concurrently), so the pool holds the largest graph's
working set, not their sum; `prewarm` runs every graph's warm-up before any captures, so no eager call's
activations ever sit beside a captured pool.
"""

from __future__ import annotations

import functools
import gc
import importlib.util
import inspect
import itertools
import os
import threading
import time
import weakref
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol

import torch

from casmi.batchbuf import Layout


def use_expandable_segments() -> None:
    """Let allocator segments grow in place, so a graph's private pool holds its working set without
    fragmentation (measured at 600k pairs: 6.2 rather than 7.9 GiB reserved for 5.9 GiB allocated).
    Call before CUDA initialises; an explicit PYTORCH_CUDA_ALLOC_CONF wins. Once set, later calls (a second model
    loaded in the same process) find it already in effect."""
    if torch.cuda.is_initialized():
        assert "PYTORCH_CUDA_ALLOC_CONF" in os.environ, "allocator settings must precede CUDA initialisation"
        return
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def use_blocking_sync() -> None:
    """Make the host sleep, not spin, while it waits on the device (cudaDeviceScheduleBlockingSync on the primary
    context). With the card saturated, the default schedule (auto: spin while there are fewer contexts than cores)
    spends the wait in the next launch at 100% of a core. On the S1-A pipeline (ABBA, mlq 22966) host CPU fell
    from 169 to 32 ms/step, and wall time was 2% lower, not higher. Call before CUDA initialises: the flag is the
    context's. Once the context exists, later calls check that it took the flag."""
    import ctypes

    cudart = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}")  # torch's, already loaded
    blocking = 0x04  # cudaDeviceScheduleBlockingSync
    if torch.cuda.is_initialized():
        flags = ctypes.c_uint()
        assert cudart.cudaGetDeviceFlags(ctypes.byref(flags)) == 0 and flags.value & 0x7 == blocking, \
            "the device schedule must be set before CUDA initialisation"
        return
    assert cudart.cudaSetDeviceFlags(blocking) == 0, "cudaSetDeviceFlags failed"


# Inductor modes without its own CUDA graphs, which cannot nest inside the captures here.
COMPILE_MODES = ("default", "max-autotune-no-cudagraphs")


def _static_forward_parts(model):
    """Explicit opt-in protocol: tensor computation and fresh host admission."""
    hook = getattr(model, "_static_forward", None)
    if hook is None:
        return None
    parts = hook()
    if not isinstance(parts, tuple) or len(parts) != 2 or not all(callable(p) for p in parts):
        raise TypeError("_static_forward must provide (tensor callable, host validator)")
    return parts


def validate_static_forward(model, batch, *, amp_dtype=None):
    """Fresh host checks, also required before each manually captured graph replay.

    Declared AMP is used outside a graph's autocast context; direct compiled calls
    omit it and validate their actual caller autocast. Private tensor bodies are
    internal contracts, not independent public inference entrypoints.
    """
    parts = _static_forward_parts(model)
    return None if parts is None else parts[1](batch, amp_dtype=amp_dtype)


class _GuardedStaticForward:
    def __init__(self, compiled, validate):
        self._compiled, self._validate = compiled, validate

    def __call__(self, batch):
        self._validate(batch)  # every invocation, outside the traced tensor program
        return self._compiled(batch)


# Whether this torch gives a `torch.compile` call its own recompile budget (`recompile_limit` with
# `isolate_recompiles`, torch >= 2.11): each compiled region then counts only its own specialisations, including
# those of every frame it reaches (a submodule's forward, a helper shared with another region, a graph break's
# resume function). Kaggle's image (torch 2.10) has neither argument.
_REGION_BUDGETS = {"recompile_limit", "isolate_recompiles"} <= set(inspect.signature(torch.compile).parameters)

# Past its recompile limit a compiled region is an error, process-wide, not Dynamo's silent fall back to eager: every
# casmi compile goes through `compiled` (tests/test_cuda_graph.py checks), so a region's limit is the variants its
# site declares, and an undeclared `torch.compile` (a script's) fails at Dynamo's default of 8. A shape past the
# declaration is a bug in the site's shape classes: an eager step at every later call (kaggle v7's writer went eager,
# then died at the limit), and raising names it where it starts. Set at import: every compiling module imports this
# one. A served kernel that must degrade instead of failing (the writer on a hidden rerun) sets CASMI_RECOMPILE_FAIL=0
# before casmi starts: past a region's limit its calls then run eager, under Dynamo's logged warning, fullgraph
# regions included (Dynamo raises past the limit of a fullgraph region whatever the flag, so `compiled` drops
# fullgraph when the flag is off).
def fail_past_limit(environ=os.environ) -> bool:
    """Whether a compiled region fails past its recompile limit: yes unless CASMI_RECOMPILE_FAIL is "0"."""
    return environ.get("CASMI_RECOMPILE_FAIL", "1") != "0"


FAIL_PAST_LIMIT = fail_past_limit()
torch._dynamo.config.fail_on_recompile_limit_hit = FAIL_PAST_LIMIT


# One libdevice for the whole process, Triton's bundled one, fixed before anything compiles. A compile with
# `emulate_precision_casts` (the fused EMA, `casmi.training`) switches the process to the CUDA toolkit's libdevice
# from then on (`torch._inductor.runtime.compile_tasks._set_triton_libdevice_path`), and each FX cache entry records
# the libdevice it was built with: graphs compiled after the first fused update keyed differently from those before
# it, so a process compiling them in another order (a precompile, a slice) missed their entries (gen's mfo-reg3, job
# 21451: 253 entries rewritten, all keys equal, libdevice the only difference). Pinned, call order no longer decides
# which libdevice a kernel calls. An explicit TRITON_LIBDEVICE_PATH is kept.
def pin_libdevice(environ=os.environ) -> None:
    """Sets TRITON_LIBDEVICE_PATH to Triton's bundled libdevice (the path its CUDA backend defaults to) unless set
    or not a CUDA build. Found from Triton's package location alone: no Triton import, no driver call, so it is safe
    before CUDA initialises (`use_expandable_segments`)."""
    if torch.version.cuda is None or environ.get("TRITON_LIBDEVICE_PATH"):
        return
    spec = importlib.util.find_spec("triton")
    if spec is None or not spec.submodule_search_locations:
        return
    path = Path(next(iter(spec.submodule_search_locations))) / "backends" / "nvidia" / "lib" / "libdevice.10.bc"
    if path.is_file():
        environ["TRITON_LIBDEVICE_PATH"] = str(path)


pin_libdevice()

# torch < 2.11 only: the specialisations every `compiled` call in this process has declared, Dynamo's recompile limit
# inside their calls (`_Budgeted`).
_DECLARED = 0


class _Budgeted:
    """torch < 2.11 only (`compiled`'s fallback, no per-region budget): a compiled callable whose calls run under the
    process's declared budget, Dynamo's recompile limit at the sum of every `compiled` declaration, and an error past
    it instead of the silent fall back to eager.

    The sum, not this callable's own count: Dynamo counts specialisations per code object, and every frame compiled
    inside the call takes the limit, the callable's and those it reaches (a shared helper, a submodule's forward, a
    graph break's resume function). The sum bounds any frame reached only inside budgeted calls, so a call never
    fails while every region keeps to its declaration, and a shape no declaration covers (an unbucketed length)
    still fails, at the latest once the sum is spent. On torch 2.10 config overrides are process-wide, not per
    thread: nothing may compile on a side thread during a call.

    Called while Dynamo traces another region (`fragset._flex` inside a compiled model), it is its source, inlined
    into the caller's graph as the plain `torch.compile` it replaces would be: Dynamo inlines only a compiled function,
    and tracing this object's config writes would break the caller's graph (an error under fullgraph)."""

    def __init__(self, compiled, source):
        self._compiled, self._source = compiled, source

    def __call__(self, *args, **kwargs):
        if torch.compiler.is_compiling():
            return self._source(*args, **kwargs)
        # Set and restored directly: 4 us a call, where `config.patch` costs 79 (a compiled call's own is ~10).
        config = torch._dynamo.config
        held = config.recompile_limit, config.fail_on_recompile_limit_hit
        config.recompile_limit, config.fail_on_recompile_limit_hit = max(held[0], _DECLARED), FAIL_PAST_LIMIT
        try:
            return self._compiled(*args, **kwargs)
        finally:
            config.recompile_limit, config.fail_on_recompile_limit_hit = held

    def __getattr__(self, name):
        if name in ("_compiled", "_source"):  # not yet set (a copy or unpickle in progress): no recursion
            raise AttributeError(name)
        return getattr(self._compiled, name)


def _site_code(fn: Callable):
    """The code object Dynamo compiles first for `fn` (a module's `forward`, a method's or partial's function), whose
    cache entries stand for its region's: None for a callable without one."""
    if isinstance(fn, torch.nn.Module):
        fn = type(fn).forward
    while isinstance(fn, functools.partial):
        fn = fn.func
    fn = getattr(inspect.unwrap(fn), "__func__", fn)
    return getattr(fn, "__code__", None)


class _Region:
    """A recompile region (`isolate_recompiles`) that compiled callables of one site share in turn: its id, and the
    callables now compiled into it (weakly; the region is free once none is alive)."""

    def __init__(self, rid: int):
        self.rid, self.users = rid, weakref.WeakSet()


# Regions per site (code, declaration), reused once free. Each `torch.compile(isolate_recompiles=True)` opens a new
# region, and Dynamo keeps a region's cache entries on the code object for the life of the process, so a site that
# compiles a new instance per call (`forward_scores`, `fast_decode`'s workspaces) would retrace at every call, leak
# its entries, and fail at Dynamo's cap on a code object's entries over all regions (`accumulated_recompile_limit`,
# 256). A new instance takes a free region of its site instead, where the instance before it left its entries: the
# same shapes hit them, as instances of a plain `torch.compile` share one cache; instances alive together keep
# regions of their own, each its own budget.
_REGIONS: dict[tuple, list[_Region]] = {}
_REGIONS_LOCK = threading.Lock()


def _region_key(code, variants: int, mode: str, fullgraph: bool, dynamic, options: dict):
    try:
        frozen = tuple(sorted((k, tuple(sorted(v.items())) if isinstance(v, dict) else v) for k, v in options.items()))
        key = (code, variants, mode, fullgraph, dynamic, frozen)
        hash(key)
    except TypeError:  # an unhashable option: a region of its own
        return None
    return key


def _compile_in_region(fn: Callable, code, key, variants: int, **kw):
    """`torch.compile(fn, isolate_recompiles=True)` in a free region of `key`'s (a new one if none is free), its limit
    `variants` beyond the entries the region's earlier callables left (each new call still has its whole declaration;
    shapes they compiled are hits)."""
    from torch._dynamo import eval_frame

    def compile_(limit):
        return torch.compile(fn, recompile_limit=limit, isolate_recompiles=True, **kw)

    def rid_of(out):  # None for what is not a Dynamo region (a test's stand-in for torch.compile)
        return getattr(getattr(out, "dynamo_ctx", out), "_isolate_recompiles_id", None)

    if key is None:
        return compile_(variants)
    with _REGIONS_LOCK:
        region = next((r for r in _REGIONS.get(key, ()) if not r.users), None)
        if region is None:
            out = compile_(variants)
            if rid_of(out) is None:
                return out
            region = _Region(rid_of(out))
            _REGIONS.setdefault(key, []).append(region)
        else:
            left = len(eval_frame._get_cache_entries_for_region(code, region.rid))
            held = eval_frame._next_isolate_recompiles_id  # the id the new region's context takes, at its __init__
            eval_frame._next_isolate_recompiles_id = itertools.repeat(region.rid)
            try:
                out = compile_(variants + left)
            finally:
                eval_frame._next_isolate_recompiles_id = held
            if rid_of(out) is None:  # a stand-in, as in the fresh branch: no Dynamo region, so it holds none
                return out
            if rid_of(out) != region.rid:
                raise RuntimeError("torch.compile no longer takes its region id from eval_frame's counter")
        region.users.add(out)
    return out


def compiled(fn: Callable, *, variants: int, mode: str = "default", fullgraph: bool = False,
             dynamic: bool | None = False, **options):
    """`fn` compiled by Inductor (`torch.compile`) with a recompile budget of its own: the one compile entry of casmi.

    `variants`: the specialisations this compiled region may take, its call site's fixed shape classes (one per
    static batch shape, gradient mode and dtype it is called with: a StaticBatch-fed forward is 2, its warm-up and
    capture may differ in grad mode). A further specialisation is an error (`FailOnRecompileLimitHit`; see
    `FAIL_PAST_LIMIT`), never Dynamo's silent fall back to eager: a shape outside the classes (an unbucketed length)
    is a bug in the site, caught where it starts, not paid for as an eager step at every later call. On torch >= 2.11
    the region counts only its own specialisations (isolated: another instance of the same class alive at once, or
    another region through a shared helper, draws on its own budget), and an instance compiled after the last of its
    site has died takes over that one's region and its compiled entries (`_REGIONS`); before 2.11, every region's
    calls run under the sum of all declarations (`_Budgeted`)."""
    if variants < 1:
        raise ValueError(f"a compiled region takes at least one specialisation, not {variants}")
    fullgraph = fullgraph and FAIL_PAST_LIMIT
    if "options" in options and mode == "default":  # torch.compile takes a mode or Inductor options, not both
        mode = None
    if _REGION_BUDGETS:
        code = _site_code(fn)
        key = None if code is None else _region_key(code, variants, mode, fullgraph, dynamic, options)
        return _compile_in_region(fn, code, key, variants, mode=mode, fullgraph=fullgraph, dynamic=dynamic, **options)
    global _DECLARED
    _DECLARED += variants
    return _Budgeted(torch.compile(fn, mode=mode, fullgraph=fullgraph, dynamic=dynamic, **options), fn)


def compile_static(model: torch.nn.Module, mode: str = "default", *, variants: int = 2, fullgraph: bool = False,
                   graph_observer: Callable | None = None):
    """Compile static tensor computation, retaining host admission outside tracing (`compiled`, under its budget).

    `variants`: the specialisations this instance may take (one per batch shape and gradient mode; two by default,
    as a graph's warm-up and capture may differ in grad mode). Past them a call is an error, never Dynamo's silent
    fall back to eager (`compiled`).

    Models without the explicit hook retain the previous default route. Fullgraph
    admission is available only for an opted-in tensor body, never by skipping a
    safety guard while Dynamo is compiling. An optional study observer receives
    each Dynamo FX graph before the actual Inductor backend compiles it. It must
    not mutate the graph or inputs; observing is not evidence of successful
    execution. This route requires fullgraph and the default compilation mode.
    """
    if mode not in COMPILE_MODES:
        raise ValueError(f"compile mode {mode!r} is not one of {COMPILE_MODES}")
    parts = _static_forward_parts(model)
    if graph_observer is not None:
        if not callable(graph_observer):
            raise TypeError("graph_observer must be callable")
        if parts is None or not fullgraph or mode != "default":
            raise ValueError("graph observation requires an admitted fullgraph body and default mode")
    if parts is None:
        if fullgraph:
            raise ValueError("fullgraph requires an explicit admitted tensor-body hook")
        return compiled(model, variants=variants, mode=mode)
    tensor_forward, validate = parts
    options = {}
    if graph_observer is not None:
        # Delegate to the same Torch Inductor wrapper used by torch.compile's
        # default backend, including its configuration handling. This internal
        # API is intentionally source-pinned by any study that uses the observer.
        inductor = torch._TorchCompileInductorWrapper(mode, None, dynamic=False)

        def observed_inductor(graph, example_inputs):
            graph_observer(graph, example_inputs)
            return inductor(graph, example_inputs)

        options["backend"] = observed_inductor
    return _GuardedStaticForward(compiled(tensor_forward, variants=variants, mode=mode, fullgraph=fullgraph,
                                          **options), validate)


def capture(fn, pool=None) -> torch.cuda.CUDAGraph:
    """`fn` captured into a new CUDA graph (in `pool`, if given).

    Dead reference cycles are collected first, which torch's capture no longer does (`force_cudagraph_gc`). The
    cycle to fear is a compile's own garbage. Dynamo and AOTAutograd tracing leave cycles that hold the call's real
    inputs. For a region compiled alone (inverse-fast's `casmi.inverse.model.Regions`), those inputs are earlier
    regions' outputs, with their autograd graph and every parameter's AccumulateGrad node behind it. A node outlives
    its call that way until the collector runs, and keeps the stream it was made on. A capture that meets a node on
    the default stream fails ("stale reference to the default stream": inverse-fast's replay test, job 24343; the
    cycle found by GPU probes 24355-24373, recorded in inverse-fast's
    docs/experiments/2026-11-23_inverse2_bagfast-cond-peaks-step.md). The cycle also holds that call's activations
    on the device."""
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    # thread_local: the DataLoader's pin-memory thread keeps calling CUDA while the graph is captured.
    with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
        fn()
    return graph


def eager(fn, side: torch.cuda.Stream) -> None:
    """A warm-up call on a side stream, as capture requires. Every warm-up uses the same stream: the
    caching allocator reuses blocks within a stream only, so a fresh stream per call would hold every
    call's activations at once."""
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)


class Shape(Protocol):
    def layout(self) -> tuple[Layout, int]: ...
    def views(self, buf): ...


class StaticBatch:
    """Device buffer of one static shape and its named views (the graphs' inputs).

    `load` moves a host batch in through a staging buffer: the host-to-device transfer runs on a copy
    stream and waits only until the previous batch has left staging, so it overlaps the previous step's
    kernels; the step then pays one device-to-device copy. A batch already on the device (collated there, with
    `ready` and `free` events) is copied in directly once ready.
    """

    def __init__(self, shape: Shape, device: torch.device):
        _, nbytes = shape.layout()
        self.buf = torch.zeros(nbytes, dtype=torch.uint8, device=device)
        self.staging = None  # for host batches, made by the first
        self.views = shape.views(self.buf)
        self.copy_stream = torch.cuda.Stream(device)
        self.staging_free = torch.cuda.Event()

    def load(self, buf) -> None:
        if hasattr(buf, "ready"):  # a batch collated on the device (`casmi.inverse.collate.DeviceBatch`)
            main = torch.cuda.current_stream()
            if buf.ready is not None:
                main.wait_event(buf.ready)
            self.buf.copy_(buf.buf)
            if buf.free is not None:
                buf.free.record(main)
            return
        if buf.is_cuda:  # a flat batch already on the device, written on the current stream
            self.buf.copy_(buf)
            return
        if self.staging is None:
            self.staging = torch.empty_like(self.buf)
            # Even an empty tensor can reuse memory with writes still queued on its
            # allocation stream. First H2D copy must follow those writes, otherwise
            # a later write may corrupt the staging buffer before the main copy.
            self.copy_stream.wait_stream(torch.cuda.current_stream(self.buf.device))
            self.staging.record_stream(self.copy_stream)
        self.copy_stream.wait_event(self.staging_free)  # no-op before the first record
        with torch.cuda.stream(self.copy_stream):
            self.staging.copy_(buf, non_blocking=True)
        main = torch.cuda.current_stream()
        main.wait_stream(self.copy_stream)
        self.buf.copy_(self.staging)
        self.staging_free.record(main)


class GraphedStep:
    """`_body` on a batch buffer: `warmup` eager calls, then one capture (into `pool()`), then replays.
    Subclasses define `_body`, which reads `self.batch.views` and writes static outputs, and may
    define `_prepare`, run before every uncaptured call. `capture_ready` can defer
    capture until a shared-pool owner exists; deferred calls remain eager and
    still execute the body exactly once. A call without a buffer (None) runs on the batch as it is: the caller
    wrote its inputs into `self.batch.views` in place, on the current stream (gathered there, with no copy in)."""

    def __init__(self, batch: StaticBatch, warmup: int, pool: Callable[[], tuple | None] = lambda: None,
                 *, capture_ready: Callable[[], bool] = lambda: True):
        self.batch, self.warmup, self.pool = batch, warmup, pool
        self.capture_ready = capture_ready
        self.graph, self.calls = None, 0
        self.side = torch.cuda.Stream()
        # Called with the loaded batch buffer before each call's body or replay, outside any capture, on the current
        # stream (`casmi.input_digest.InputDigest.observe`); None: nothing.
        self.after_load: Callable[[torch.Tensor], None] | None = None

    def _body(self) -> None:
        raise NotImplementedError

    def _prepare(self) -> None:
        pass

    def __call__(self, buf: torch.Tensor | None) -> None:
        if buf is not None:
            self.batch.load(buf)
        if self.after_load is not None:
            self.after_load(self.batch.buf)
        if self.graph is not None:
            self.graph.replay()
        else:
            self._prepare()
            if self.calls < self.warmup or not self.capture_ready():
                eager(self._body, self.side)
            else:
                self.graph = capture(self._body, self.pool())
                self.graph.replay()
        self.calls += 1

    def graph_pool(self):
        """Memory pool of the captured graph, for sharing with another graph that never runs concurrently."""
        return None if self.graph is None else self.graph.pool()


def prewarm(calls: Iterable[tuple[GraphedStep, torch.Tensor]]) -> list[float]:
    """Every graph's warm-up calls (`GraphedStep.warmup`, each on its batch buffer), all before any of them
    captures, the allocator's cache emptied after each graph's (each warms on its own side stream, whose
    cached blocks no other stream reuses). Called before the first capture into a shared pool, no eager call
    then runs beside a captured pool: the pool peaks at its largest graph, not at a graph plus another's
    warm-up. Each graph's next call captures. The calls are real (a step steps): a caller that must not
    advance undoes them. Returns each graph's seconds (its compile, when its first call compiles)."""
    seconds = []
    for g, buf in calls:
        if g.graph is not None:
            raise RuntimeError("prewarm after a capture: its warm-up would run beside the captured pool")
        t = time.perf_counter()
        while g.calls < g.warmup:
            g(buf)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        seconds.append(time.perf_counter() - t)
    return seconds


class GraphedForward(GraphedStep):
    """Inference forward pass (eval mode, no grad) as a CUDA graph. Calling it with a batch buffer returns
    the model's outputs as static tensors, valid until the next call."""

    def __init__(self, model: torch.nn.Module, fwd, batch: StaticBatch, amp_dtype: torch.dtype, warmup: int = 1,
                 pool: Callable[[], tuple | None] = lambda: None,
                 *, capture_ready: Callable[[], bool] = lambda: True):
        super().__init__(batch, warmup, pool, capture_ready=capture_ready)
        self.model, self.fwd, self.amp_dtype = model, fwd, amp_dtype
        self.out = None
        self._captured_forward_policy = None

    def _body(self) -> None:
        with torch.autocast("cuda", dtype=self.amp_dtype, cache_enabled=False):
            self.out = self.fwd(self.batch.views)

    @torch.no_grad()
    def __call__(self, buf: torch.Tensor | None) -> dict[str, torch.Tensor]:
        training = self.model.training
        self.model.eval()
        try:
            admission = validate_static_forward(self.model, self.batch.views, amp_dtype=self.amp_dtype)
            policy = (admission, self.amp_dtype)
            if (self.graph is not None and self._captured_forward_policy is not None
                    and policy != self._captured_forward_policy):
                raise RuntimeError("captured forward backend or AMP policy changed; create a fresh graph")
            super().__call__(buf)
            if self.graph is not None and admission is not None:
                self._captured_forward_policy = policy
        finally:
            self.model.train(training)
        return self.out
