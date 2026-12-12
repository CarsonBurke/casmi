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

from casmi.nn.batchbuf import Layout


def use_expandable_segments() -> None:
    if torch.cuda.is_initialized():
        assert "PYTORCH_CUDA_ALLOC_CONF" in os.environ, "allocator settings must precede CUDA initialisation"
        return
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def use_blocking_sync() -> None:
    import ctypes

    cudart = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}")
    blocking = 0x04
    if torch.cuda.is_initialized():
        flags = ctypes.c_uint()
        assert cudart.cudaGetDeviceFlags(ctypes.byref(flags)) == 0 and flags.value & 0x7 == blocking, \
            "the device schedule must be set before CUDA initialisation"
        return
    assert cudart.cudaSetDeviceFlags(blocking) == 0, "cudaSetDeviceFlags failed"


COMPILE_MODES = ("default", "max-autotune-no-cudagraphs")


def _static_forward_parts(model):
    hook = getattr(model, "_static_forward", None)
    if hook is None:
        return None
    parts = hook()
    if not isinstance(parts, tuple) or len(parts) != 2 or not all(callable(p) for p in parts):
        raise TypeError("_static_forward must provide (tensor callable, host validator)")
    return parts


def validate_static_forward(model, batch, *, amp_dtype=None):
    parts = _static_forward_parts(model)
    return None if parts is None else parts[1](batch, amp_dtype=amp_dtype)


class _GuardedStaticForward:
    def __init__(self, compiled, validate):
        self._compiled, self._validate = compiled, validate

    def __call__(self, batch):
        self._validate(batch)
        return self._compiled(batch)


_REGION_BUDGETS = {"recompile_limit", "isolate_recompiles"} <= set(inspect.signature(torch.compile).parameters)

def fail_past_limit(environ=os.environ) -> bool:
    return environ.get("CASMI_RECOMPILE_FAIL", "1") != "0"


FAIL_PAST_LIMIT = fail_past_limit()
torch._dynamo.config.fail_on_recompile_limit_hit = FAIL_PAST_LIMIT


def pin_libdevice(environ=os.environ) -> None:
    if torch.version.cuda is None or environ.get("TRITON_LIBDEVICE_PATH"):
        return
    spec = importlib.util.find_spec("triton")
    if spec is None or not spec.submodule_search_locations:
        return
    path = Path(next(iter(spec.submodule_search_locations))) / "backends" / "nvidia" / "lib" / "libdevice.10.bc"
    if path.is_file():
        environ["TRITON_LIBDEVICE_PATH"] = str(path)


pin_libdevice()

_DECLARED = 0


class _Budgeted:
    def __init__(self, compiled, source):
        self._compiled, self._source = compiled, source

    def __call__(self, *args, **kwargs):
        if torch.compiler.is_compiling():
            return self._source(*args, **kwargs)
        config = torch._dynamo.config
        held = config.recompile_limit, config.fail_on_recompile_limit_hit
        config.recompile_limit, config.fail_on_recompile_limit_hit = max(held[0], _DECLARED), FAIL_PAST_LIMIT
        try:
            return self._compiled(*args, **kwargs)
        finally:
            config.recompile_limit, config.fail_on_recompile_limit_hit = held

    def __getattr__(self, name):
        if name in ("_compiled", "_source"):
            raise AttributeError(name)
        return getattr(self._compiled, name)


def _site_code(fn: Callable):
    if isinstance(fn, torch.nn.Module):
        fn = type(fn).forward
    while isinstance(fn, functools.partial):
        fn = fn.func
    fn = getattr(inspect.unwrap(fn), "__func__", fn)
    return getattr(fn, "__code__", None)


class _Region:
    def __init__(self, rid: int):
        self.rid, self.users = rid, weakref.WeakSet()


_REGIONS: dict[tuple, list[_Region]] = {}
_REGIONS_LOCK = threading.Lock()


def _region_key(code, variants: int, mode: str, fullgraph: bool, dynamic, options: dict):
    try:
        frozen = tuple(sorted((k, tuple(sorted(v.items())) if isinstance(v, dict) else v) for k, v in options.items()))
        key = (code, variants, mode, fullgraph, dynamic, frozen)
        hash(key)
    except TypeError:
        return None
    return key


def _compile_in_region(fn: Callable, code, key, variants: int, **kw):
    from torch._dynamo import eval_frame

    def compile_(limit):
        return torch.compile(fn, recompile_limit=limit, isolate_recompiles=True, **kw)

    def rid_of(out):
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
            held = eval_frame._next_isolate_recompiles_id
            eval_frame._next_isolate_recompiles_id = itertools.repeat(region.rid)
            try:
                out = compile_(variants + left)
            finally:
                eval_frame._next_isolate_recompiles_id = held
            if rid_of(out) is None:
                return out
            if rid_of(out) != region.rid:
                raise RuntimeError("torch.compile no longer takes its region id from eval_frame's counter")
        region.users.add(out)
    return out


def compiled(fn: Callable, *, variants: int, mode: str = "default", fullgraph: bool = False,
             dynamic: bool | None = False, **options):
    if variants < 1:
        raise ValueError(f"a compiled region takes at least one specialisation, not {variants}")
    fullgraph = fullgraph and FAIL_PAST_LIMIT
    if "options" in options and mode == "default":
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
        inductor = torch._TorchCompileInductorWrapper(mode, None, dynamic=False)

        def observed_inductor(graph, example_inputs):
            graph_observer(graph, example_inputs)
            return inductor(graph, example_inputs)

        options["backend"] = observed_inductor
    return _GuardedStaticForward(compiled(tensor_forward, variants=variants, mode=mode, fullgraph=fullgraph,
                                          **options), validate)


def capture(fn, pool=None) -> torch.cuda.CUDAGraph:
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
        fn()
    return graph


def eager(fn, side: torch.cuda.Stream) -> None:
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)


class Shape(Protocol):
    def layout(self) -> tuple[Layout, int]: ...
    def views(self, buf): ...


class StaticBatch:
    def __init__(self, shape: Shape, device: torch.device):
        _, nbytes = shape.layout()
        self.buf = torch.zeros(nbytes, dtype=torch.uint8, device=device)
        self.staging = None
        self.views = shape.views(self.buf)
        self.copy_stream = torch.cuda.Stream(device)
        self.staging_free = torch.cuda.Event()

    def load(self, buf) -> None:
        if hasattr(buf, "ready"):
            main = torch.cuda.current_stream()
            if buf.ready is not None:
                main.wait_event(buf.ready)
            self.buf.copy_(buf.buf)
            if buf.free is not None:
                buf.free.record(main)
            return
        if buf.is_cuda:
            self.buf.copy_(buf)
            return
        if self.staging is None:
            self.staging = torch.empty_like(self.buf)
            self.copy_stream.wait_stream(torch.cuda.current_stream(self.buf.device))
            self.staging.record_stream(self.copy_stream)
        self.copy_stream.wait_event(self.staging_free)
        with torch.cuda.stream(self.copy_stream):
            self.staging.copy_(buf, non_blocking=True)
        main = torch.cuda.current_stream()
        main.wait_stream(self.copy_stream)
        self.buf.copy_(self.staging)
        self.staging_free.record(main)


class GraphedStep:
    def __init__(self, batch: StaticBatch, warmup: int, pool: Callable[[], tuple | None] = lambda: None,
                 *, capture_ready: Callable[[], bool] = lambda: True):
        self.batch, self.warmup, self.pool = batch, warmup, pool
        self.capture_ready = capture_ready
        self.graph, self.calls = None, 0
        self.side = torch.cuda.Stream()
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
        return None if self.graph is None else self.graph.pool()


def prewarm(calls: Iterable[tuple[GraphedStep, torch.Tensor]]) -> list[float]:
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
