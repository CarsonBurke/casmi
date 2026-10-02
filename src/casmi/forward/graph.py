"""The forward model's train step and forward pass as single CUDA graphs over a static batch buffer.

Every batch is padded to one BatchShape and arrives as one flat pinned buffer; it is copied into a
fixed device buffer whose named views are the model's inputs, and the captured graph is replayed. The
train graph holds the whole step (forward, backward, gradient diagnostics, clipping, optimisers, EMA
and loss accumulation), so a step costs one copy and one launch and never synchronises with the host.
The schedule reaches the graph through the optimisers' device learning rates.

The first calls run eagerly on a side stream (compilation, optimiser state, cuBLAS workspaces); these
are real steps. Then the next call is captured and replayed.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch

from casmi.forward.data import BatchShape


def use_expandable_segments() -> None:
    """Let allocator segments grow in place, so a graph's private pool holds its working set without
    fragmentation (measured at 600k pairs: 6.2 rather than 7.9 GiB reserved for 5.9 GiB allocated).
    Call before CUDA initialises; an explicit PYTORCH_CUDA_ALLOC_CONF wins."""
    assert not torch.cuda.is_initialized(), "allocator settings must precede CUDA initialisation"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# Inductor modes without its own CUDA graphs, which cannot nest inside the captures here.
COMPILE_MODES = ("default", "max-autotune-no-cudagraphs")


def compile_forward(model: torch.nn.Module, mode: str = "default"):
    """The model compiled for one static batch shape, for capture by TrainStep / GraphedForward."""
    if mode not in COMPILE_MODES:
        raise ValueError(f"compile mode {mode!r} is not one of {COMPILE_MODES}")
    return torch.compile(model, dynamic=False, mode=mode)


def _capture(fn, pool=None) -> torch.cuda.CUDAGraph:
    graph = torch.cuda.CUDAGraph()
    # thread_local: the DataLoader's pin-memory thread keeps calling CUDA while the graph is captured.
    with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
        fn()
    return graph


def _eager(fn, side: torch.cuda.Stream) -> None:
    """A warm-up call on a side stream, as capture requires. Every warm-up uses the same stream: the
    caching allocator reuses blocks within a stream only, so a fresh stream per call would hold every
    call's activations at once."""
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)


class StaticBatch:
    """Device buffer of one BatchShape and its named views (the graphs' inputs).

    `load` moves a host batch in through a staging buffer: the host-to-device transfer runs on a copy
    stream and waits only until the previous batch has left staging, so it overlaps the previous step's
    kernels; the step then pays one device-to-device copy.
    """

    def __init__(self, shape: BatchShape, device: torch.device):
        _, nbytes = shape.layout()
        self.buf = torch.zeros(nbytes, dtype=torch.uint8, device=device)
        self.staging = torch.empty_like(self.buf)
        self.views = shape.views(self.buf)
        self.copy_stream = torch.cuda.Stream(device)
        self.staging_free = torch.cuda.Event()

    def load(self, buf: torch.Tensor) -> None:
        self.copy_stream.wait_event(self.staging_free)  # no-op before the first record
        with torch.cuda.stream(self.copy_stream):
            self.staging.copy_(buf, non_blocking=True)
        main = torch.cuda.current_stream()
        main.wait_stream(self.copy_stream)
        self.buf.copy_(self.staging)
        self.staging_free.record(main)


class GraphedForward:
    """Inference forward pass (eval mode, no grad) as a CUDA graph. Calling it with a batch buffer returns
    the model's outputs as static tensors, valid until the next call."""

    def __init__(self, model: torch.nn.Module, fwd, batch: StaticBatch, amp_dtype: torch.dtype, warmup: int = 1,
                 pool: Callable[[], tuple | None] = lambda: None):
        self.model, self.fwd, self.batch, self.amp_dtype = model, fwd, batch, amp_dtype
        self.warmup, self.pool = warmup, pool
        self.graph, self.out, self.calls = None, None, 0
        self.side = torch.cuda.Stream()

    def _body(self) -> None:
        with torch.autocast("cuda", dtype=self.amp_dtype, cache_enabled=False):
            self.out = self.fwd(self.batch.views)

    @torch.no_grad()
    def __call__(self, buf: torch.Tensor) -> dict[str, torch.Tensor]:
        self.batch.load(buf)
        training = self.model.training
        self.model.eval()
        try:
            if self.graph is not None:
                self.graph.replay()
            elif self.calls < self.warmup:
                _eager(self._body, self.side)
            else:
                self.graph = _capture(self._body, self.pool())
                self.graph.replay()
        finally:
            self.model.train(training)
        self.calls += 1
        return self.out


class TrainStep:
    """One optimisation step on a batch buffer; after `warmup` eager steps, one CUDA graph replay.

    Static results, read by the caller when it logs: `grad_norm` (before clipping), `diag` (gradient norm
    per entry of `diag_names` before clipping, then the noise gate's mean / min / max over real spectra
    and the largest |item logit| before the soft cap) and `totals` (summed negative log-likelihood and spectra since the
    last `totals.zero_()`).
    """

    def __init__(self, model: torch.nn.Module, fwd, opts: list[torch.optim.Optimizer], ema, batch: StaticBatch,
                 spectra_per_batch: float, max_grad_norm: float = 1.0, warmup: int = 3):
        self.model, self.fwd, self.opts, self.ema, self.batch = model, fwd, opts, ema, batch
        self.spectra_per_batch, self.max_grad_norm, self.warmup = spectra_per_batch, max_grad_norm, warmup
        self.params = list(model.parameters())
        self.groups = [(name, list(mod.parameters())) for name, mod in model.named_children()]
        self.groups += [(name, [p]) for name, p in model.named_parameters(recurse=False)]
        self.groups = [(name, ps) for name, ps in self.groups if ps]
        self.diag_names = [f"grad/{name}" for name, _ in self.groups] + [
            "diag/noise_gate_mean", "diag/noise_gate_min", "diag/noise_gate_max", "diag/logit_absmax"]
        device = self.params[0].device
        self.grad_norm = torch.zeros((), device=device)
        self.diag = torch.zeros(len(self.diag_names), device=device)
        self.totals = torch.zeros(2, device=device, dtype=torch.float64)
        self.graph, self.steps = None, 0
        self.side = torch.cuda.Stream()

    def _body(self) -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.fwd(self.batch.views)
        spec_ll = out["spec_ll"]
        (-spec_ll.sum() / self.spectra_per_batch).backward()
        with torch.no_grad():
            norms = [torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in ps if p.grad is not None])))
                     for _, ps in self.groups]
            valid = self.batch.views["spec_valid"]
            gate = out["noise_gate"]
            n = valid.sum()
            gate_stats = [torch.where(valid, gate, 0).sum() / n.clamp(min=1), torch.where(valid, gate, torch.inf).amin(),
                          torch.where(valid, gate, -torch.inf).amax(), out["logit_absmax"]]
            self.diag.copy_(torch.stack(norms + gate_stats))
            self.grad_norm.copy_(torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm, foreach=True))
            for opt in self.opts:
                opt.step()
            if self.ema is not None:
                self.ema.update()
            self.totals += torch.stack([-spec_ll.sum(), n]).double()

    def __call__(self, buf: torch.Tensor) -> None:
        self.batch.load(buf)
        if self.graph is not None:
            self.graph.replay()
        else:
            for opt in self.opts:
                opt.zero_grad(set_to_none=True)
            if self.steps < self.warmup:
                _eager(self._body, self.side)
            else:  # gradients are allocated inside the graph's pool and stay there
                self.graph = _capture(self._body)
                self.graph.replay()
        self.steps += 1

    def pool(self):
        """Memory pool of the captured step, for sharing with an evaluation graph (they never overlap)."""
        return None if self.graph is None else self.graph.pool()
