"""Shared training machinery: spectrum eligibility, the learning-rate schedule, CUDA-graph capturable
optimisers (Muon / NorMuon on hidden matrices, AdamW on the rest) and a capturable parameter EMA.

Configs passed here are duck-typed: they carry `lr`, `min_lr_frac`, `weight_decay`, `optimizer`,
`muon_lr`, `muon_wd`, `ema_epochs` and the spectrum filters as needed.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import numpy as np
import polars as pl
import torch

from casmi.molstore import MolStore
from casmi.optim import Muon
from casmi.spectra import SpectrumStore

OPTIMIZERS = ("muon", "normuon")


def eligible_spectra(spectra: SpectrumStore, store: MolStore | None, cfg) -> np.ndarray:
    """Spectra usable for training/validation: known adduct, enough peaks, consistent precursor."""
    m = spectra.meta
    ok = (pl.col("adduct_id") >= 0) & (pl.col("n_peaks") >= cfg.min_peaks) & (pl.col("ppm").abs() <= cfg.max_abs_ppm)
    if cfg.high_res_only:
        ok = ok & pl.col("high_res")
    mask = m.select(ok.fill_null(False)).to_series().to_numpy()
    if store is not None:
        mask &= store.status[spectra.mol_id] != 2
    return mask


def group_by_mol(spec_ids: np.ndarray, mol_id: np.ndarray) -> dict[int, np.ndarray]:
    if not len(spec_ids):
        return {}
    order = np.argsort(mol_id[spec_ids], kind="stable")
    s = spec_ids[order]
    mols, starts = np.unique(mol_id[s], return_index=True)
    return {int(m): arr for m, arr in zip(mols, np.split(s, starts[1:]), strict=True)}


class Waited[T]:
    """Iterates `items` and sums the seconds spent waiting for them: a training loop's wait for its loader,
    which is its share of the time the GPU is starved of batches (`take`, e.g. per logging interval)."""

    def __init__(self, items: Iterable[T]):
        self.items, self.seconds = items, 0.0

    def __iter__(self) -> Iterator[T]:
        it = iter(self.items)
        while True:
            t = time.perf_counter()
            try:
                item = next(it)
            except StopIteration:
                return
            finally:
                self.seconds += time.perf_counter() - t
            yield item

    def take(self) -> float:
        """The seconds waited since the last call."""
        seconds, self.seconds = self.seconds, 0.0
        return seconds


SCHEDULES = ("cosine", "wsd")


def lr_at(step: float, total: int, warmup: int, cfg) -> float:
    """Linear warmup over `warmup` steps, then a decay to `min_lr_frac` of `lr` at `total`. `step` is the schedule
    position, fractional for a part of a planned batch (`casmi.forward.train.physical_updates`).

    `cfg.schedule` (default "cosine") picks the decay. "cosine": a cosine over every step after the warm-up.
    "wsd" (warmup-stable-decay): `lr` held constant until the last `cfg.decay` steps, then 1 - sqrt of their
    elapsed share (Hägele et al. 2024: it beats a linear decay, and a constant phase lets any of its checkpoints
    start a decay of its own: one long run serves runs of many lengths)."""
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    schedule = getattr(cfg, "schedule", "cosine")
    if schedule == "cosine":
        t = min(1.0, (step - warmup) / max(1, total - warmup))
        return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))
    if schedule == "wsd":
        t = min(1.0, max(0.0, (step - (total - cfg.decay)) / max(1, cfg.decay)))
        return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * (1 - math.sqrt(t)))
    raise ValueError(f"unknown schedule {schedule}; one of {SCHEDULES}")


def param_groups(params: list[torch.nn.Parameter], model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay on Linear weights only (not embeddings, norms, biases or measurement parameters)."""
    decay = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Linear)}
    groups = [
        {"params": [p for p in params if id(p) in decay], "weight_decay": weight_decay},
        {"params": [p for p in params if id(p) not in decay], "weight_decay": 0.0},
    ]
    return [g for g in groups if g["params"]]


def device_lrs(opts: list[torch.optim.Optimizer]) -> None:
    """Every group's lr as its own device tensor (a captured step reads it, the schedule fills it), and
    its configured value as `base_lr`."""
    for opt in opts:
        for g in opt.param_groups:
            g.setdefault("base_lr", float(g["lr"]))
            g["lr"] = torch.tensor(float(g["lr"]), device=g["params"][0].device)


def set_lr_scale(opts: list[torch.optim.Optimizer], scale: float) -> None:
    for opt in opts:
        for g in opt.param_groups:
            g["lr"].fill_(g["base_lr"] * scale)


def make_optimizers(model: torch.nn.Module, hidden: list[torch.nn.Parameter], cfg,
                    lr_scale: dict[int, float] | None = None,
                    params: list[torch.nn.Parameter] | None = None,
                    blocks: dict[int, int] | None = None, stacked: bool = False,
                    autotune: bool = False) -> list[torch.optim.Optimizer]:
    """Muon or NorMuon (`cfg.optimizer`, casmi.optim) on the `hidden` weight matrices and AdamW on every
    other trained parameter (`requires_grad`), capturable in a CUDA graph (device learning rates, see device_lrs).
    `lr_scale` (parameter id -> factor) scales some parameters' learning rates (their own groups). `params`: the
    parameters to train, a subset of `model`'s (default all of them; `hidden` must lie within it), where one
    model's parameters are split across optimisers stepped by different losses. An optimiser with no parameters to
    train is left out (a run that trains no hidden matrix has AdamW alone). `blocks` (parameter id -> count): hidden
    matrices Muon orthogonalises as that many row blocks (fused projections, `casmi.optim.Muon`'s `blocks`).
    `stacked`: Muon keeps the hidden weights and their gradients in standing per-shape stacks (`casmi.optim.Muon`),
    the same update without a gather and copy-back per step; build it after the model is on its device. `autotune`:
    Muon's matmuls autotuned (`casmi.optim.Muon`), equal to rounding.

    Muon's weights take decoupled weight decay `cfg.muon_wd` (cautious for NorMuon). Without it their
    norms grow without bound: orthogonalised updates have a fixed size whatever the weight's, and in the
    inverse model every hidden matrix grew 10x in RMS in 7 epochs until training diverged.

    Parameters with a true `scalar` attribute (`p.scalar = True`: gains and residual weights) take their own AdamW group
    at `cfg.scalar_lr_mult` (default 1) times the lr, betas (.9, .99) and no decay, as modded-nanogpt's scalars: a
    scalar's every step is a large change of the function, which the slower second moment smooths."""
    if cfg.optimizer not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {cfg.optimizer}; one of {OPTIMIZERS}")
    lr_scale = lr_scale or {}
    ids = {id(p) for p in hidden}
    rest = [p for p in (model.parameters() if params is None else params) if id(p) not in ids and p.requires_grad]

    def by_scale(params: list[torch.nn.Parameter]) -> dict[float, list[torch.nn.Parameter]]:
        out: dict[float, list[torch.nn.Parameter]] = {}
        for p in params:
            out.setdefault(lr_scale.get(id(p), 1.0), []).append(p)
        return out

    normuon = cfg.optimizer == "normuon"
    blocks = blocks or {}
    if unknown := set(blocks) - {id(p) for p in hidden}:
        raise ValueError(f"{len(unknown)} weights split into blocks are not hidden matrices")
    split: dict[tuple[float, int], list[torch.nn.Parameter]] = {}
    for k, ps in by_scale(hidden).items():
        for p in ps:
            split.setdefault((k, blocks.get(id(p), 1)), []).append(p)
    muon_groups = [{"params": ps, "lr": cfg.muon_lr * k, "blocks": b} for (k, b), ps in split.items()]
    scalars = [p for p in rest if getattr(p, "scalar", False)]
    rest = [p for p in rest if not getattr(p, "scalar", False)]
    adam_groups = [g | {"lr": cfg.lr * k} for k, ps in by_scale(rest).items() for g in param_groups(ps, model, cfg.weight_decay)]
    if scalars:
        adam_groups.append({"params": scalars, "lr": cfg.lr * getattr(cfg, "scalar_lr_mult", 1.0), "weight_decay": 0.0,
                            "betas": (0.9, 0.99)})
    opts = []
    if muon_groups:
        opts.append(Muon(muon_groups, lr=cfg.muon_lr, momentum=0.95, normuon=normuon, weight_decay=cfg.muon_wd,
                         stacked=stacked, autotune=autotune))
    if adam_groups:
        opts.append(torch.optim.AdamW(adam_groups, lr=cfg.lr, betas=(0.9, 0.98), fused=True, capturable=True))
    device_lrs(opts)
    return opts


@torch.no_grad()
def take(totals: torch.Tensor) -> np.ndarray:
    """A step log's running `totals`, read into numpy and then zeroed in place for the next window. The read is
    always a copy: on CPU `.cpu()` is the tensor itself and `.numpy()` shares its memory, so a bare
    `totals.cpu().numpy()` read before `zero_()` comes back zeroed."""
    out = totals.to("cpu", copy=True).numpy()
    totals.zero_()
    return out


def grad_norm(params: list[torch.nn.Parameter]) -> torch.Tensor:
    """The global gradient norm of `params` (a diagnostic: it clips nothing), on the device, so a captured
    step can record it."""
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in params if p.grad is not None])))


class GradNorms:
    """Gradient norm per top-level submodule and per direct parameter of `model` (`names`, as
    "grad/<name>"), computed on the device, so a captured step can record them. Each submodule named in `expand`
    (dotted, as `named_modules` names it) also gets the norms of its own children and direct parameters, as
    "grad/<name>.<child>"; name a child too ("spec", "spec.layers") to go a level deeper."""

    def __init__(self, model: torch.nn.Module, expand: tuple[str, ...] = ()):
        modules = dict(model.named_modules())
        if missing := [name for name in expand if not name or name not in modules]:
            raise ValueError(f"no submodules {missing} to expand")
        groups = []
        for prefix, mod in [("", model), *((f"{name}.", modules[name]) for name in expand)]:
            groups += [(prefix + name, list(child.parameters())) for name, child in mod.named_children()]
            groups += [(prefix + name, [p]) for name, p in mod.named_parameters(recurse=False)]
        self.groups = [(name, ps) for name, ps in groups if ps]
        self.names = [f"grad/{name}" for name, _ in self.groups]

    def __call__(self) -> list[torch.Tensor]:
        norms = []
        for _, ps in self.groups:
            grads = [p.grad for p in ps if p.grad is not None]
            norms.append(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))) if grads
                         else torch.zeros((), device=ps[0].device))
        return norms


class Rewind:
    """A copy of a run's trained state (parameters, optimiser state, `EMA`s) that `restore` writes back into the
    same tensors, so CUDA graphs captured on them stay valid. Optimiser state made after the copy (a fresh run's
    first steps create it) is zeroed, its initial value for AdamW and Muon. For warm-up calls that must not
    advance a run (`casmi.cuda_graph.prewarm`: its calls are real steps)."""

    def __init__(self, params: list[torch.nn.Parameter], opts: list[torch.optim.Optimizer], emas: list[EMA]):
        self.opts, self.emas = opts, emas
        self.live = [*params, *(t for e in emas for t in (*e.avg, e.n))]
        with torch.no_grad():
            self.saved = [t.detach().clone() for t in self.live]
            self.state = [(t, t.detach().clone()) for t in self._opt_state()]  # holds the tensors: their ids stay theirs

    def _opt_state(self) -> list[torch.Tensor]:
        values = [v for opt in self.opts for s in opt.state.values() for v in s.values()]
        if not all(isinstance(v, torch.Tensor) for v in values):
            raise TypeError("optimiser state outside tensors cannot be rewound in place")
        return values

    @torch.no_grad()
    def restore(self) -> None:
        torch._foreach_copy_(self.live, self.saved)
        known = {id(t) for t, _ in self.state}
        if not known <= {id(t) for t in self._opt_state()}:
            raise RuntimeError("optimiser state was replaced, not updated in place: a graph may hold the old tensors")
        for t, saved in self.state:
            t.copy_(saved)
        for t in self._opt_state():
            if id(t) not in known:
                t.zero_()


def ema_decay(cfg, steps_per_epoch: int) -> float:
    return 1 - 1 / max(1.0, cfg.ema_epochs * steps_per_epoch)


def _ema_update(params: list[torch.Tensor], avg: list[torch.Tensor], weight: torch.Tensor) -> None:
    delta = torch._foreach_sub(params, avg)
    torch._foreach_mul_(delta, weight)
    torch._foreach_add_(avg, delta)


# The same update fused by Inductor: one pass that reads each parameter and average once and writes the average,
# instead of eager's three (a temporary difference written and read twice). Inductor's FMA contraction is off
# (`emulate_precision_casts`), so each element rounds as eager's sub, mul and add do: bitwise the eager update. The
# weight is computed eagerly (Triton's division is not eager's correctly rounded one). Compiled on first use, not at
# import: `torch.compile` imports Dynamo (about 1.5 s), and serving imports this module.
# A compile with `emulate_precision_casts` switches the process from Triton's bundled libdevice to the CUDA
# toolkit's from then on (`torch._inductor.runtime.compile_tasks._set_triton_libdevice_path`), and each FX cache
# entry records the libdevice it was built with: graphs compiled after the first fused update key differently from
# those before it, so a process that compiles them in another order misses their entries.
# The pin lives in `casmi.cuda_graph` (`pin_libdevice`, at import). One region per EMA: its parameter list is one
# layout, its update one variant.
def _ema_update_fused():
    from casmi.cuda_graph import compiled

    return compiled(_ema_update, variants=1, fullgraph=True, options={"emulate_precision_casts": True})


def _parameter_order(model: torch.nn.Module, params, saved_model: dict) -> tuple[list[str], list[str]]:
    """(`params`' names in their order now, the same names in the order a saved state dict of `model` keeps).

    Only for positional state built over a registration-ordered subset of `model.parameters()` (as one's and gen's
    trainers build theirs): a list in another order (omni's `param_sets`) is not named by the state dict's order."""
    name = {id(p): n for n, p in model.named_parameters()}
    now = [name[id(p)] for p in params]
    rank = {n: i for i, n in enumerate(name.values())}
    assert all(rank[a] < rank[b] for a, b in zip(now, now[1:], strict=False)), "params are not in the model's registration order"
    keep = set(now)
    then = [k for k in saved_model if k in keep]
    assert len(then) == len(now), f"the checkpoint holds {len(then)} of the {len(now)} parameters"
    return now, then


def ema_weights(model: torch.nn.Module, saved: dict) -> dict[str, torch.Tensor]:
    """A training checkpoint's (`saved`: its "model" state dict and "ema" `EMA.state_dict`) weights, with the EMA
    in place of `model.trained()`'s parameters, by name.

    `EMA.avg` is a list in `trained()`'s order when the checkpoint was written. That order is the modules'
    registration order, which code changes move (de5d91f1 moved a trunk block's cross-attention layers), so the list
    is named by the checkpoint's own state dict, whose keys keep the order the parameters had then. Zipping it with
    the current `trained()` misplaces every tensor after the first moved one (f0 step 4737 under de5d91f1: qkv into
    ln_cross), silently where the moved tensors share a shape."""
    _, then = _parameter_order(model, model.trained(), saved["model"])
    avg = saved["ema"]["avg"]
    assert len(avg) == len(then), (len(avg), len(then))
    out = dict(zip(then, avg, strict=True))
    bad = [k for k, v in out.items() if v.shape != saved["model"][k].shape]
    assert not bad, f"EMA entries do not match their parameters' shapes: {bad[:4]}"
    return saved["model"] | out


def require_saved_order(model: torch.nn.Module, params, saved_model: dict) -> None:
    """Refuse to resume positional state (`EMA.avg`, optimiser moments and NorMuon stacks, all in `params`' order at
    save time) into a model whose parameters register in another order since: it would load misplaced, and silently
    where the moved parameters share a shape. Read a run's averaged weights by name instead (`ema_weights`)."""
    now, then = _parameter_order(model, params, saved_model)
    if now != then:
        moved = next(i for i, (a, b) in enumerate(zip(now, then, strict=True)) if a != b)
        raise RuntimeError(f"this code registers the parameters in another order than the checkpoint did (first at "
                           f"{moved}: {now[moved]} now, {then[moved]} then): its EMA and optimiser state cannot "
                           f"resume positionally")


class EMA:
    """Exponential moving average of parameters, warm-started (decay min(d, (1 + n) / (10 + n))). The
    update count lives on the device, so an update can be captured. `fused`: the update compiled into one pass
    over the parameters (bitwise the eager one, see `_ema_update_fused`)."""

    def __init__(self, params: list[torch.nn.Parameter], decay: float, fused: bool = False):
        self.params = params
        self.avg = [p.detach().clone() for p in params]
        self.decay = decay
        self.n = torch.zeros((), device=params[0].device)
        self.fused = fused
        self._update = None  # the fused update, compiled on first use

    @torch.no_grad()
    def update(self) -> None:
        d = torch.clamp((1 + self.n) / (10 + self.n), max=self.decay)
        if self.fused and self._update is None:
            self._update = _ema_update_fused()
        (self._update if self.fused else _ema_update)(self.params, self.avg, 1 - d)
        self.n += 1

    @contextmanager
    def applied(self):
        """Temporarily load the averaged weights into the model."""
        with torch.no_grad():
            backup = [p.detach().clone() for p in self.params]
            torch._foreach_copy_(self.params, self.avg)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.params, backup)

    def state_dict(self) -> dict:
        return {"avg": self.avg, "n": self.n}

    def load_state_dict(self, state: dict) -> None:
        with torch.no_grad():
            torch._foreach_copy_(self.avg, state["avg"])
            self.n.fill_(float(state["n"]))


class _AnchoredL2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, count: int, *inputs: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(*inputs)
        ctx.count = count
        gap = torch._foreach_sub(inputs[:count], inputs[count:])
        # Match the reported scalar from separate FP32 norms, including their rounding.
        return torch.stack(torch._foreach_norm(gap)).square().sum().mul(0.5)

    @staticmethod
    def backward(ctx, cotangent: torch.Tensor) -> tuple:
        count = ctx.count
        inputs = ctx.saved_tensors
        gap = torch._foreach_sub(inputs[:count], inputs[count:])
        grad = torch._foreach_mul(gap, cotangent)
        anchors = torch._foreach_neg(grad) if any(ctx.needs_input_grad[count + 1:]) else (None,) * count
        return (None, *grad, *anchors)


def anchored_l2(learned: tuple[torch.Tensor, ...], anchors: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Half the squared L2 distance, with a batched backward.

    Its derivative is the parameter difference. Computing it directly avoids
    the per-weight division, zero mask and rescaling of norm-square autograd
    and still supports higher derivatives. The forward retains the original
    arithmetic, with any difference in the backward limited to rounding.
    """
    return _AnchoredL2.apply(len(learned), *learned, *anchors)


class GraphedUpdate:
    """Record clip, optimiser and EMA together after one eager warm-up.

    This is for a single training device with capturable optimisers. Build it
    after restoring checkpoint state and keep the parameter groups, optimiser
    state buffers and EMA fixed in place. The learning-rate schedule writes
    the same device scalars as the regular step. Replays stage actual gradient
    values, retaining the original skip/decay semantics for absent gradients.
    Batches with a different set of live gradients use the regular step.
    """

    def __init__(
        self, params: list[torch.nn.Parameter], opts: list[torch.optim.Optimizer],
        ema: EMA, max_grad_norm: float, *, enabled: bool = True,
    ):
        self.params, self.opts, self.ema = params, opts, ema
        self.max_grad_norm = max_grad_norm
        self.enabled = enabled and params[0].is_cuda
        self._pattern: tuple[int, ...] | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._grads: list[torch.Tensor] = []
        self._norm: torch.Tensor | None = None
        self._warmup_stream: torch.cuda.Stream | None = None

    def _body(self) -> torch.Tensor:
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
        torch._assert_async(torch.isfinite(norm), "nonfinite IsoFormer gradient")
        for opt in self.opts:
            opt.step()
        self.ema.update()
        return norm

    @torch.no_grad()
    def __call__(self, scale: float) -> torch.Tensor:
        set_lr_scale(self.opts, scale)
        if self.enabled:
            active = tuple(i for i, p in enumerate(self.params) if p.grad is not None)
            if active and active == self._pattern:
                norm = self._replay(active)
            elif active and self._pattern is None:
                from casmi.cuda_graph import eager

                # Warm the same update on a side stream before capturing it.
                self._warmup_stream = torch.cuda.Stream(device=self.params[0].device)

                def warm():
                    self._norm = self._body()

                eager(warm, self._warmup_stream)
                self._pattern = active
                norm = self._norm
            else:
                norm = self._body()
        else:
            norm = self._body()
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)
        return norm

    def _replay(self, active: tuple[int, ...]) -> torch.Tensor:
        grads = [self.params[i].grad for i in active]
        if self._graph is None:
            from casmi.cuda_graph import capture

            self._grads = [torch.empty_like(g) for g in grads]
            torch._foreach_copy_(self._grads, grads)
            for i, grad in zip(active, self._grads, strict=True):
                self.params[i].grad = grad

            def run():
                self._norm = self._body()

            self._graph = capture(run)
            self._warmup_stream = None
        else:
            torch._foreach_copy_(self._grads, grads)
        self._graph.replay()
        # Each replay writes the same output. The caller owns this step's norm.
        return self._norm.clone()
