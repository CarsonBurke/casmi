"""Generative training of the forward model: maximise log P(spectrum | molecule, conditions).

Molecules are the sampling unit (every eligible molecule once per epoch, with up to R of its spectra),
so heavily re-measured library compounds do not dominate. Shuffled molecules are packed greedily into
batches of a static shape (BatchShape, fitted to a budget of (spectrum, fragment) pairs, which dominate
compute), and the whole train step runs as one CUDA graph (casmi.forward.graph).
"""

from __future__ import annotations

import json
import math
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from casmi.autocull import AutoCullHook, MetricSpec
from casmi.checkpoint import Checkpointer, save_atomic
from casmi.config import parse_config
from casmi.data.domains import DOMAIN_INDEX
from casmi.forward.data import BatchOverflow, BatchShape, Collator, MoleculeSource, item_costs, pack_greedy
from casmi.forward.graph import (
    GraphedForward,
    StaticBatch,
    TrainStep,
    compile_forward,
    use_expandable_segments,
)
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.molstore import MolStore
from casmi.optim import Muon
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]
AUTOCULL_EXIT = 3


@dataclass
class TrainConfig:
    model: ForwardConfig = field(default_factory=ForwardConfig)
    molstore: str = "data/molstore/corpus"
    splits: str = "data/splits"
    run_dir: str = "runs/forward/base"
    epochs: float = 30.0
    lr: float = 4e-4
    weight_decay: float = 0.05
    # "adamw"; "muon": Muon (orthogonalised momentum) on hidden weight matrices, AdamW on the rest;
    # "normuon": as muon with Polar Express, neuron-wise normalisation and cautious weight decay (casmi.optim).
    optimizer: str = "muon"
    muon_lr: float = 0.02
    muon_wd: float = 0.05  # normuon only: decoupled, lr-scaled, cautious
    # Durations in epochs, so the schedule does not depend on the batch size.
    # > 0: also evaluate an exponential moving average of the weights over about this many epochs; the
    # better of the two is kept.
    ema_epochs: float = 0.5
    warmup_epochs: float = 1.0
    min_lr_frac: float = 0.05
    spectra_per_mol: int = 4
    # Static batch shape (BatchShape.fit): pairs per batch; every other dimension at this quantile of
    # pair-budgeted batches; token rows and fragment chunks; edge capacity per peak.
    pair_budget: int = 1_900_000  # ~13.9 GiB peak (6.8 GiB per million pairs): the old step's 11.7 GiB plus ~2 GB
    shape_quantile: float = 0.99
    row_len: int = 256
    chunk_len: int = 256
    edges_per_peak: float = 2.5
    max_peaks: int = 128
    intensity_power: float = 0.5
    max_abs_ppm: float = 20.0
    min_peaks: int = 2
    high_res_only: bool = True
    eval_every_epochs: float = 0.5
    workers: int = 14
    seed: int = 0
    compile_mode: str = "default"
    checkpoint_minutes: float = 5.0  # resumable last.pt at least this often (and at every evaluation)
    cull_warmup: int = 6
    cull_patience: int = 8
    cull_min_delta: float = 0.005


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


class MoleculeBatchSampler:
    """Shuffles molecules each epoch, samples up to `spectra_per_mol` spectra each, and packs them in that
    order into batches: a batch closes when the next molecule would exceed one of `limits` (per COSTS
    dimension; set from the BatchShape before use).

    The training loop sets `epoch` and `skip` (batches already consumed in that epoch, for exact
    resumption); workers receive a fresh copy every epoch. With `all_spectra` (evaluation, no shuffle),
    every spectrum is used: a molecule's spectra are split into items of `spectra_per_mol`.
    """

    def __init__(self, groups: dict[int, np.ndarray], store: MolStore, n_peaks: np.ndarray, cfg: TrainConfig, seed: int,
                 shuffle: bool = True, all_spectra: bool = False):
        self.mols = np.array(sorted(groups))
        self.groups = groups
        self.store = store
        self.n_peaks = n_peaks
        self.cfg = cfg
        self.seed = seed
        self.shuffle = shuffle
        self.all_spectra = all_spectra
        self.limits: np.ndarray | None = None
        self.epoch = 0
        self.skip = 0

    def items(self) -> list[tuple[int, list[int]]]:
        rng = np.random.default_rng((self.seed, self.epoch))
        order = rng.permutation(self.mols) if self.shuffle else self.mols
        R = self.cfg.spectra_per_mol
        items = []
        for m in order:
            specs = self.groups[m]
            if self.all_spectra:
                items.extend((int(m), [int(x) for x in specs[i : i + R]]) for i in range(0, len(specs), R))
                continue
            if len(specs) > R:
                specs = rng.choice(specs, R, replace=False) if self.shuffle else specs[:R]
            items.append((int(m), [int(x) for x in specs]))
        return items

    def costs(self, items: list[tuple[int, list[int]]]) -> np.ndarray:
        return item_costs(self.store, self.n_peaks, items, self.cfg.max_peaks)

    def batches(self) -> list[list[tuple[int, list[int]]]]:
        items = self.items()
        ends = pack_greedy(self.costs(items), self.limits)
        return [items[a:b] for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True)]

    def __iter__(self):
        for i, b in enumerate(self.batches()[self.skip :]):
            yield self.skip + i, b


def fit_shape(sampler: MoleculeBatchSampler, cfg: TrainConfig) -> BatchShape:
    """The static batch shape for this data (deterministic, so a resumed run gets the same one)."""
    return BatchShape.fit(sampler.costs(sampler.items()), cfg.pair_budget, cfg.shape_quantile, cfg.row_len,
                          cfg.chunk_len, cfg.edges_per_peak)


def collate_fitting(collator: Collator, items: list[tuple[MoleculeSource, list[int]]]) -> list[tuple[list, dict]]:
    """(items, batch) parts covering `items`: one batch unless they overflow the static shape (edges or
    row packing, which the sampler cannot see), then halves, recursively, down to single spectra."""
    try:
        return [(items, collator(items))]
    except BatchOverflow:
        if len(items) > 1:
            h = len(items) // 2
            return collate_fitting(collator, items[:h]) + collate_fitting(collator, items[h:])
        src, specs = items[0]
        if len(specs) == 1:
            raise
        h = len(specs) // 2
        return collate_fitting(collator, [(src, specs[:h])]) + collate_fitting(collator, [(src, specs[h:])])


class StoreCollator:
    """Maps a sampler batch (index, molecule ids) to {"index", "parts": [batch, ...]}; picklable for workers."""

    def __init__(self, store: MolStore, collator: Collator):
        self.store = store
        self.collator = collator

    def __call__(self, batch):
        ((index, items),) = batch
        parts = collate_fitting(self.collator, [(MoleculeSource(self.store, m), specs) for m, specs in items])
        return {"index": index, "parts": [b for _, b in parts]}


def group_by_mol(spec_ids: np.ndarray, mol_id: np.ndarray) -> dict[int, np.ndarray]:
    order = np.argsort(mol_id[spec_ids], kind="stable")
    s = spec_ids[order]
    mols, starts = np.unique(mol_id[s], return_index=True)
    return {int(m): arr for m, arr in zip(mols, np.split(s, starts[1:]), strict=True)}


class _SamplerDataset(torch.utils.data.IterableDataset):
    """Yields the sampler's (index, batch) pairs, sharded round-robin across loader workers (order preserved)."""

    def __init__(self, sampler: MoleculeBatchSampler):
        self.sampler = sampler

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        for i, b in enumerate(self.sampler):
            if info is None or i % info.num_workers == info.id:
                yield b


def make_loader(sampler: MoleculeBatchSampler, store, collator, workers: int) -> DataLoader:
    return DataLoader(
        _SamplerDataset(sampler), batch_size=1, collate_fn=StoreCollator(store, collator),
        num_workers=workers, pin_memory=True, persistent_workers=False, prefetch_factor=4,
    )


def lr_at(step: int, total: int, warmup: int, cfg: TrainConfig) -> float:
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def param_groups(params: list[torch.nn.Parameter], model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay on Linear weights only (not embeddings, norms, biases or measurement parameters)."""
    decay = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Linear)}
    return [
        {"params": [p for p in params if id(p) in decay], "weight_decay": weight_decay},
        {"params": [p for p in params if id(p) not in decay], "weight_decay": 0.0},
    ]


def hidden_matrices(model: ForwardModel) -> list[torch.nn.Parameter]:
    """Weights Muon applies to: Linear layers between hidden states, i.e. not the item head (an output
    layer over a large vocabulary) and not the narrow score / gate projections."""
    return [m.weight for m in model.modules()
            if isinstance(m, torch.nn.Linear) and min(m.weight.shape) >= 16 and m is not model.item_out]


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


def make_optimizers(model: ForwardModel, cfg: TrainConfig) -> list[torch.optim.Optimizer]:
    """Optimisers whose steps can be captured in a CUDA graph (device learning rates, see device_lrs)."""
    params = list(model.parameters())
    adamw = dict(lr=cfg.lr, betas=(0.9, 0.98), fused=True, capturable=True)
    if cfg.optimizer == "adamw":
        opts = [torch.optim.AdamW(param_groups(params, model, cfg.weight_decay), **adamw)]
    elif cfg.optimizer in ("muon", "normuon"):
        hidden = hidden_matrices(model)
        ids = {id(p) for p in hidden}
        rest = [p for p in params if id(p) not in ids]
        normuon = cfg.optimizer == "normuon"
        opts = [Muon(hidden, lr=cfg.muon_lr, momentum=0.95, normuon=normuon, weight_decay=cfg.muon_wd if normuon else 0.0),
                torch.optim.AdamW(param_groups(rest, model, cfg.weight_decay), **adamw)]
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer}")
    device_lrs(opts)
    return opts


def ema_decay(cfg: TrainConfig, steps_per_epoch: int) -> float:
    return 1 - 1 / max(1.0, cfg.ema_epochs * steps_per_epoch)


class EMA:
    """Exponential moving average of parameters, warm-started (decay min(d, (1 + n) / (10 + n))). The
    update count lives on the device, so an update can be captured."""

    def __init__(self, params: list[torch.nn.Parameter], decay: float):
        self.params = params
        self.avg = [p.detach().clone() for p in params]
        self.decay = decay
        self.n = torch.zeros((), device=params[0].device)

    @torch.no_grad()
    def update(self) -> None:
        d = torch.clamp((1 + self.n) / (10 + self.n), max=self.decay)
        delta = torch._foreach_sub(self.params, self.avg)
        torch._foreach_mul_(delta, 1 - d)
        torch._foreach_add_(self.avg, delta)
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


def evaluate(forward: GraphedForward, loader) -> dict[str, float]:
    """Mean spectrum log-likelihood and explained intensity over the loader's spectra."""
    sums = torch.zeros(3, device=forward.batch.buf.device, dtype=torch.float64)
    for item in loader:
        for part in item["parts"]:
            out = forward(part["buf"])
            valid = forward.batch.views["spec_valid"]
            sums += torch.stack([out["spec_ll"].sum(), out["explained"].sum(), valid.sum()]).double()
    ll, expl, n = sums.tolist()
    return {"val_ll": ll / n, "val_explained": expl / n}


def main(argv: list[str] | None = None) -> None:
    cfg = parse_config(TrainConfig(), argv)
    use_expandable_segments()

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    run = ROOT / cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)

    spectra = SpectrumStore()
    store = MolStore(ROOT / cfg.molstore)
    cfg.model.n_adducts = len(spectra.adducts)
    ok = eligible_spectra(spectra, store, cfg)
    splits = ROOT / cfg.splits
    train_mask = ok.copy()
    train_mask[np.isin(spectra.mol_id, np.load(splits / "train_excluded_mols.npy"))] = False
    train_mask[np.load(splits / "train_excluded_spectra.npy")] = False
    val_specs = np.load(splits / "val_spectra.npy")
    val_specs = val_specs[ok[val_specs]]

    n_peaks = np.diff(spectra.peak_off)
    train_groups = group_by_mol(np.nonzero(train_mask)[0], spectra.mol_id)
    val_groups = group_by_mol(val_specs, spectra.mol_id)
    sampler = MoleculeBatchSampler(train_groups, store, n_peaks, cfg, cfg.seed)
    val_sampler = MoleculeBatchSampler(val_groups, store, n_peaks, cfg, 0, shuffle=False, all_spectra=True)
    shape = fit_shape(sampler, cfg)
    sampler.limits = val_sampler.limits = shape.limits()
    collator = Collator(spectra, shape, max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    train_loader = make_loader(sampler, store, collator, cfg.workers)
    val_loader = make_loader(val_sampler, store, collator, cfg.workers)
    (run / "config.json").write_text(json.dumps(asdict(cfg) | {"shape": asdict(shape)}, indent=2))

    epoch0 = sampler.batches()
    steps_per_epoch = len(epoch0)
    total = int(cfg.epochs * steps_per_epoch)
    # Loss = summed spectrum log-likelihood over a fixed per-batch spectrum count, so every spectrum gets
    # the same gradient weight whatever the size of the batch it lands in.
    spectra_per_batch = sum(len(sp) for b in epoch0 for _, sp in b) / steps_per_epoch

    model = ForwardModel(cfg.model).to(device)
    opts = make_optimizers(model, cfg)
    ema = EMA(list(model.parameters()), ema_decay(cfg, steps_per_epoch)) if cfg.ema_epochs > 0 else None
    warmup = max(1, round(cfg.warmup_epochs * steps_per_epoch))
    eval_every = max(1, round(cfg.eval_every_epochs * steps_per_epoch))
    metrics_spec = {"val_ll": MetricSpec("max", cfg.cull_min_delta)}
    if ema is not None:
        metrics_spec["ema_val_ll"] = MetricSpec("max", cfg.cull_min_delta)
    hook = AutoCullHook(metrics_spec, warmup_evaluations=cfg.cull_warmup, patience_evaluations=cfg.cull_patience)
    step, best, in_epoch, in_part = 0, -math.inf, 0, 0  # next batch of the epoch, next part of that batch
    ckpt = run / "last.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state.get("shape") != asdict(shape):
            raise SystemExit(f"{ckpt} was written for batch shape {state.get('shape')}, not {asdict(shape)}")
        model.load_state_dict(state["model"])
        for opt, s in zip(opts, state["opt"], strict=True):
            opt.load_state_dict(s)
        device_lrs(opts)
        if ema is not None:
            ema.load_state_dict(state["ema"])
        hook.load_state_dict(state["hook"])
        step, best, sampler.epoch = state["step"], state["best"], state["epoch"]
        in_epoch, in_part = state["in_epoch"], state["in_part"]
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
    checkpointer = Checkpointer(ckpt, lambda: {
        "model": model.state_dict(), "opt": [opt.state_dict() for opt in opts], "hook": hook.state_dict(),
        "ema": ema.state_dict() if ema is not None else None, "step": step, "best": best, "epoch": sampler.epoch,
        "in_epoch": in_epoch, "in_part": in_part, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
        "config": asdict(cfg), "shape": asdict(shape)}, cfg.checkpoint_minutes)

    fwd = compile_forward(model, cfg.compile_mode)
    batch = StaticBatch(shape, device)
    train_step = TrainStep(model, fwd, opts, ema, batch, spectra_per_batch)
    eval_forward = GraphedForward(model, fwd, batch, torch.bfloat16, pool=train_step.pool)
    writer = SummaryWriter(run / "tb")
    if step == 0:
        writer.add_text("config", f"```\n{json.dumps(asdict(cfg) | {'shape': asdict(shape)}, indent=2)}\n```")
    print(f"train {len(train_groups)} molecules / {int(train_mask.sum())} spectra; val {len(val_groups)} molecules / "
          f"{len(val_specs)} spectra; {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; "
          f"{steps_per_epoch} steps/epoch, {total} total, {spectra_per_batch:.0f} spectra/batch; {shape}", flush=True)

    t0, seen, split_batches = time.time(), 0, 0
    while step < total:
        sampler.skip = in_epoch
        for item in train_loader:
            parts = item["parts"]
            split_batches += len(parts) > 1
            for k, part in enumerate(parts):
                if k < in_part:  # trained before the checkpoint this run resumed from
                    continue
                scale = lr_at(step, total, warmup, cfg) / cfg.lr
                set_lr_scale(opts, scale)
                train_step(part["buf"])
                seen += part["n_spectra"]
                step += 1
                in_epoch, in_part = (item["index"] + 1, 0) if k == len(parts) - 1 else (item["index"], k + 1)
                if step % 100 == 0:
                    dt = time.time() - t0
                    nll, n = train_step.totals.tolist()
                    train_step.totals.zero_()
                    for name, v in zip(train_step.diag_names, train_step.diag.tolist(), strict=True):
                        writer.add_scalar(name, v, step)
                    writer.add_scalar("train/nll_per_spectrum", nll / n, step)
                    writer.add_scalar("train/grad_norm", train_step.grad_norm.item(), step)
                    writer.add_scalar("train/lr_scale", scale, step)
                    writer.add_scalar("train/split_batches", split_batches, step)
                    writer.add_scalar("perf/spectra_per_s", seen / dt, step)
                    writer.add_scalar("perf/steps_per_s", 100 / dt, step)
                    for dom in ("timstof", "qtof", "orbitrap"):
                        writer.add_scalar(f"measure/sigma_ppm_{dom}", model.log_sigma_ppm[DOMAIN_INDEX[dom]].exp().item(), step)
                        for mode, name in ((0, "neg"), (1, "pos")):
                            writer.add_scalar(f"measure/offset_ppm_{dom}_{name}", model.offset_ppm[DOMAIN_INDEX[dom], mode].item(), step)
                    writer.add_scalar("measure/sigma_abs_mda", 1e3 * model.log_sigma_abs.exp().item(), step)
                    if step % 1000 == 0:
                        print(f"step {step} nll {nll / n:.4f} {seen / dt:.0f} spectra/s {100 / dt:.1f} steps/s", flush=True)
                    seen, t0 = 0, time.time()
                evaluating = step % eval_every == 0 or step == total
                if evaluating:
                    metrics = evaluate(eval_forward, val_loader)
                    candidates = [("raw", metrics["val_ll"], model.state_dict())]
                    if ema is not None:
                        with ema.applied():
                            m = evaluate(eval_forward, val_loader)
                            candidates.append(("ema", m["val_ll"], {k: v.clone() for k, v in model.state_dict().items()}))
                        metrics |= {f"ema_{k}": v for k, v in m.items()}
                    for k, v in metrics.items():
                        writer.add_scalar(f"val/{k}", v, step)
                    writer.flush()
                    decision = hook(**{k: metrics[k] for k in metrics_spec})
                    print(f"eval step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
                    kind, val, weights = max(candidates, key=lambda c: c[1])
                    if val > best:
                        best = val
                        save_atomic({"model": weights, "config": asdict(cfg), "shape": asdict(shape), "step": step,
                                     "weights": kind}, run / "best.pt")
                    seen, t0 = 0, time.time()
                checkpointer.maybe_save(force=evaluating)
                if evaluating and decision.should_cull:
                    print(f"AUTOCULL step {step}: {decision.reason}", flush=True)
                    writer.close()
                    sys.exit(AUTOCULL_EXIT)
                if step >= total:
                    break
            if step >= total:
                break
        else:
            sampler.epoch += 1
            in_epoch = in_part = 0
    writer.close()
    print(f"done step {step}, best val_ll {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
