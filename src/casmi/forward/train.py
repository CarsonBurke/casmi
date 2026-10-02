"""Generative training of the forward model: maximise log P(spectrum | molecule, conditions).

Molecules are the sampling unit (every eligible molecule once per epoch, with up to R of its spectra),
so heavily re-measured library compounds do not dominate. Batches are packed to a budget on
(spectrum, fragment) pairs, which is what dominates compute and memory.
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
from casmi.device import compile_dynamic
from casmi.forward.data import Collator, MoleculeSource
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.molstore import MolStore
from casmi.optim import NorMuon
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
    # > 0: also evaluate an exponential moving average of the weights; the better of the two is kept.
    ema_decay: float = 0.999
    warmup_steps: int = 2000
    min_lr_frac: float = 0.05
    spectra_per_mol: int = 4
    pair_budget: int = 400_000
    slot_budget: int = 160_000
    max_mols: int = 160
    bucket_pool: int = 64
    max_peaks: int = 128
    intensity_power: float = 0.5
    max_abs_ppm: float = 20.0
    min_peaks: int = 2
    high_res_only: bool = True
    eval_every: int = 1000
    workers: int = 14
    seed: int = 0
    compile: bool = True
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
    """Shuffles molecules each epoch, samples up to `max_spectra` spectra each, and packs batches.

    Molecules are drawn in shuffled pools of `bucket_pool` batches' worth, sorted by fragment count
    within a pool, and cut into batches under two budgets: (spectrum, fragment) pairs, and padded
    fragment slots (molecules x largest fragment count), which bounds the dense pooling tensors.
    Batch order is shuffled. The training loop sets `epoch` and `skip` (batches already consumed
    in that epoch, for exact resumption); workers receive a fresh copy every epoch. With
    `all_spectra`, every spectrum is used: a molecule's spectra are split into chunks of
    `spectra_per_mol`, so no batch exceeds the budgets however many spectra a molecule has.
    """

    def __init__(self, groups: dict[int, np.ndarray], n_frag: np.ndarray, cfg: TrainConfig, seed: int,
                 shuffle: bool = True, all_spectra: bool = False):
        self.mols = np.array(sorted(groups))
        self.groups = groups
        self.n_frag = n_frag
        self.cfg = cfg
        self.seed = seed
        self.shuffle = shuffle
        self.all_spectra = all_spectra
        self.epoch = 0
        self.skip = 0

    def _pack(self, items: list[tuple[int, list[int]]]) -> list[list[tuple[int, list[int]]]]:
        items = sorted(items, key=lambda it: self.n_frag[it[0]])
        batches, cur, pairs = [], [], 0
        for m, specs in items:
            f = int(self.n_frag[m])
            # Sorted ascending, so the newest molecule is the largest: padded slots = f * (len + 1).
            over = pairs + f * len(specs) > self.cfg.pair_budget or f * (len(cur) + 1) > self.cfg.slot_budget
            if cur and (over or len(cur) == self.cfg.max_mols):
                batches.append(cur)
                cur, pairs = [], 0
            cur.append((m, specs))
            pairs += f * len(specs)
        if cur:
            batches.append(cur)
        return batches

    def batches(self) -> list[list[tuple[int, list[int]]]]:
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
        if not self.shuffle:
            return self._pack(items)
        pool = self.cfg.bucket_pool * self.cfg.max_mols
        batches = [b for i in range(0, len(items), pool) for b in self._pack(items[i : i + pool])]
        return [batches[i] for i in rng.permutation(len(batches))]

    def __iter__(self):
        yield from self.batches()[self.skip :]

    def __len__(self) -> int:
        return len(self.batches()) - self.skip


class StoreCollator:
    """Maps sampler output (molecule ids) to MoleculeSources and collates; picklable for workers."""

    def __init__(self, store: MolStore, collator: Collator):
        self.store = store
        self.collator = collator

    def __call__(self, batch):
        (items,) = batch
        return self.collator([(MoleculeSource(self.store, m), specs) for m, specs in items])


def group_by_mol(spec_ids: np.ndarray, mol_id: np.ndarray) -> dict[int, np.ndarray]:
    order = np.argsort(mol_id[spec_ids], kind="stable")
    s = spec_ids[order]
    mols, starts = np.unique(mol_id[s], return_index=True)
    return {int(m): arr for m, arr in zip(mols, np.split(s, starts[1:]), strict=True)}


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


class _SamplerDataset(torch.utils.data.IterableDataset):
    """Yields the sampler's batches, sharded round-robin across loader workers (order preserved)."""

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


def lr_at(step: int, total: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    t = min(1.0, (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps))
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


def make_optimizers(model: ForwardModel, cfg: TrainConfig) -> list[torch.optim.Optimizer]:
    params = list(model.parameters())
    if cfg.optimizer == "adamw":
        return [torch.optim.AdamW(param_groups(params, model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.98), fused=True)]
    hidden = hidden_matrices(model)
    ids = {id(p) for p in hidden}
    rest = [p for p in params if id(p) not in ids]
    if cfg.optimizer == "muon":
        matrices = torch.optim.Muon(hidden, lr=cfg.muon_lr, weight_decay=0.0, momentum=0.95, nesterov=True)
    elif cfg.optimizer == "normuon":
        matrices = NorMuon(hidden, lr=cfg.muon_lr, momentum=0.95, beta2=0.95, weight_decay=cfg.muon_wd)
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer}")
    return [matrices, torch.optim.AdamW(param_groups(rest, model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.98), fused=True)]


class EMA:
    """Exponential moving average of parameters, warm-started (decay min(d, (1 + n) / (10 + n)))."""

    def __init__(self, params: list[torch.nn.Parameter], decay: float):
        self.params = params
        self.avg = [p.detach().clone() for p in params]
        self.decay = decay
        self.n = 0

    @torch.no_grad()
    def update(self) -> None:
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        torch._foreach_lerp_(self.avg, self.params, 1 - d)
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
        self.n = state["n"]


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    ll = torch.zeros((), device=device, dtype=torch.float64)
    expl = torch.zeros((), device=device, dtype=torch.float64)
    n = 0
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
        ll += out["spec_ll"].sum()
        expl += out["explained"].sum()
        n += out["spec_ll"].numel()
    model.train()
    return {"val_ll": (ll / n).item(), "val_explained": (expl / n).item()}


def main(argv: list[str] | None = None) -> None:
    cfg = parse_config(TrainConfig(), argv)

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = ROOT / cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)

    spectra = SpectrumStore()
    store = MolStore(ROOT / cfg.molstore)
    cfg.model.n_adducts = len(spectra.adducts)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    ok = eligible_spectra(spectra, store, cfg)
    splits = ROOT / cfg.splits
    train_mask = ok.copy()
    train_mask[np.isin(spectra.mol_id, np.load(splits / "train_excluded_mols.npy"))] = False
    train_mask[np.load(splits / "train_excluded_spectra.npy")] = False
    val_specs = np.load(splits / "val_spectra.npy")
    val_specs = val_specs[ok[val_specs]]

    n_frag = np.diff(store.frag_off)
    train_groups = group_by_mol(np.nonzero(train_mask)[0], spectra.mol_id)
    val_groups = group_by_mol(val_specs, spectra.mol_id)
    collator = Collator(spectra, max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    sampler = MoleculeBatchSampler(train_groups, n_frag, cfg, cfg.seed)
    val_sampler = MoleculeBatchSampler(val_groups, n_frag, cfg, 0, shuffle=False, all_spectra=True)
    train_loader = make_loader(sampler, store, collator, cfg.workers)
    val_loader = make_loader(val_sampler, store, collator, cfg.workers)

    epoch0 = sampler.batches()
    steps_per_epoch = len(epoch0)
    total = int(cfg.epochs * steps_per_epoch)
    # Loss = summed spectrum log-likelihood over a fixed per-batch spectrum count, so every spectrum gets
    # the same gradient weight whatever the size of the batch it lands in.
    spectra_per_batch = sum(len(sp) for b in epoch0 for _, sp in b) / steps_per_epoch

    model = ForwardModel(cfg.model).to(device)
    opts = make_optimizers(model, cfg)
    for opt in opts:
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    ema = EMA(list(model.parameters()), cfg.ema_decay) if cfg.ema_decay > 0 else None
    fwd = compile_dynamic(model) if cfg.compile else model
    metrics_spec = {"val_ll": MetricSpec("max", cfg.cull_min_delta)}
    if ema is not None:
        metrics_spec["ema_val_ll"] = MetricSpec("max", cfg.cull_min_delta)
    hook = AutoCullHook(metrics_spec, warmup_evaluations=cfg.cull_warmup, patience_evaluations=cfg.cull_patience)
    step, best, in_epoch = 0, -math.inf, 0
    ckpt = run / "last.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        for opt, s in zip(opts, state["opt"], strict=True):
            opt.load_state_dict(s)
        if ema is not None:
            ema.load_state_dict(state["ema"])
        hook.load_state_dict(state["hook"])
        step, best, sampler.epoch, in_epoch = state["step"], state["best"], state["epoch"], state["in_epoch"]
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
    checkpointer = Checkpointer(ckpt, lambda: {
        "model": model.state_dict(), "opt": [opt.state_dict() for opt in opts], "hook": hook.state_dict(),
        "ema": ema.state_dict() if ema is not None else None, "step": step, "best": best, "epoch": sampler.epoch,
        "in_epoch": in_epoch, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
        "config": asdict(cfg)}, cfg.checkpoint_minutes)
    writer = SummaryWriter(run / "tb")
    if step == 0:
        writer.add_text("config", f"```\n{json.dumps(asdict(cfg), indent=2)}\n```")
    print(f"train {len(train_groups)} molecules / {int(train_mask.sum())} spectra; val {len(val_groups)} molecules / "
          f"{len(val_specs)} spectra; {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; "
          f"{steps_per_epoch} steps/epoch, {total} total, {spectra_per_batch:.0f} spectra/batch", flush=True)

    t0, seen, acc_loss, acc_n = time.time(), 0, torch.zeros((), device=device), 0
    while step < total:
        sampler.skip = in_epoch
        for batch in train_loader:
            batch = to_device(batch, device)
            scale = lr_at(step, total, cfg) / cfg.lr
            for opt in opts:
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * scale
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = fwd(batch)
            loss = -out["spec_ll"].sum() / spectra_per_batch
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            loss.backward()
            if (step + 1) % 100 == 0:
                # Diagnostics before clipping: which part of the model carries the gradient.
                for name, mod in model.named_children():
                    grads = [p.grad for p in mod.parameters() if p.grad is not None]
                    if grads:
                        writer.add_scalar(f"grad/{name}", torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads])).item(), step + 1)
                for name in ("offset_ppm", "log_sigma_ppm", "log_sigma_abs"):
                    writer.add_scalar(f"grad/{name}", getattr(model, name).grad.norm().item(), step + 1)
                gate = out["noise_gate"]
                for stat in ("mean", "min", "max"):
                    writer.add_scalar(f"diag/noise_gate_{stat}", getattr(gate, stat)().item(), step + 1)
                writer.add_scalar("diag/logit_absmax", out["logit_absmax"].item(), step + 1)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for opt in opts:
                opt.step()
            if ema is not None:
                ema.update()
            acc_loss += -out["spec_ll"].detach().mean()
            acc_n += 1
            seen += len(batch["spec_mol"])
            step += 1
            in_epoch += 1
            if step % 100 == 0:
                dt = time.time() - t0
                writer.add_scalar("train/nll_per_spectrum", (acc_loss / acc_n).item(), step)
                writer.add_scalar("train/grad_norm", gn.item(), step)
                writer.add_scalar("train/lr_scale", scale, step)
                writer.add_scalar("perf/spectra_per_s", seen / dt, step)
                for dom in ("timstof", "qtof", "orbitrap"):
                    writer.add_scalar(f"measure/sigma_ppm_{dom}", model.log_sigma_ppm[DOMAIN_INDEX[dom]].exp().item(), step)
                    for mode, name in ((0, "neg"), (1, "pos")):
                        writer.add_scalar(f"measure/offset_ppm_{dom}_{name}", model.offset_ppm[DOMAIN_INDEX[dom], mode].item(), step)
                writer.add_scalar("measure/sigma_abs_mda", 1e3 * model.log_sigma_abs.exp().item(), step)
                if step % 1000 == 0:
                    print(f"step {step} nll {(acc_loss / acc_n).item():.4f} {seen / dt:.0f} spectra/s", flush=True)
                acc_loss.zero_()
                acc_n, seen, t0 = 0, 0, time.time()
            evaluating = step % cfg.eval_every == 0 or step == total
            if evaluating:
                metrics = evaluate(fwd, val_loader, device)
                candidates = [("raw", metrics["val_ll"], model.state_dict())]
                if ema is not None:
                    with ema.applied():
                        m = evaluate(fwd, val_loader, device)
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
                    save_atomic({"model": weights, "config": asdict(cfg), "step": step, "weights": kind}, run / "best.pt")
            checkpointer.maybe_save(force=evaluating)
            if evaluating and decision.should_cull:
                print(f"AUTOCULL step {step}: {decision.reason}", flush=True)
                writer.close()
                sys.exit(AUTOCULL_EXIT)
            if step >= total:
                break
        else:
            sampler.epoch += 1
            in_epoch = 0
    writer.close()
    print(f"done step {step}, best val_ll {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
