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
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from casmi.autocull import AutoCullHook, MetricSpec
from casmi.config import parse_config
from casmi.data.domains import DOMAIN_INDEX
from casmi.forward.data import Collator, MoleculeSource
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.molstore import MolStore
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
    """Shuffles molecules each epoch, samples up to R spectra each, and packs batches.

    Molecules are drawn in shuffled pools of `bucket_pool` batches' worth, sorted by fragment count
    within a pool, and cut into batches under two budgets: (spectrum, fragment) pairs, and padded
    fragment slots (molecules x largest fragment count), which bounds the dense pooling tensors.
    Batch order is shuffled. `epoch` is set by the training loop (workers get a fresh copy).
    """

    def __init__(self, groups: dict[int, np.ndarray], n_frag: np.ndarray, cfg: TrainConfig, seed: int, shuffle: bool = True):
        self.mols = np.array(sorted(groups))
        self.groups = groups
        self.n_frag = n_frag
        self.cfg = cfg
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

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

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        order = rng.permutation(self.mols) if self.shuffle else self.mols
        R = self.cfg.spectra_per_mol
        items = []
        for m in order:
            specs = self.groups[m]
            if len(specs) > R:
                specs = rng.choice(specs, R, replace=False) if self.shuffle else specs[:R]
            items.append((int(m), [int(x) for x in specs]))
        if not self.shuffle:
            yield from self._pack(items)
            return
        pool = self.cfg.bucket_pool * self.cfg.max_mols
        batches = [b for i in range(0, len(items), pool) for b in self._pack(items[i : i + pool])]
        for i in rng.permutation(len(batches)):
            yield batches[i]

    def __len__(self) -> int:
        total = sum(int(self.n_frag[m]) * min(len(s), self.cfg.spectra_per_mol) for m, s in self.groups.items())
        return max(1, math.ceil(total / self.cfg.pair_budget))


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


def make_loader(groups, n_frag, cfg, store, collator, shuffle, seed) -> DataLoader:
    sampler = MoleculeBatchSampler(groups, n_frag, cfg, seed, shuffle)
    return DataLoader(
        _SamplerDataset(sampler), batch_size=1, collate_fn=StoreCollator(store, collator),
        num_workers=cfg.workers, pin_memory=True, persistent_workers=False, prefetch_factor=4,
    )


class _SamplerDataset(torch.utils.data.IterableDataset):
    """Yields the sampler's batches, sharded across loader workers."""

    def __init__(self, sampler: MoleculeBatchSampler):
        self.sampler = sampler

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        for i, b in enumerate(self.sampler):
            if info is None or i % info.num_workers == info.id:
                yield b

    def __len__(self) -> int:
        return len(self.sampler)


def lr_at(step: int, total: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    t = min(1.0, (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    ll, expl, n = 0.0, 0.0, 0
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
        ll += out["spec_ll"].sum().item()
        expl += out["explained"].sum().item()
        n += out["spec_ll"].numel()
    model.train()
    return {"val_ll": ll / n, "val_explained": expl / n}


def main(argv: list[str] | None = None) -> None:
    cfg = parse_config(TrainConfig(), argv)

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = ROOT / cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    spectra = SpectrumStore()
    store = MolStore(ROOT / cfg.molstore)
    cfg.model.n_adducts = len(spectra.adducts)
    ok = eligible_spectra(spectra, store, cfg)
    splits = ROOT / cfg.splits
    excluded_mols = np.load(splits / "train_excluded_mols.npy")
    excluded_specs = np.load(splits / "train_excluded_spectra.npy")
    train_mask = ok.copy()
    train_mask[np.isin(spectra.mol_id, excluded_mols)] = False
    train_mask[excluded_specs] = False
    val_specs = np.load(splits / "val_spectra.npy")
    val_specs = val_specs[ok[val_specs]]

    n_frag = np.diff(store.frag_off)
    train_groups = group_by_mol(np.nonzero(train_mask)[0], spectra.mol_id)
    val_groups = group_by_mol(val_specs, spectra.mol_id)
    print(f"train: {len(train_groups)} molecules / {int(train_mask.sum())} spectra; "
          f"val: {len(val_groups)} molecules / {len(val_specs)} spectra", flush=True)

    collator = Collator(spectra, max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    train_loader = make_loader(train_groups, n_frag, cfg, store, collator, True, cfg.seed)
    val_loader = make_loader(val_groups, n_frag, cfg, store, collator, False, 0)

    model = ForwardModel(cfg.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params / 1e6:.2f}M", flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "emb" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "emb" not in n)]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(0.9, 0.98), fused=True,
    )
    fwd = torch.compile(model, dynamic=True) if cfg.compile else model

    hook = AutoCullHook(
        {"val_ll": MetricSpec("max", cfg.cull_min_delta)},
        warmup_evaluations=cfg.cull_warmup, patience_evaluations=cfg.cull_patience,
    )
    steps_per_epoch = len(train_loader)
    total = int(cfg.epochs * steps_per_epoch)
    step, best = 0, -math.inf
    ckpt = run / "last.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        hook.load_state_dict(state["hook"])
        step, best = state["step"], state["best"]
        train_loader.dataset.sampler.epoch = state["epoch"]  # resumes at the start of that epoch
    writer = SummaryWriter(run / "tb")
    log = (run / "metrics.jsonl").open("a")
    print(f"steps/epoch {steps_per_epoch}, total {total}", flush=True)

    t0, seen, acc_loss, acc_n = time.time(), 0, torch.zeros((), device=device), 0
    sampler = train_loader.dataset.sampler
    while step < total:
        for batch in train_loader:
            batch = to_device(batch, device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, cfg)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = fwd(batch)
            loss = -out["spec_ll"].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            acc_loss += loss.detach()
            acc_n += 1
            seen += len(batch["spec_mol"])
            step += 1
            if step % 100 == 0:
                rate = seen / (time.time() - t0)
                rec = {"step": step, "loss": (acc_loss / acc_n).item(), "grad_norm": gn.item(),
                       "lr": opt.param_groups[0]["lr"], "spectra_per_s": rate,
                       "sigma_ppm_timstof": math.exp(model.log_sigma_ppm[DOMAIN_INDEX["timstof"]].item())}
                for k, v in rec.items():
                    writer.add_scalar(f"train/{k}", v, step)
                print(json.dumps(rec), flush=True)
                acc_loss.zero_()
                acc_n = 0
            if step % cfg.eval_every == 0 or step == total:
                metrics = evaluate(fwd, val_loader, device)
                for k, v in metrics.items():
                    writer.add_scalar(f"val/{k}", v, step)
                decision = hook(**metrics)
                log.write(json.dumps({"step": step, **metrics}) + "\n")
                log.flush()
                print(json.dumps({"step": step, **metrics}), flush=True)
                state = {"model": model.state_dict(), "opt": opt.state_dict(), "hook": hook.state_dict(),
                         "step": step, "best": max(best, metrics["val_ll"]),
                         "epoch": sampler.epoch, "config": asdict(cfg)}
                torch.save(state, ckpt)
                if metrics["val_ll"] > best:
                    best = metrics["val_ll"]
                    torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": step}, run / "best.pt")
                if decision.should_cull:
                    print("AUTOCULL " + json.dumps({"step": step, "reason": decision.reason, **metrics}), flush=True)
                    sys.exit(AUTOCULL_EXIT)
            if step >= total:
                break
        sampler.epoch += 1
    print(json.dumps({"done": step, "best_val_ll": best}), flush=True)


if __name__ == "__main__":
    main()
