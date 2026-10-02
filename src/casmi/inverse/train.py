"""Contrastive training of the inverse model with same-formula database decoys as hard negatives.

Each step takes B training molecules with one sampled spectrum each. Every spectrum is scored
against all B positives and all B*K decoys in the batch (K same-formula isomers per molecule);
entries sharing the target's metric key are masked. Validation measures isomer discrimination:
the rank of the true structure among its own same-formula decoys, per held-out spectrum.

    uv run python -m casmi.inverse.train --set run_dir=runs/inverse/base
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torch.utils.tensorboard import SummaryWriter

from casmi.autocull import AutoCullHook, MetricSpec
from casmi.checkpoint import Checkpointer, save_atomic
from casmi.config import parse_config
from casmi.device import compile_dynamic
from casmi.inverse.data import (
    FingerprintStore,
    collate_fingerprints,
    collate_spectra,
    concat_fingerprints,
    key_hash,
)
from casmi.inverse.model import InverseConfig, InverseModel
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]
AUTOCULL_EXIT = 3


@dataclass
class InverseTrainConfig:
    model: InverseConfig = field(default_factory=InverseConfig)
    splits: str = "data/splits"
    run_dir: str = "runs/inverse/base"
    epochs: float = 40.0
    lr: float = 5e-4
    weight_decay: float = 0.05
    warmup_steps: int = 2000
    min_lr_frac: float = 0.05
    batch_mols: int = 256
    decoys: int = 15
    max_peaks: int = 128
    max_abs_ppm: float = 20.0
    min_peaks: int = 2
    high_res_only: bool = True
    eval_every: int = 2000
    workers: int = 12
    seed: int = 0
    compile: bool = True
    checkpoint_minutes: float = 5.0  # resumable last.pt at least this often (and at every evaluation)
    cull_warmup: int = 5
    cull_patience: int = 8


class MoleculeData:
    """Per-molecule positives (corpus fingerprints) and same-formula decoy ranges."""

    def __init__(self):
        structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "formula"])
        assert (structures["mol_id"].to_numpy() == np.arange(structures.height)).all()
        self.fp = FingerprintStore.load(ROOT / "data/corpus/fp")
        decoys = pl.read_parquet(ROOT / "data/decoys/decoys.parquet", columns=["formula", "key"]).with_row_index("row")
        self.decoy_fp = FingerprintStore.load(ROOT / "data/decoys/fp")
        self.decoy_hash = np.array([key_hash(k) for k in decoys["key"].to_list()], np.int64)
        self.mol_hash = np.array([key_hash(k) for k in structures["key"].to_list()], np.int64)
        ranges = decoys.group_by("formula").agg(pl.col("row").min().alias("lo"), (pl.col("row").max() + 1).alias("hi"))
        r = structures.select("mol_id", "formula", "key").join(ranges, on="formula", how="left").sort("mol_id")
        self.lo = r["lo"].fill_null(0).to_numpy().astype(np.int64)
        self.hi = r["hi"].fill_null(0).to_numpy().astype(np.int64)

    def decoy_rows(self, m: int) -> np.ndarray:
        rows = np.arange(self.lo[m], self.hi[m])
        return rows[self.decoy_hash[rows] != self.mol_hash[m]]


class ContrastiveBatches(IterableDataset):
    def __init__(self, groups: dict[int, np.ndarray], mols: MoleculeData, spectra: SpectrumStore,
                 cfg: InverseTrainConfig, seed: int):
        self.mol_ids = np.array(sorted(groups))
        self.groups, self.mols, self.spectra, self.cfg, self.seed = groups, mols, spectra, cfg, seed
        self.epoch = 0
        self.skip = 0  # batches of this epoch already consumed (resumption)

    def __len__(self) -> int:
        return len(self.mol_ids) // self.cfg.batch_mols

    def __iter__(self):
        info = get_worker_info()
        rng = np.random.default_rng((self.seed, self.epoch))
        order = rng.permutation(self.mol_ids)
        B = self.cfg.batch_mols
        for b in range(len(self)):
            chunk = order[b * B : (b + 1) * B]
            # Every worker consumes the same random stream so batches are identical regardless of sharding.
            spec = [int(rng.choice(self.groups[m])) for m in chunk]
            decoys = [rng.permutation(self.mols.decoy_rows(m))[: self.cfg.decoys] for m in chunk]
            if b < self.skip or (info is not None and b % info.num_workers != info.id):
                continue
            yield self.build(chunk, spec, decoys)

    def build(self, chunk, spec, decoys) -> dict[str, torch.Tensor]:
        mols = self.mols
        rows = np.concatenate(decoys).astype(np.int64)
        hashes = np.concatenate([mols.mol_hash[chunk], mols.decoy_hash[rows]])
        batch = collate_spectra(self.spectra, spec, self.cfg.max_peaks)
        batch.update(concat_fingerprints(mols.fp.gather(np.asarray(chunk, np.int64)), mols.decoy_fp.gather(rows)))
        batch["mol_hash"] = torch.from_numpy(hashes)
        batch["target_hash"] = torch.from_numpy(mols.mol_hash[chunk])
        return batch


def contrastive_loss(spec_fn, mol_fn, scale, batch) -> tuple[torch.Tensor, torch.Tensor]:
    s = spec_fn(batch)
    m = mol_fn(batch["fp_idx"], batch["fp_val"], batch["fp_off"])
    logits = scale * s.float() @ m.float().T  # (B, M)
    B = s.shape[0]
    target = torch.arange(B, device=s.device)
    dup = (batch["mol_hash"][None, :] == batch["target_hash"][:, None])
    dup[target, target] = False
    logits = logits.masked_fill(dup, -torch.inf)
    loss = F.cross_entropy(logits, target)
    acc = (logits.argmax(1) == target).float().mean()
    return loss, acc


@torch.no_grad()
def isomer_eval(spec_fn, mol_fn, scale, val_specs: np.ndarray, mol_id: np.ndarray, mols: MoleculeData,
                spectra: SpectrumStore, cfg: InverseTrainConfig, device) -> dict[str, float]:
    """Rank of the true structure among all its same-formula decoys, per held-out spectrum."""
    emb = []
    for start in range(0, len(val_specs), 512):
        specs = val_specs[start : start + 512].tolist()
        batch = {k: v.to(device) for k, v in collate_spectra(spectra, specs, cfg.max_peaks).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb.append(spec_fn(batch).float())
    emb = torch.cat(emb)
    rr, ce, n_dec = [], [], []
    owners = mol_id[val_specs]
    for m in np.unique(owners):
        rows = mols.decoy_rows(int(m))
        fps = [mols.fp.get(int(m))] + [mols.decoy_fp.get(int(r)) for r in rows]
        fb = {k: v.to(device) for k, v in collate_fingerprints(fps).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            me = mol_fn(fb["fp_idx"], fb["fp_val"], fb["fp_off"]).float()
        scores = scale * emb[torch.from_numpy(np.flatnonzero(owners == m)).to(device)] @ me.T  # (n_spec, 1 + D)
        true = scores[:, :1]
        rank = 1 + (scores[:, 1:] > true).sum(1) + 0.5 * (scores[:, 1:] == true).sum(1)
        rr.append(1.0 / rank)
        ce.append(torch.logsumexp(scores, 1) - true[:, 0])
        n_dec.append(len(rows))
    return {"val_isomer_mrr": torch.cat(rr).mean().item(), "val_isomer_ce": torch.cat(ce).mean().item(),
            "val_decoys": float(np.mean(n_dec))}


def main(argv: list[str] | None = None) -> None:
    from casmi.forward.train import eligible_spectra, group_by_mol, lr_at, param_groups

    cfg = parse_config(InverseTrainConfig(), argv)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    run = ROOT / cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)

    spectra = SpectrumStore()
    cfg.model.n_adducts = len(spectra.adducts)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    mols = MoleculeData()
    ok = eligible_spectra(spectra, None, cfg)
    ok &= mols.hi[spectra.mol_id] > mols.lo[spectra.mol_id]
    splits = ROOT / cfg.splits
    train = ok.copy()
    train[np.isin(spectra.mol_id, np.load(splits / "train_excluded_mols.npy"))] = False
    train[np.load(splits / "train_excluded_spectra.npy")] = False
    val = np.load(splits / "val_spectra.npy")
    val = val[ok[val]]
    groups = group_by_mol(np.nonzero(train)[0], spectra.mol_id)
    ds = ContrastiveBatches(groups, mols, spectra, cfg, cfg.seed)
    model = InverseModel(cfg.model).to(device)
    opt = torch.optim.AdamW(param_groups(list(model.parameters()), model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.98), fused=True)
    spec_fn = torch.compile(model.spec) if cfg.compile else model.spec
    mol_fn = compile_dynamic(model.mol) if cfg.compile else model.mol
    hook = AutoCullHook(
        {"val_isomer_mrr": MetricSpec("max", 0.003), "val_isomer_ce": MetricSpec("min", 0.01)},
        warmup_evaluations=cfg.cull_warmup, patience_evaluations=cfg.cull_patience,
    )
    total = int(cfg.epochs * len(ds))
    step, best, in_epoch = 0, -math.inf, 0
    ckpt = run / "last.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        hook.load_state_dict(state["hook"])
        step, best, ds.epoch, in_epoch = state["step"], state["best"], state["epoch"], state["in_epoch"]
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
    checkpointer = Checkpointer(ckpt, lambda: {
        "model": model.state_dict(), "opt": opt.state_dict(), "hook": hook.state_dict(), "step": step, "best": best,
        "epoch": ds.epoch, "in_epoch": in_epoch, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
        "config": asdict(cfg)}, cfg.checkpoint_minutes)
    writer = SummaryWriter(run / "tb")
    if step == 0:
        writer.add_text("config", f"```\n{json.dumps(asdict(cfg), indent=2)}\n```")
    print(f"train {len(groups)} molecules / {int(train.sum())} spectra; val {len(val)} spectra; "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; {len(ds)} steps/epoch, {total} total",
          flush=True)
    t0 = time.time()
    acc_loss, acc_acc, acc_n = torch.zeros((), device=device), torch.zeros((), device=device), 0
    while step < total:
        ds.skip = in_epoch
        loader = DataLoader(ds, batch_size=None, num_workers=cfg.workers, pin_memory=True, prefetch_factor=4)
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, cfg)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, acc = contrastive_loss(spec_fn, mol_fn, model.scale(), batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            in_epoch += 1
            acc_loss += loss.detach()
            acc_acc += acc
            acc_n += 1
            if step % 100 == 0:
                rate = 100 * cfg.batch_mols / (time.time() - t0)
                loss_avg = (acc_loss / acc_n).item()
                writer.add_scalar("train/loss", loss_avg, step)
                writer.add_scalar("train/acc", (acc_acc / acc_n).item(), step)
                writer.add_scalar("train/grad_norm", gn.item(), step)
                writer.add_scalar("train/scale", model.scale().item(), step)
                writer.add_scalar("train/lr", opt.param_groups[0]["lr"], step)
                writer.add_scalar("perf/spectra_per_s", rate, step)
                if step % 1000 == 0:
                    print(f"step {step} loss {loss_avg:.4f} {rate:.0f} spectra/s", flush=True)
                acc_loss.zero_()
                acc_acc.zero_()
                acc_n, t0 = 0, time.time()
            evaluating = step % cfg.eval_every == 0 or step == total
            if evaluating:
                model.eval()
                metrics = isomer_eval(spec_fn, mol_fn, model.scale(), val, spectra.mol_id, mols, spectra, cfg, device)
                model.train()
                for k, v in metrics.items():
                    writer.add_scalar(f"val/{k}", v, step)
                writer.flush()
                print(f"eval step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
                decision = hook(val_isomer_mrr=metrics["val_isomer_mrr"], val_isomer_ce=metrics["val_isomer_ce"])
                if metrics["val_isomer_mrr"] > best:
                    best = metrics["val_isomer_mrr"]
                    save_atomic({"model": model.state_dict(), "config": asdict(cfg), "step": step}, run / "best.pt")
            checkpointer.maybe_save(force=evaluating)
            if evaluating and decision.should_cull:
                print(f"AUTOCULL step {step}: {decision.reason}", flush=True)
                writer.close()
                sys.exit(AUTOCULL_EXIT)
            if step >= total:
                break
        else:
            ds.epoch += 1
            in_epoch = 0
    writer.close()
    print(f"done step {step}, best val_isomer_mrr {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
