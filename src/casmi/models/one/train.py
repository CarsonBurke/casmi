"""Train the one model's writer and chemistry prior (`casmi.one.diffusion.Denoiser`); invoke through an mlq GPU
allocation.

    python -m casmi.one.train --out runs/one/NAME [--recipe JSON] [--minutes 12]

A step is one batch of one atom bucket (`casmi.one.data.Batches`): measured-spectrum queries, prior structures with
synthesised spectra, and prior structures with their formula only (the condition dropped: the chemistry prior). The
loss is the sum over those three groups of their mean negative ELBO per structure (`Denoiser.loss`, nats), divided
by `LOSS_SCALE`. Each bucket's loss is compiled once (static shapes); bf16 autocast; NorMuon on the blocks' matrices
and AdamW on the rest (`casmi.training.make_optimizers`), one optimiser.

Model selection (`Reads`, every `eval_every` steps on the averaged weights): the negative ELBO of the series-held-out
cell's truths (`casmi.aligned.holdout`: pools z_np, z_other, z_mate) given their spectra and given their formula
alone, and of the S1 development queries beside them (the in-database cell; S1's keys train in no role), each the mean
of `READ_DRAWS` fixed draws per structure (a fixed seed: the read is deterministic). `best.pt` holds the averaged
weights at the lowest held-out z negative ELBO with spectra: the objective is generalisation to structures whose series
no training row holds, so in-distribution loss never selects. Everything goes to TensorBoard (OUT/tb): train/*,
read/<cell>/{nelbo,nelbo_formula,evidence}.

The hold-out file's sha256 is kept in every checkpoint; a resume under another hold-out is refused. An invocation
runs for `--minutes` and saves last.pt; the same command resumes it (weights, moments, averages,
step, the stream's position), so a run is a chain of 15-minute jobs. Outputs: last.pt, best.pt, status.json,
reads.jsonl, tb/.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from casmi.checkpoint import save_atomic
from casmi.cuda_graph import compiled as compile_fn
from casmi.one.diffusion import Denoiser, levels
from casmi.one.trunk import EVIDENCE, Condition, Graph, TrunkConfig
from casmi.training import EMA, lr_at, make_optimizers, require_saved_order, set_lr_scale

ROOT = Path(__file__).resolve().parents[4]
LOSS_SCALE = 100.0  # nats per structure; the loss's scale only
READ_DRAWS = 4
GROUPS = ("queries", "synth", "formula_only")


@dataclass
class Recipe:
    steps: int = 60_000
    lr: float = 3e-4
    min_lr_frac: float = 0.0
    weight_decay: float = 0.01
    optimizer: str = "normuon"
    muon_lr: float = 0.005
    muon_wd: float = 0.05
    warmup: int = 500
    schedule: str = "wsd"
    decay: int = 3000
    seed: int = 0
    ema_steps: int = 1000
    eval_every: int = 1500
    log_every: int = 50
    workers: int = 4
    pack: str = "data/aligned/wpack2"
    graphs: str = "data/one/graphs"
    synth: str = "data/aligned/synth2"
    np_share: float = 0.85
    holdout: str = "data/aligned/holdouts/novel_z.parquet"
    model: dict = field(default_factory=dict)


def load_model(path: Path) -> tuple[Denoiser, TrunkConfig, dict]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = TrunkConfig(**state["config"])
    model = Denoiser(config)
    model.load_state_dict(state["model"])
    return model, config, state


def tensors(batch: dict[str, np.ndarray], device) -> tuple[Graph, dict[str, torch.Tensor], torch.Tensor]:
    t = {k: torch.as_tensor(v).to(device, non_blocking=True) for k, v in batch.items() if k != "bucket"}
    g = Graph(t["element"].long(), t["node"].long(), t["edge"].long(), t["formula"].long(), t["charge"].long())
    return g, {k: t[k] for k in EVIDENCE}, t["ok"]


def batch_loss(model: Denoiser, g: Graph, evidence: dict[str, torch.Tensor], ok: torch.Tensor, u: torch.Tensor,
               queries: int, evidence_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The step's loss and per-group (mean nelbo, mean nelbo per variable) (3, 2). Rows: queries, synthesised,
    formula-only; the evidence covers the first `evidence_rows`."""
    B = g.element.shape[0]
    cond = model.trunk.evidence(g.formula[:evidence_rows], **evidence)
    pad = B - evidence_rows
    cond = Condition(torch.cat([cond.tokens, cond.tokens.new_zeros(pad, *cond.tokens.shape[1:])]),
                     torch.cat([cond.mask, cond.mask.new_zeros(pad, cond.mask.shape[1])]))
    out = model.loss(g, cond, u)
    w = ok.float()
    bounds = (0, queries, evidence_rows, B)
    stats = []
    loss = 0.0
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        n = w[a:b].sum().clamp(min=1)
        mean = (out["nelbo"][a:b] * w[a:b]).sum() / n
        per_var = (out["nelbo"][a:b] / out["variables"][a:b] * w[a:b]).sum() / n
        stats.append(torch.stack([mean, per_var]))
        loss = loss + mean
    return loss / LOSS_SCALE, torch.stack(stats)


class Reads:
    """The development reads (module docstring): per cell, fixed batches of truths with their spectra."""

    def __init__(self, recipe: Recipe, config: TrunkConfig):
        from casmi.aligned.holdout import queries
        from casmi.aligned.pack import WriterPack
        from casmi.one.data import read_set

        pack = WriterPack(ROOT / recipe.pack)
        graphs = ROOT / recipe.graphs
        self.sets = []
        held = queries(pack, ROOT / recipe.holdout)
        for pool in ("z_np", "z_other", "z_mate"):
            part = held.filter(pool=pool)
            self.sets.append(read_set(f"holdout_{pool}", pack, graphs, config, part["qid"].to_numpy(), part["mol"].to_numpy(),
                                      [np.asarray(s, np.int64)[: config.spectra] for s in part["spectra"].to_list()]))
        s1 = pack.queries.filter(set="s1")
        mols = s1["mol"].to_numpy() if "mol" in s1.columns else self._mols(pack, s1)
        for pool in ("e180", "other"):
            keep = (s1["pool"] == pool).to_numpy()
            self.sets.append(read_set(f"s1_{pool}", pack, graphs, config, s1["qid"].to_numpy()[keep], mols[keep],
                                      [np.asarray(s, np.int64)[: config.spectra] for s, k in zip(s1["spectra"].to_list(), keep, strict=False) if k]))

    @staticmethod
    def _mols(pack, q) -> np.ndarray:
        index = {int(m): i for i, m in enumerate(pack.molecules["mol_id"].to_list())}
        return np.array([index.get(int(m), -1) for m in q["mol_id"].to_list()])

    @torch.no_grad()
    def __call__(self, model: Denoiser, device) -> dict[str, dict[str, float]]:
        out = {}
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(1234)
            for rs in self.sets:
                cond_sum, free_sum, var_sum, n = 0.0, 0.0, 0.0, 0
                for batch in rs.batches:
                    g, ev, ok = tensors({k: v for k, v in batch.items() if k != "qid"}, device)
                    B = g.element.shape[0]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        cond = model.trunk.evidence(g.formula, **ev)
                        for _ in range(READ_DRAWS):
                            u = torch.rand(B, device=device).clamp(min=1e-6)
                            state = torch.cuda.get_rng_state(device)
                            c = model.loss(g, cond, u)
                            torch.cuda.set_rng_state(state, device)  # the same hidden sets for both terms
                            f = model.loss(g, None, u)
                            w = ok.float()
                            cond_sum += float((c["nelbo"] * w).sum())
                            free_sum += float((f["nelbo"] * w).sum())
                            var_sum += float((c["variables"] * w).sum())
                    n += int(ok.sum()) * READ_DRAWS
                n = max(1, n)
                out[rs.name] = {"nelbo": cond_sum / n, "nelbo_formula": free_sum / n, "evidence": (free_sum - cond_sum) / n,
                                "variables": var_sum / n, "n": n // READ_DRAWS}
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recipe", default="{}")
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--until", type=int, default=0, help="stop the chain at this step (the schedule is unchanged)")
    args = ap.parse_args()
    train(args.out, json.loads(args.recipe), args.minutes, args.until)


def train(out: Path, overrides: dict, minutes: float, until: int = 0) -> None:
    from torch.utils.tensorboard import SummaryWriter

    from casmi.one.data import BUCKETS, Batches

    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    last = out / "last.pt"
    saved = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    recipe = Recipe(**saved["recipe"]) if saved else Recipe(**overrides)
    from casmi.aligned.holdout import digest

    held = digest(ROOT / recipe.holdout)
    if saved and saved.get("holdout_sha256") != held:
        raise SystemExit(f"{last} was trained under another hold-out ({saved.get('holdout_sha256')}, now {held})")
    config = TrunkConfig(**recipe.model)
    model = Denoiser(config).to(device)
    hidden = model.hidden_matrices()
    opts = make_optimizers(model, hidden, recipe)
    params = [p for p in model.parameters() if p.requires_grad]
    ema = EMA(params, 1 - 1 / recipe.ema_steps)
    step, best = 0, float("inf")
    if saved:
        model.load_state_dict(saved["model"])
        require_saved_order(model, params, saved["model"])  # EMA and optimiser state are positional
        for o, s in zip(opts, saved["opts"], strict=True):
            o.load_state_dict(s)
        from casmi.training import device_lrs

        device_lrs(opts)
        ema.load_state_dict(saved["ema"])
        step, best = saved["step"], saved["best"]
    print(f"model {sum(p.numel() for p in params) / 1e6:.1f}M parameters, step {step}", flush=True)
    stream = Batches(ROOT / recipe.pack, ROOT / recipe.graphs, config, ROOT / recipe.synth, recipe.np_share, recipe.seed,
                     start=step, holdout=ROOT / recipe.holdout)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=recipe.workers, pin_memory=True,
                                         prefetch_factor=4, persistent_workers=False, multiprocessing_context="forkserver")
    loss_fn = compile_fn(batch_loss, variants=8)  # over the recipe's buckets, at Dynamo's default limit
    reads = Reads(recipe, config)
    board = SummaryWriter(out / "tb")
    deadline = start + 60 * minutes
    log: dict[str, list] = {"loss": [], "stats": []}
    t_log, waited = time.monotonic(), 0.0
    stop = min(recipe.steps, until) if until else recipe.steps

    def read_and_keep() -> None:
        nonlocal best
        with ema.applied():
            model.eval()
            r = reads(model, device)
            model.train()
        for cell, vals in r.items():
            for k, v in vals.items():
                if k != "n":
                    board.add_scalar(f"read/{cell}/{k}", v, step)
        z = r["holdout_z_np"]["nelbo"] * r["holdout_z_np"]["n"] + r["holdout_z_other"]["nelbo"] * r["holdout_z_other"]["n"]
        z /= max(1, r["holdout_z_np"]["n"] + r["holdout_z_other"]["n"])
        board.add_scalar("read/holdout_z/nelbo", z, step)
        with (out / "reads.jsonl").open("a") as f:
            f.write(json.dumps({"step": step, "holdout_z_nelbo": z, "cells": r}) + "\n")
        print(f"read at {step}: holdout z nelbo {z:.2f}; " + ", ".join(f"{k} {v['nelbo']:.2f}/{v['evidence']:.2f}" for k, v in r.items()), flush=True)
        if z < best:
            best = z
            with ema.applied():
                save_atomic({"model": model.state_dict(), "config": asdict(config), "recipe": asdict(recipe), "step": step,
                             "holdout_z_nelbo": z, "holdout_sha256": held}, out / "best.pt")

    def save() -> None:
        save_atomic({"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "ema": ema.state_dict(),
                     "config": asdict(config), "recipe": asdict(recipe), "step": step, "best": best,
                     "holdout_sha256": held}, last)
        (out / "status.json").write_text(json.dumps({"step": step, "best": best, "done": step >= recipe.steps,
                                                     "seconds": time.monotonic() - start}) + "\n")

    if step == 0:
        read_and_keep()
    model.train()
    it = iter(loader)
    while step < stop and time.monotonic() < deadline:
        t0 = time.monotonic()
        batch = next(it)
        waited += time.monotonic() - t0
        b = BUCKETS[int(batch["bucket"])]
        g, ev, ok = tensors(batch, device)
        u = levels(g.element.shape[0], device=device)
        set_lr_scale(opts, lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, stats = loss_fn(model, g, ev, ok, u, b.queries, b.evidence)
        loss.backward()
        for o in opts:
            o.step()
        for o in opts:
            o.zero_grad(set_to_none=False)
        ema.update()
        step += 1
        log["loss"].append(loss.detach())
        log["stats"].append(stats.detach())
        if step % recipe.log_every == 0:
            s = torch.stack(log["stats"]).mean(0).cpu().numpy()
            dt = time.monotonic() - t_log
            board.add_scalar("train/loss", float(torch.stack(log["loss"]).mean()) * LOSS_SCALE, step)
            for gi, name in enumerate(GROUPS):
                board.add_scalar(f"train/nelbo_{name}", float(s[gi, 0]), step)
                board.add_scalar(f"train/nelbo_per_variable_{name}", float(s[gi, 1]), step)
            board.add_scalar("train/steps_per_s", recipe.log_every / dt, step)
            board.add_scalar("train/loader_wait_share", waited / dt, step)
            board.add_scalar("train/lr", lr_at(step, recipe.steps, recipe.warmup, recipe), step)
            print(f"step {step}: nelbo q/s/f {s[0, 0]:.1f}/{s[1, 0]:.1f}/{s[2, 0]:.1f}, {recipe.log_every / dt:.2f} steps/s, "
                  f"wait {waited / dt:.2f}", flush=True)
            log = {"loss": [], "stats": []}
            t_log, waited = time.monotonic(), 0.0
        if step % recipe.eval_every == 0 or step == recipe.steps:
            read_and_keep()
    save()
    board.flush()
    print(json.dumps({"step": step, "best": best, "seconds": time.monotonic() - start,
                      "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}), flush=True)


if __name__ == "__main__":
    main()
