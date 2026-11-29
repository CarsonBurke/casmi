"""Fit SpecReader B (fragment-free deep cross-encoder) on V4, to plateau.

  prior   four cross-fitted structure-only priors b_k(m), each trained off family fold k, scoring fold k's pools
  fit     masked-ion pretraining (truth-conditioned), then listwise same-formula fitting of f(x, m) inside
          softmax(f + b) with negatives mined from the reader's own posterior; plateau-selected EMA weights
  score   held panels: f on every same-formula row and unit, plus the averaged prior as a diagnostic

Throughput receipts (GPU-busy %, ms/step, epochs) are written with every phase.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.specworld import specreader as sr
from casmi.specworld.specreader_batch import MOL_BUCKETS, Graphs, Pools, Units, deployment_view, pretrain_view
from casmi.specworld.specreader_data import PEAKS, validation_owners
from casmi.specworld.training import FitThroughput, training_device

ROOT = Path("data/tmp/specreader_cross_20261128")
POOL = 192


# --------------------------------------------------------------------------------------------- data

class V4:
    def __init__(self, root: Path, device, *, decoys: bool):
        self.units = Units(root / "units/v4", device, decoys=decoys)
        self.graphs = Graphs(root / "pack", device)
        owners = pl.read_parquet(root / "pack/owners.parquet")
        self.n = len(owners)
        self.fold = owners["fold"].to_numpy().astype(np.int64)
        self.formula = owners["formula"].to_numpy() if "formula" in owners.columns else np.zeros(self.n, str)
        self.val = validation_owners(owners["family"].to_list())
        cache = _pool_cache(root, self.val)
        self.pool_id = cache.stem  # priors are per pool entry: they are valid only for the pools they scored
        if cache.exists():  # the joins below are pure functions of their inputs: reuse them across launches
            z = np.load(cache)
            off, pack, source, sim = z["off"], z["pack"], z["source"], z["sim"]
            self.exposure = json.loads(str(z["exposure"]))
        else:
            off, pack, source, sim, self.exposure = _build_pools(root, owners, self.val, self.n)
            np.savez(cache.with_suffix(".tmp.npz"), off=off, pack=pack, source=source, sim=sim,
                     exposure=json.dumps(self.exposure))
            cache.with_suffix(".tmp.npz").rename(cache)  # atomic: an interrupted write never looks complete
        counts = np.diff(off)
        truth = np.load(root / "pack/truth_pack.npy")
        self.pools = Pools(off, pack, source, truth, device, POOL, hint=sim)
        self.counts = counts
        tokens = self.graphs.tokens
        own_tok = tokens[truth]
        pool_max = np.zeros(self.n, np.int64)
        np.maximum.at(pool_max, np.repeat(np.arange(self.n), counts), tokens[pack])
        need = np.maximum(own_tok, pool_max)
        self.bucket = np.searchsorted(np.asarray(MOL_BUCKETS), need)  # == len(MOL_BUCKETS) -> too large
        self.truth_bucket = np.searchsorted(np.asarray(MOL_BUCKETS), own_tok)
        self._units(root, device)

    def _units(self, root: Path, device):
        # units with no peak carry no spectrum: a reader trained on them learns a pure structure function
        item = self.units.item
        spectral = np.flatnonzero(np.load(root / "units/v4/n_peaks.npy") > 0)
        order = spectral[np.argsort(item[spectral], kind="stable")]
        self.unit_order = torch.from_numpy(order).to(device)
        ucount = np.bincount(item[spectral], minlength=self.n)
        self.unit_off = torch.from_numpy(np.r_[0, np.cumsum(ucount)]).to(device)
        self.has_unit = ucount > 0
        self.usable = self.has_unit & (self.bucket < len(MOL_BUCKETS))
        self.ranked = self.usable & (self.counts > 0)
        self.empty_units = int(self.units.n - len(spectral))
        self.device = device

    def pick_units(self, owners: torch.Tensor, gen=None) -> torch.Tensor:
        lo, hi = self.unit_off[owners], self.unit_off[owners + 1]
        r = torch.rand(owners.shape, device=owners.device, generator=gen)
        return self.unit_order[(lo + (r * (hi - lo)).long()).clamp_max(hi - 1)]

    def report(self):
        return {"owners": self.n, "val_owners": int(self.val.sum()), "usable": int(self.usable.sum()),
                "too_large": int((self.bucket >= len(MOL_BUCKETS)).sum()),
                "pool_entries": int(self.counts.sum()), "median_pool": float(np.median(self.counts)),
                "no_rival": int((self.counts == 0).sum()), "empty_units": self.empty_units,
                "exposure": self.exposure,
                "source_entries": np.bincount(self.pools.source.cpu().numpy(), minlength=7).tolist(),
                "bucket_owners": np.bincount(self.bucket, minlength=len(MOL_BUCKETS) + 1).tolist()}


POOL_CACHE_VERSION = 5  # bump when the pool layout changes


def _pool_cache(root: Path, val: np.ndarray) -> Path:
    h = hashlib.blake2b(digest_size=8)
    for name in ("pools.parquet", "owners.parquet", "truth_pack.npy"):
        st = (root / "pack" / name).stat()
        h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
    h.update(json.dumps({"pool": POOL, "v": POOL_CACHE_VERSION}).encode())
    h.update(np.packbits(val).tobytes())
    return root / "pack" / f"pools-{h.hexdigest()}.npz"


def _build_pools(root: Path, owners: pl.DataFrame, val: np.ndarray, n: int):
    """Per-owner pools in CSR from prep's `remine` stage (near-first, exposure rule applied there)."""
    cand = pl.read_parquet(root / "pack/pools.parquet", columns=["owner", "pack", "source", "sim"]).sort(
        "owner", "source", "pack")
    counts = np.bincount(cand["owner"].to_numpy(), minlength=n)
    if counts.max() > POOL:
        raise ValueError(f"a pool holds {counts.max()} entries, over the width {POOL}")
    exposure = json.loads((root / "pack/pools.json").read_text())["exposure"]
    return (np.r_[0, np.cumsum(counts)].astype(np.int64), cand["pack"].to_numpy(), cand["source"].to_numpy(),
            cand["sim"].to_numpy(), exposure)


def schedule(owners: np.ndarray, bucket: np.ndarray, sizes: dict[int, int], rng: np.random.Generator):
    """One pass: every owner once, in full fixed-size batches per bucket (short tails wrap), shuffled."""
    batches = []
    for b, size in sizes.items():
        mine = owners[bucket[owners] == b]
        if not len(mine):
            continue
        mine = rng.permutation(mine)
        pad = (-len(mine)) % size
        mine = np.r_[mine, rng.choice(mine, pad)]
        batches += [(b, chunk) for chunk in mine.reshape(-1, size)]
    rng.shuffle(batches)
    return batches


def batch_sizes(tokens: int, k: int, spec_tokens: int) -> dict[int, int]:
    return {b: max(1, tokens // (k * (spec_tokens + length))) for b, length in enumerate(MOL_BUCKETS)}


# --------------------------------------------------------------------------------------------- optimisation

class Trainer:
    def __init__(self, model, lr, warmup, wd=.01, ema=.999):
        self.model = model
        decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "bias" not in n.split(".")[-1]]
        rest = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "bias" not in n.split(".")[-1])]
        self.opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": rest, "weight_decay": 0.}],
                                     lr=torch.tensor(lr, device="cuda"), betas=(.9, .95), fused=True)
        self.lr, self.warmup, self.steps = lr, warmup, 0
        self.params = [p for p in model.parameters()]
        self.ema = [p.detach().clone() for p in self.params]
        self.decay = ema

    def step(self, loss):
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0, foreach=True)
        self.steps += 1
        for g in self.opt.param_groups:
            g["lr"].fill_(self.lr * min(1., self.steps / self.warmup))
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(self.ema, [p.detach() for p in self.params], 1 - self.decay)

    def swap_ema(self):
        with torch.no_grad():
            for p, e in zip(self.params, self.ema, strict=True):
                t = p.detach().clone()
                p.copy_(e)
                e.copy_(t)

    def state(self) -> dict:
        return {"model": self.model.state_dict(), "ema": [e.clone() for e in self.ema], "opt": self.opt.state_dict(),
                "steps": self.steps}

    def load(self, state: dict):
        self.model.load_state_dict(state["model"])
        with torch.no_grad():
            torch._foreach_copy_(self.ema, state["ema"])
        self.opt.load_state_dict(state["opt"])
        self.steps = state["steps"]

    def ema_state(self):
        self.swap_ema()
        state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.swap_ema()
        return state


class Plateau:
    """Stop after `patience` evaluations without improving the best by `delta` (higher is better)."""

    def __init__(self, delta, patience):
        self.best, self.best_epoch, self.delta, self.patience, self.history = -math.inf, -1, delta, patience, []

    def update(self, epoch, value):
        self.history.append(value)
        if value > self.best + self.delta:
            self.best, self.best_epoch = value, epoch
            return True
        return False

    @property
    def done(self):
        return len(self.history) - 1 - self.best_epoch >= self.patience


def timed_epoch(throughput, batches, run):
    """Run one pass; record a synchronized warm interval after the first 20 updates."""
    start_ev, end_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    warm = min(20, len(batches) // 4)
    t0 = time.perf_counter()
    stats = []
    for i, (b, owners) in enumerate(batches):
        if i == warm:
            torch.cuda.synchronize()
            w0 = time.perf_counter()
            start_ev.record()
        stats.append(run(b, owners))
    end_ev.record()
    torch.cuda.synchronize()
    if len(batches) > warm:
        throughput.record_interval(w0, start_ev, end_ev, len(batches) - warm)
    wall = time.perf_counter() - t0
    vals = torch.stack(stats).float().mean(0).tolist() if stats else []
    return wall, vals, (1000 * (time.perf_counter() - w0) / max(1, len(batches) - warm))


# --------------------------------------------------------------------------------------------- priors

def prior_inputs(data: V4, owners: torch.Tensor, k: int, gen):
    """Truth plus k-1 uniform pool entries, with the Horvitz-Thompson offset log(n / (k-1)) on each draw from a
    pool of n > k-1 so the sampled normaliser estimates the whole pool."""
    e, live = data.pools.entries(owners)
    r = torch.rand(e.shape, device=e.device, generator=gen).masked_fill(~live, -1)
    top = r.topk(k - 1, 1)
    chosen = torch.where(top.values >= 0, torch.gather(e, 1, top.indices), -1)
    n = live.sum(1, keepdim=True).float()
    offset = torch.where(chosen >= 0, (n / (k - 1)).clamp_min(1).log(), 0.)
    packs = torch.cat([data.pools.truth[owners][:, None],
                       torch.where(chosen >= 0, data.pools.pack[chosen.clamp_min(0)], -1)], 1)
    return packs, packs >= 0, torch.cat([torch.zeros_like(offset[:, :1]), offset], 1)


def _fit_prior_fold(args, data: V4, cfg, out: Path, fold: int, k: int, sizes) -> tuple[torch.nn.Module, dict]:
    """Train PriorNet b_fold on off-fold training owners to a plateau on off-fold validation owners."""
    device = data.device
    torch.manual_seed(fold)
    model = sr.PriorNet(cfg).to(device)
    trainer = Trainer(model, 3e-4, 300)
    train = np.flatnonzero(data.ranked & ~data.val & (data.fold != fold))
    # plateau probe: validation families outside fold k (never trained on, and never scored by b_k)
    probe = np.flatnonzero(data.ranked & data.val & (data.fold != fold))

    def objective(packs, valid, offset, length):
        m = data.graphs.gather(packs.view(-1), length)
        s = model(m).view(packs.shape)
        return sr.listwise_loss(s, torch.zeros_like(s), valid, offset).mean()

    def run(b, owners_np):
        owners = torch.from_numpy(owners_np).to(device)
        packs, valid, offset = prior_inputs(data, owners, k, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = step_fn(packs, valid, offset, MOL_BUCKETS[b])
        trainer.step(loss)
        return loss.detach()[None]

    step_fn = torch.compile(objective, dynamic=False, fullgraph=True)
    scorer = torch.compile(model, dynamic=False, fullgraph=True)
    gen = torch.Generator(device).manual_seed(fold)
    plateau = Plateau(.002, 2)
    rng = np.random.default_rng(fold)
    fold_rep = {"epochs": []}
    with FitThroughput() as tp:
        for epoch in range(args.max_epochs):
            batches = schedule(train, data.bucket, sizes, rng)
            wall, (loss,), ms = timed_epoch(tp, batches, run)
            trainer.swap_ema()
            mrr = pool_mrr(data, probe, lambda m, n: scorer(m).view(n, -1), k, sizes)
            trainer.swap_ema()
            improved = plateau.update(epoch, mrr)
            if improved:
                torch.save(trainer.ema_state(), out / f"fold{fold}.pt")
            fold_rep["epochs"].append({"epoch": epoch, "loss": loss, "probe_mrr": mrr, "wall_s": wall,
                                       "warm_ms_per_step": ms, "steps": len(batches)})
            print(json.dumps({"fold": fold, **fold_rep["epochs"][-1]}), flush=True)
            if plateau.done:
                break
        fold_rep["throughput"] = tp.report(len(train) * (epoch + 1), len(train), unit="owner")
    fold_rep.update(best_epoch=plateau.best_epoch, best_probe_mrr=plateau.best, train_owners=len(train))
    return model, fold_rep


def fit_prior(args):
    if not json.loads((args.data / "pack/pools.json").read_text())["fold_rule"]:
        raise ValueError("priors need pools mined with the fold rule (prep remine --fold-rule)")
    device = training_device()
    data = V4(args.data, device, decoys=False)
    cfg = sr.ReaderConfig()
    out = args.out / "prior"
    out.mkdir(parents=True, exist_ok=True)
    k = 16
    sizes = batch_sizes(args.tokens, k, 1)
    report = {"data": data.report(), "folds": {}}
    for fold in range(4):
        model, report["folds"][fold] = _fit_prior_fold(args, data, cfg, out, fold, k, sizes)
        # score fold `fold`'s truths and pools with its off-fold prior
        model.load_state_dict(torch.load(out / f"fold{fold}.pt"))
        own = np.flatnonzero(data.fold == fold)
        score_priors(data, model, own, sizes)
    torch.save({"entry": data.pools.prior.cpu(), "truth": data.pools.truth_prior.cpu(), "pools": data.pool_id},
               out / "priors.pt")
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))


@torch.no_grad()
def score_priors(data: V4, model, owners: np.ndarray, sizes):
    """Fill b(m) for each owner's truth and pool entries, deduplicating graphs per bucket."""
    fn = torch.compile(model, dynamic=False, fullgraph=True)
    model.eval()
    p = data.pools
    off = p.off.cpu().numpy()
    for b, length in enumerate(MOL_BUCKETS):
        mine = owners[data.bucket[owners] == b]
        if not len(mine):
            continue
        ent = np.concatenate([np.arange(off[o], off[o + 1]) for o in mine]) if len(mine) else np.zeros(0, int)
        packs = np.unique(np.r_[p.truth.cpu().numpy()[mine], p.pack.cpu().numpy()[ent]])
        scores = torch.empty(len(packs), device=data.device)
        step = sizes[b] * 16
        for i in range(0, len(packs), step):
            chunk = torch.full((step,), -1, dtype=torch.long, device=data.device)
            part = torch.from_numpy(packs[i:i + step]).to(data.device)
            chunk[:len(part)] = part
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores[i:i + len(part)] = fn(data.graphs.gather(chunk, length))[:len(part)].float()
        lookup = dict(zip(packs.tolist(), range(len(packs)), strict=True))
        ent_t = torch.from_numpy(ent).to(data.device)
        p.prior[ent_t] = scores[torch.tensor([lookup[x] for x in p.pack.cpu().numpy()[ent]], device=data.device,
                                             dtype=torch.long)] if len(ent) else p.prior[ent_t]
        mine_t = torch.from_numpy(mine).to(data.device)
        p.truth_prior[mine_t] = scores[torch.tensor([lookup[x] for x in p.truth.cpu().numpy()[mine]],
                                                    device=data.device, dtype=torch.long)]
    model.train()


@torch.no_grad()
def pool_scores(data: V4, owners: np.ndarray, score_fn, k: int, sizes, units: torch.Tensor | None = None):
    """Scores of each owner's truth (column 0) and full capped pool, -inf on empty lanes, chunked by k candidates.

    `score_fn(m, n)` scores structure alone; with `units` (one unit id per owner) it is `score_fn(m, n, u)`.
    Yields (owner ids, scores (n, 1 + POOL)) per batch."""
    p = data.pools
    for b, length in enumerate(MOL_BUCKETS):
        mine = owners[data.bucket[owners] == b]
        size = sizes[b]
        for i in range(0, len(mine), size):
            chunk = mine[i:i + size]
            owners_t = torch.from_numpy(np.r_[chunk, np.full(size - len(chunk), chunk[0])]).to(data.device)
            e, live = p.entries(owners_t)
            cols = torch.cat([p.truth[owners_t][:, None], torch.where(live, p.pack[e], -1)], 1)
            width = 1 + int(live.sum(1).max())  # one sync per batch; skip all-empty chunks
            s = torch.full(cols.shape, -math.inf, device=data.device)
            for j in range(0, width, k):
                packs = cols[:, j:j + k]
                if packs.shape[1] < k:
                    packs = torch.cat([packs, packs.new_full((size, k - packs.shape[1]), -1)], 1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    m = data.graphs.gather(packs.reshape(-1), length)
                    out = score_fn(m, size) if units is None else score_fn(m, size, units[owners_t])
                s[:, j:j + k] = out.float().masked_fill(packs < 0, -math.inf)[:, :min(k, s.shape[1] - j)]
            yield chunk, s[:len(chunk)]


def reciprocal_rank(s: torch.Tensor) -> torch.Tensor:
    """Truth in column 0; ties count one half."""
    return 1. / (1 + (s[:, 1:] > s[:, :1]).sum(1) + .5 * (s[:, 1:] == s[:, :1]).sum(1)).float()


def row_spearman(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Spearman per row over the finite lanes (shared by a and b); NaN for rows with fewer than 3."""
    live = a.isfinite() & b.isfinite()
    n = live.sum(1, keepdim=True).float()

    def ranks(x):
        x = x.masked_fill(~live, math.inf)
        r = x.argsort(1).argsort(1).float()
        return torch.where(live, r, 0.)

    ra, rb = ranks(a), ranks(b)
    ma, mb = ra.sum(1, keepdim=True) / n, rb.sum(1, keepdim=True) / n
    da, db = torch.where(live, ra - ma, 0.), torch.where(live, rb - mb, 0.)
    rho = (da * db).sum(1) / ((da.square().sum(1) * db.square().sum(1)).sqrt() + 1e-12)
    return torch.where(n.squeeze(1) >= 3, rho, math.nan)


def pool_mrr(data: V4, owners: np.ndarray, score_fn, k: int, sizes) -> float:
    return float(torch.cat([reciprocal_rank(s).cpu() for _, s in pool_scores(data, owners, score_fn, k, sizes)]).mean())


def wrong_units(data: V4, owners: np.ndarray, formula: np.ndarray, rng) -> np.ndarray:
    """For each owner, the first spectral unit of another owner in the set, of the same formula when one exists."""
    first = data.unit_order.cpu().numpy()[data.unit_off.cpu().numpy()[owners]]
    donor = np.empty(len(owners), np.int64)
    by_formula: dict[str, list[int]] = {}
    for i, f in enumerate(formula[owners]):
        by_formula.setdefault(f, []).append(i)
    pool = rng.permutation(len(owners))
    for group in by_formula.values():
        if len(group) > 1:
            donor[group] = np.roll(group, 1)
        else:
            j = pool[0] if pool[0] != group[0] else pool[1]
            pool = np.roll(pool, 1)
            donor[group[0]] = j
    return first[donor]


# --------------------------------------------------------------------------------------------- reader

def fit_reader(args):
    device = training_device()
    data = V4(args.data, device, decoys=True)
    if args.prior and not args.profile and args.phase != "pretrain":
        if not json.loads((args.data / "pack/pools.json").read_text())["fold_rule"]:
            raise ValueError("priors need pools mined with the fold rule (prep remine --fold-rule)")
        priors = torch.load(args.out / "prior/priors.pt")
        if priors.get("pools") != data.pool_id:
            raise ValueError(f"prior/priors.pt scored pools {priors.get('pools')}, not the current {data.pool_id}")
        data.pools.prior.copy_(priors["entry"].to(device))
        data.pools.truth_prior.copy_(priors["truth"].to(device))
    cfg = sr.ReaderConfig(joint_layers=args.joint_layers)
    model = sr.SpecReader(cfg).to(device)
    out = args.out / "fit"
    out.mkdir(parents=True, exist_ok=True)
    train = np.flatnonzero(data.ranked & ~data.val)
    val = np.flatnonzero(data.ranked & data.val)
    pre_train = np.flatnonzero(data.has_unit & (data.truth_bucket < len(MOL_BUCKETS)) & ~data.val)
    pre_val = np.flatnonzero(data.has_unit & (data.truth_bucket < len(MOL_BUCKETS)) & data.val)
    report = {"config": asdict(cfg), "data": data.report(), "train_owners": len(train), "val_owners": len(val),
              "parameters": sum(p.numel() for p in model.parameters()), "prior": args.prior, "k": args.k,
              "phases": {}}
    print(json.dumps(report, default=float), flush=True)
    gen = torch.Generator(device).manual_seed(11)
    rng = np.random.default_rng(11)

    # ---- phase 1: truth-conditioned masked-ion pretraining
    if args.phase == "rank":
        model.load_state_dict(torch.load(out / "pretrain.pt"))
    if args.phase != "rank" and args.pretrain_epochs:
        trainer = Trainer(model, args.lr, 500)
        sizes = batch_sizes(args.tokens, 1, 1 + PEAKS + 32)

        def pre_objective(units, packs, length):
            u = data.units.gather(units)
            view, masked, target = pretrain_view(u, None)
            m = data.graphs.gather(packs, length)
            _, peaks = model(view, m, 1, masked)
            return pretrain_loss(peaks, masked, target)

        def pre_run(b, owners_np):
            owners = torch.from_numpy(owners_np).to(device)
            units = data.pick_units(owners, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, parts = pre_fn(units, data.pools.truth[owners], MOL_BUCKETS[b])
            trainer.step(loss)
            return parts.detach()

        @torch.no_grad()
        def pre_validate():
            """Fixed masks per evaluation (seeded), without disturbing the training RNG stream."""
            state = torch.cuda.get_rng_state()
            torch.cuda.manual_seed(123)
            vals = []
            for b, owners_np in schedule(pre_val, data.truth_bucket, sizes, np.random.default_rng(5)):
                owners = torch.from_numpy(owners_np).to(device)
                units = data.unit_order[data.unit_off[owners]]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, parts = pre_fn(units, data.pools.truth[owners], MOL_BUCKETS[b])
                vals.append(parts.float())
            torch.cuda.set_rng_state(state)
            return torch.stack(vals).mean(0).tolist()

        pre_fn = torch.compile(pre_objective, dynamic=False, fullgraph=True)
        if args.profile:
            report["phases"]["pretrain"] = profile_phase(pre_run, pre_train, data.truth_bucket, sizes, rng, PEAKS + 33)
            print(json.dumps(report["phases"]["pretrain"]), flush=True)
        plateau = Plateau(.003, 2)
        phase = {"epochs": []}
        budget, spent = 60 * args.pretrain_minutes, 0.
        with FitThroughput() as tp:
            epoch = -1
            for epoch in range(0 if args.profile else args.pretrain_epochs):
                batches = schedule(pre_train, data.truth_bucket, sizes, rng)
                wall, parts, ms = timed_epoch(tp, batches, pre_run)
                spent += wall
                trainer.swap_ema()
                v = pre_validate()
                trainer.swap_ema()
                improved = plateau.update(epoch, -(v[0] + v[1]))
                if improved:
                    torch.save(trainer.ema_state(), out / "pretrain.pt")
                phase["epochs"].append({"epoch": epoch, "train_bce": parts[0], "train_mse": parts[1],
                                        "val_bce": v[0], "val_mse": v[1], "val_auc_proxy": v[2], "wall_s": wall,
                                        "warm_ms_per_step": ms, "steps": len(batches)})
                print(json.dumps({"phase": "pretrain", **phase["epochs"][-1]}), flush=True)
                # a wall budget, not a plateau: stop before the epoch that would overrun it
                if plateau.done or spent + wall > budget:
                    break
            phase["throughput"] = tp.report(len(pre_train) * (epoch + 1), len(pre_train), unit="owner",
                                            completed_v4_epoch=True)
        if not args.profile:
            phase.update(best_epoch=plateau.best_epoch, plateaued=plateau.done, budget_s=budget)
            report["phases"]["pretrain"] = phase
            (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
            model.load_state_dict(torch.load(out / "pretrain.pt"))
        del trainer
    if args.phase == "pretrain":
        return

    # ---- phase 2: listwise same-formula ranking of f inside softmax(f + a*b + offset)
    if args.phase == "rank" and (out / "report.json").exists():  # keep the pretraining record of an earlier stage
        earlier = json.loads((out / "report.json").read_text())["phases"]
        report["phases"].update({key: v for key, v in earlier.items() if key != "rank"})
    k = args.k
    trainer = Trainer(model, args.lr_rank, 500)
    sizes = batch_sizes(args.tokens, k, 1 + PEAKS)
    train = np.flatnonzero(data.ranked & ~data.val)
    val = np.flatnonzero(data.ranked & data.val)

    def rank_objective(units, packs, valid, prior, offset, length):
        u = data.units.gather(units)
        if args.query_mix:
            u = deployment_view(u, SINGLE, BLANK)
        m = data.graphs.gather(packs.reshape(-1), length)
        f, _ = model(u, m, packs.shape[1])
        z = f.float() + model.prior_scale * prior
        loss = sr.listwise_loss(z, torch.zeros_like(z), valid, offset)
        return loss.mean(), f, z

    def screen_objective(units, packs, length):
        """f of drawn pool entries under the current weights, without gradients (the hardness screen)."""
        u = data.units.gather(units)
        if args.query_mix:
            u = deployment_view(u, SINGLE, BLANK)
        f, _ = model(u, data.graphs.gather(packs.reshape(-1), length), packs.shape[1])
        return f

    def rank_run(b, owners_np):
        """Online hardest-k: draw SCREEN pool entries (near-first while unseen, then by remembered score), score
        them under the current model, remember every score, and train listwise on the truth against the hardest
        k - 1. The softmax is a hard-negative one by design (no sampling offsets): it spends the step on the near
        tail that held slates are made of, which a priority sample of a mostly far pool rarely reaches."""
        owners = torch.from_numpy(owners_np).to(device, non_blocking=True)
        units = data.pick_units(owners, gen)
        drawn, _ = data.pools.mine(owners, SCREEN, gen)
        live_d = drawn >= 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            fs = screen_fn(units, torch.where(live_d, data.pools.pack[drawn.clamp_min(0)], -1), MOL_BUCKETS[b])
        zs = fs.float() + model.prior_scale.detach() * data.pools.prior[drawn.clamp_min(0)]
        data.pools.remember(drawn, zs)
        hard = zs.masked_fill(~live_d, -math.inf).topk(k - 1, dim=1).indices
        chosen = torch.gather(drawn, 1, hard)
        packs = torch.cat([data.pools.truth[owners][:, None],
                           torch.where(chosen >= 0, data.pools.pack[chosen.clamp_min(0)], -1)], 1)
        valid = packs >= 0
        prior = torch.cat([data.pools.truth_prior[owners][:, None], data.pools.prior[chosen.clamp_min(0)]], 1)
        offset = torch.zeros_like(prior)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, f, z = rank_fn(units, packs, valid, prior, offset, MOL_BUCKETS[b])
        trainer.step(loss)
        with torch.no_grad():
            z = z.detach()
            live = chosen >= 0
            top1 = z[:, 0] >= z[:, 1:].masked_fill(~live, -1e9).max(1).values
        return torch.stack([loss.detach().float(), top1.float().mean(), live.float().sum(1).mean(),
                            model.prior_scale.detach().float()])

    first_unit = data.unit_order[data.unit_off[:-1].clamp_max(len(data.unit_order) - 1)]  # owners with units only
    swapped = torch.zeros_like(first_unit)
    swapped[torch.from_numpy(val).to(device)] = torch.from_numpy(
        wrong_units(data, val, data.formula, np.random.default_rng(3))).to(device)

    rank_fn = torch.compile(rank_objective, dynamic=False, fullgraph=True)
    screen_fn = torch.compile(screen_objective, dynamic=False, fullgraph=True)
    reader = torch.compile(lambda u, m: model(u, m, k)[0], dynamic=False, fullgraph=True)

    def score_f(m, n, units_t):
        return reader(data.units.gather(units_t), m)

    def score_single(m, n, units_t):
        """One acquisition, as half the W1 queries are. pool_scores calls this once per k-chunk of the same
        owners, so the generator restarts each call: every chunk of an owner sees the same acquisition."""
        g = torch.Generator(device).manual_seed(123)
        return reader(deployment_view(data.units.gather(units_t), 1., 0., g), m)

    @torch.no_grad()
    def val_single():
        rr = [reciprocal_rank(sc).cpu() for _, sc in pool_scores(data, val, score_single, k, sizes, units=first_unit)]
        return float(torch.cat(rr).mean())

    if args.profile:
        report["phases"]["rank"] = profile_phase(rank_run, train, data.bucket, sizes, rng, PEAKS + 1, k)
        (out / "profile.json").write_text(json.dumps(report, indent=1, default=float))
        print(json.dumps(report["phases"]["rank"]), flush=True)
        return
    w1 = HeldPanel(args.data, "w1", device, args.tokens)
    w1_read = reader_fn(model)
    selector = Plateau(.003, 2)
    best = {"epoch": -1, "mrr": -math.inf}
    phase = {"epochs": [], "rho_cap": RHO_CAP}
    # the rank phase resumes exactly from its last completed epoch: weights, EMA, optimiser, mining memory, RNGs
    resume = out / "rank-state.pt"
    start = 0
    if resume.exists():
        st = torch.load(resume, weights_only=False)
        trainer.load(st["trainer"])
        data.pools.memory.copy_(st["memory"])
        gen.set_state(st["gen"])
        rng.bit_generator.state = st["rng"]
        selector.best, selector.best_epoch, selector.history = st["selector"]
        best, phase, start = st["best"], st["phase"], st["epoch"] + 1
        print(json.dumps({"resumed_after_epoch": st["epoch"]}), flush=True)
    with FitThroughput() as tp:
        epoch = start - 1
        for epoch in range(start, args.rank_epochs):
            batches = schedule(train, data.bucket, sizes, rng)
            wall, (loss, top1, negs, scale), ms = timed_epoch(tp, batches, rank_run)
            trainer.swap_ema()
            v = val_guard(data, val, score_f, k, sizes, first_unit, swapped) | {"mrr_single": val_single()}
            held = w1_monitor(w1, w1_read, args.data)  # read each epoch at the lead's request; never selects
            trainer.swap_ema()
            if selector.update(epoch, v["mrr"]):
                torch.save(trainer.ema_state(), out / "reader-unconstrained.pt")  # diagnosis only, never read held
            # selection honours the declared guard: best right MRR among epochs whose val rho is under the cap
            if v["median_rho"] <= RHO_CAP and v["mrr"] > best["mrr"]:
                best = {"epoch": epoch, "mrr": v["mrr"]}
                torch.save(trainer.ema_state(), out / "reader.pt")
            phase["epochs"].append({"epoch": epoch, "loss": loss, "train_top1_vs_mined": top1,
                                    "mean_negatives": negs, "prior_scale": scale, **{f"val_{a}": b for a, b in v.items()},
                                    **held, "wall_s": wall, "warm_ms_per_step": ms, "steps": len(batches)})
            print(json.dumps({"phase": "rank", **phase["epochs"][-1]}), flush=True)
            (out / "report.json").write_text(json.dumps(report | {"rank_progress": phase}, indent=1, default=float))
            torch.save({"trainer": trainer.state(), "memory": data.pools.memory, "gen": gen.get_state(),
                        "rng": rng.bit_generator.state, "epoch": epoch, "best": best, "phase": phase,
                        "selector": (selector.best, selector.best_epoch, selector.history)}, resume)
            if selector.done:
                break
        phase["throughput"] = tp.report(len(train) * (epoch + 1 - start), len(train), unit="owner",
                                        completed_v4_epoch=True)
    phase.update(plateau_epoch=selector.best_epoch, selected=best)
    report["phases"]["rank"] = phase
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    if best["epoch"] < 0:
        raise RuntimeError("no epoch met the validation SwapGuard rho cap; nothing selected")


RHO_CAP = .12
# deployment mix of training queries (see deployment_view): V4 7% single-acquisition / 10% CE-missing becomes
# about 50% / 37%, between W1 (51% / 26%) and NP500 (CE missing 41%)
SINGLE, BLANK = .46, .3
SCREEN = 24  # pool entries scored per owner and step for the online hardest-k (k - 1 of them are trained on)


@torch.no_grad()
def val_guard(data: V4, val: np.ndarray, score_f, k: int, sizes, right_units, wrong_units_) -> dict:
    """f-only pool MRR on validation owners, and SwapGuard on the same pools: truth MRR under another owner's
    spectrum (same formula where possible) and the median within-owner Spearman of right- vs wrong-spectrum f."""
    right = pool_scores(data, val, score_f, k, sizes, units=right_units)
    wrong = pool_scores(data, val, score_f, k, sizes, units=wrong_units_)
    rr, prr, rho = [], [], []
    for (o1, a), (o2, b) in zip(right, wrong, strict=True):
        if not np.array_equal(o1, o2):
            raise AssertionError
        rr.append(reciprocal_rank(a).cpu())
        prr.append(reciprocal_rank(b).cpu())
        rho.append(row_spearman(a, b).cpu())
    rho = torch.cat(rho)
    return {"mrr": float(torch.cat(rr).mean()), "perm_mrr": float(torch.cat(prr).mean()),
            "median_rho": float(rho[rho.isfinite()].median()), "rho_owners": int(rho.isfinite().sum())}


TRACE = False


def profile_phase(run, owners, bucket, sizes, rng, spec_tokens, k=1, steps=40, warm=12):
    """Warm ms/step per bucket on real batches, and the epoch it implies (engineering, not evidence)."""
    batches = schedule(owners, bucket, sizes, rng)
    counts = np.bincount([b for b, _ in batches], minlength=len(MOL_BUCKETS))
    out = {"batch_sizes": sizes, "batches_per_epoch": counts.tolist(), "buckets": {}}
    projected = 0.
    with FitThroughput() as tp:
        for b in range(len(MOL_BUCKETS)):
            mine = [x for x in batches if x[0] == b][:steps]
            if not mine:
                continue
            t0 = time.perf_counter()
            for x in mine[:warm]:
                run(*x)
            torch.cuda.synchronize()
            compile_s = time.perf_counter() - t0
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            w0 = time.perf_counter()
            e0.record()
            for x in mine[warm:]:
                run(*x)
            e1.record()
            torch.cuda.synchronize()
            n = len(mine) - warm
            wall_ms = 1000 * (time.perf_counter() - w0) / max(n, 1)
            cuda_ms = e0.elapsed_time(e1) / max(n, 1)
            tokens = sizes[b] * k * (spec_tokens + MOL_BUCKETS[b])
            if TRACE and b == 0:
                from torch.profiler import ProfilerActivity, profile

                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for x in mine[warm:warm + 5]:
                        run(*x)
                    torch.cuda.synchronize()
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=40, max_name_column_width=90),
                      flush=True)
            out["buckets"][b] = {"wall_ms": wall_ms, "cuda_ms": cuda_ms, "padded_tokens": tokens,
                                 "padded_tokens_per_s": tokens / wall_ms * 1000, "first_steps_s": compile_s}
            projected += counts[b] * wall_ms / 1000
        out["throughput"] = tp.report(0, 1, profile=True)
    out["projected_epoch_s"] = projected
    return out


def pretrain_loss(peaks, masked, target):
    """BCE on presence of every hidden ion (real or decoy), MSE on sqrt intensity of hidden real peaks."""
    logit = peaks[..., 0].float()
    present = target["present"]
    w = masked.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, present, reduction="none")
    bce = (bce * w).sum() / w.sum().clamp_min(1)
    real = (masked & (present > 0)).float()[..., None] * target["slot"][:, None, :].float()
    mse = (((peaks[..., 1:].float() - target["intensity"]) ** 2) * real).sum() / real.sum().clamp_min(1)
    # rank proxy: mean P(real) - P(decoy) among hidden tokens
    prob = logit.sigmoid()
    pos = (prob * present * w).sum() / (present * w).sum().clamp_min(1)
    neg = (prob * (1 - present) * w).sum() / ((1 - present) * w).sum().clamp_min(1)
    return bce + mse, torch.stack([bce.detach(), mse.detach(), (pos - neg).detach()])


# --------------------------------------------------------------------------------------------- held scoring

HELD = ("w1", "np500-table", "np500-table_perm", "np500-k128", "h1-k128")
V5_EVAL = Path("data/tmp/specworld_physics_v5_20261127/eval")
W1_FLAGS = Path("data/tmp/specworld_physics_v8_20261128/held-eval/w1-rr.parquet")
W1_V5, W1_FORWARD = .41229196136232116, .457396


class HeldPanel:
    """A held panel's spectral units, same-formula rows and every (spectral unit, row) pair, on the device."""

    def __init__(self, data_root: Path, name: str, device, tokens: int):
        root = data_root / "units" / name
        manifest = json.loads((root / "manifest.json").read_text())
        self.name, self.device, self.tokens = name, device, tokens
        self.units = Units(root, device)
        self.graphs = Graphs(Path(manifest["graph"]), device)
        bags = pl.read_parquet(root / "bags.parquet").with_row_index("item")
        self.rows = pl.read_parquet(root / "rows.parquet").join(bags.select("bag_id", "item"), on="bag_id",
                                                                 validate="m:1")
        # units without a peak carry no spectrum and are not scored
        spectral = np.load(root / "n_peaks.npy") > 0
        unit_items = pl.DataFrame({"unit": np.flatnonzero(spectral), "item": self.units.item[spectral].astype(np.uint32)})
        self.pairs = self.rows.select("cell_index", "row", "item").join(unit_items, on="item")
        self.bucket = np.searchsorted(np.asarray(MOL_BUCKETS), self.graphs.tokens[self.pairs["row"].to_numpy()])
        if (self.bucket >= len(MOL_BUCKETS)).any():
            raise ValueError(f"{name}: a held graph exceeds the largest token bucket")
        self.unit_idx, self.row_idx = self.pairs["unit"].to_numpy(), self.pairs["row"].to_numpy()

    @torch.no_grad()
    def reader_scores(self, read) -> pl.DataFrame:
        """f per same-formula row: the mean over its bag's spectral units (all rows of a bag share them, so this
        ranks as their sum). Rows of a bag with no spectral unit get f = 0 (all tied), not a structure score."""
        f = torch.empty(len(self.pairs), device=self.device)
        for b, length in enumerate(MOL_BUCKETS):
            sel = np.flatnonzero(self.bucket == b)
            size = 4 * batch_sizes(self.tokens, 1, 1 + PEAKS)[b]
            for i in range(0, len(sel), size):
                part = sel[i:i + size]
                pad = np.r_[part, np.full(size - len(part), part[0])]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = read(self.units.gather(torch.from_numpy(self.unit_idx[pad]).to(self.device)),
                               self.graphs.gather(torch.from_numpy(self.row_idx[pad]).to(self.device), length))
                f[torch.from_numpy(part).to(self.device)] = out[:len(part)].float()
        per_row = (self.pairs.with_columns(f=pl.Series(f.cpu().numpy())).group_by("cell_index")
                   .agg(pl.col("f").mean(), units=pl.len()))
        return (self.rows.select("cell_index", "row").join(per_row, on="cell_index", how="left", validate="1:1")
                .with_columns(pl.col("f").fill_null(0.), pl.col("units").fill_null(0)))

    @torch.no_grad()
    def prior_scores(self, base) -> pl.DataFrame:
        uniq = np.unique(self.row_idx)
        utok = np.searchsorted(np.asarray(MOL_BUCKETS), self.graphs.tokens[uniq])
        prior = np.empty(len(uniq), np.float32)
        for b, length in enumerate(MOL_BUCKETS):
            sel = np.flatnonzero(utok == b)
            size = 4 * batch_sizes(self.tokens, 1, 1)[b]
            for i in range(0, len(sel), size):
                part = sel[i:i + size]
                pad = np.r_[part, np.full(size - len(part), part[0])]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = base(self.graphs.gather(torch.from_numpy(uniq[pad]).to(self.device), length))
                prior[part] = out[:len(part)].float().cpu().numpy()
        return pl.DataFrame({"row": uniq, "prior": prior})


def reader_fn(model):
    return torch.compile(lambda u, m: model(u, m, 1)[0][:, 0], dynamic=False, fullgraph=True)


@torch.no_grad()
def score_held(args):
    """f(unit, row) for every held unit and same-formula row of its bag, and b(row) as the mean of the fold
    priors when they were fitted (b = 0 otherwise)."""
    device = training_device()
    cfg = sr.ReaderConfig(joint_layers=args.joint_layers)
    model = sr.SpecReader(cfg).to(device).eval()
    model.load_state_dict(torch.load(args.out / "fit" / args.checkpoint))
    read = reader_fn(model)
    base = None
    if (args.out / "prior/priors.pt").exists():
        priors = []
        for fold in range(4):
            prior = sr.PriorNet(cfg).to(device).eval()
            prior.load_state_dict(torch.load(args.out / f"prior/fold{fold}.pt"))
            priors.append(prior)
        base = torch.compile(lambda m: torch.stack([p(m) for p in priors]).mean(0), dynamic=False, fullgraph=True)
    for name in HELD:
        panel = HeldPanel(args.data, name, device, args.tokens)
        scored = panel.reader_scores(read)
        if base is None:
            scored = scored.with_columns(prior=pl.lit(0., pl.Float32))
        else:
            scored = scored.join(panel.prior_scores(base), on="row", how="left", validate="m:1")
        if scored["prior"].null_count():
            raise ValueError(f"{name}: a same-formula row has no prior score")
        out_dir = args.out / args.held / name
        out_dir.mkdir(parents=True, exist_ok=True)
        scored.sort("cell_index").write_parquet(out_dir / "scores.parquet")
        print(json.dumps({"panel": name, "rows": scored.height, "pairs": len(panel.pairs),
                          "bags_without_spectral_units": int((scored["units"] == 0).sum()), "prior": base is not None}),
              flush=True)


def w1_monitor(panel: HeldPanel, read, data_root: Path) -> dict:
    """Held W1-disjoint same-formula MRR of f, paired against Forward-v4.0 (monitoring only: never selects)."""
    from casmi.specworld.union_metrics import _family_grid

    scores = panel.reader_scores(read).with_columns(prior=pl.lit(0., pl.Float32)).select("cell_index", "f", "prior")
    rr, family, _ = _mrr_table("w1", scores, ("reader", "forward_v4", "v5"), data_root)
    series = np.column_stack([rr[:, 0], rr[:, 0] - rr[:, 1], rr[:, 0] - rr[:, 2]])
    n = len(rr)
    points, draws = _family_grid(series, family, [(np.arange(n), np.ones(n), 1.)], int(family.max()) + 1, 2000)
    ci = np.quantile(draws, [.025, .975], axis=0).T
    return {"w1_bags": n, "w1_reader": float(points[0]), "w1_minus_forward": float(points[1]),
            "w1_minus_forward_ci95": ci[1].tolist(), "w1_minus_v5": float(points[2])}


def _mrr_table(name, scores, columns, data_root=ROOT):
    """Same-formula MRR on bags with a truth and >1 metric key (max score per key), with per-bag RR rows."""
    from casmi.metric import grouped_rr

    root = data_root / "units" / name
    bags = pl.read_parquet(root / "bags.parquet")
    v5 = pl.read_parquet(V5_EVAL / f"{name}.parquet").select("cell_index", "physics")
    rows = (pl.read_parquet(root / "rows.parquet").join(scores, on="cell_index", validate="1:1")
            .join(v5, on="cell_index", validate="1:1")
            .with_columns(reader=pl.col("f"), reader_prior=pl.col("f") + pl.col("prior"), v5=pl.col("physics")))
    if name == "w1":
        flags = pl.read_parquet(W1_FLAGS).select("bag_id", "disjoint_1713")
        bags = bags.drop("disjoint_1713", strict=False).join(flags, on="bag_id", validate="1:1")
        rows = rows.join(bags.filter("disjoint_1713").select("bag_id"), on="bag_id", how="semi")
    same = (rows.join(bags.select("bag_id", "truth_formula"), on="bag_id")
            .group_by("bag_id", "truth_formula", "key").agg(pl.col(*columns).max(), pl.col("is_true").any())
            .filter(pl.col("is_true").any().over("bag_id") & (pl.len().over("bag_id") > 1))
            .sort("bag_id", "key"))
    starts = np.r_[0, np.flatnonzero(np.diff(same["bag_id"].to_numpy())) + 1]
    label = same["is_true"].to_numpy()
    rr = np.column_stack([grouped_rr(starts, label, same[c].to_numpy()) for c in columns])
    family = same["truth_formula"].gather(starts).rank("dense").to_numpy().astype(np.int64) - 1
    sizes = np.diff(np.r_[starts, len(same)])
    return rr, family, sizes


def report(args):
    from casmi.specworld.union_metrics import _family_grid
    from scripts.frag_physics.roster import Inputs
    from scripts.specworld.physics_data import open_panel
    from scripts.specworld.train_physics import eval_report, swap_report

    columns = ("reader", "forward_v4", "v5", "reader_prior")
    out = {"panels": {}}
    for name in ("w1", "np500-table", "np500-k128", "h1-k128"):
        scores = pl.read_parquet(args.out / args.held / name / "scores.parquet").select("cell_index", "f", "prior")
        rr, family, sizes = _mrr_table(name, scores, columns, args.data)
        n = len(rr)
        series = np.column_stack([rr, rr[:, :1] - rr[:, 1:2], rr[:, :1] - rr[:, 2:3]])
        points, draws = _family_grid(series, family, [(np.arange(n), np.ones(n), 1.)], int(family.max()) + 1, 5000)
        ci = np.quantile(draws, [.025, .975], axis=0).T
        labels = (*columns, "reader_minus_forward_v4", "reader_minus_v5")
        out["panels"][name] = {"bags": n, "median_keys": float(np.median(sizes)),
                               **{k: {"value": float(v), "ci95": c.tolist()} for k, v, c in zip(labels, points, ci, strict=True)}}
        w1_ok = n == 1181 and np.isclose(points[2], W1_V5, atol=1e-9) and np.isclose(points[1], W1_FORWARD, atol=5e-6)
        if name == "w1" and not w1_ok:
            raise ValueError(f"W1 controls failed to reproduce: bags {n}, v5 {points[2]}, forward {points[1]}")
        print(json.dumps({name: out["panels"][name]}), flush=True)
    # SwapGuard with v5's own definitions: the reader's f in the scored column on the NP500 table and its perm
    summaries, swaps = {}, {}
    for name in ("np500-table", "np500-table_perm"):
        panel = open_panel(name, Inputs(), load_native_features=False)
        scores = pl.read_parquet(args.out / args.held / name / "scores.parquet").select("cell_index", "f", "prior")
        rows = (pl.read_parquet(V5_EVAL / f"{name}.parquet").drop("physics", "exact_only")
                .join(scores, on="cell_index", validate="1:1")
                .with_columns(physics=pl.col("f").cast(pl.Float64),
                              exact_only=(pl.col("f") + pl.col("prior")).cast(pl.Float64)).drop("f", "prior"))
        if rows.height != panel.rows.height:
            raise ValueError(f"{name}: SwapGuard rows do not cover the panel")
        summaries[name], _ = eval_report(panel, rows)
        swaps[name] = rows.select("qid", "ik14", "physics", "forward_v4", "exact_only")
    guard = swap_report(swaps, summaries, perm_threshold=.090)
    out["swapguard"] = {"reader": guard["physics"], "reader_prior": guard["exact_only"],
                        "forward_v4": guard["forward_v4"], "rho_cap": .12}
    # primary: the reader's f alone; f + mean b (the structure-only priors) is a separate, separately gated line
    for line in ("reader", "reader_prior"):
        g = out["swapguard"][line]
        g["pass_rho_12"] = g["median_rho"] is not None and g["median_rho"] <= RHO_CAP and g["table_perm_pass"]
    out["checkpoint"] = args.checkpoint
    (args.out / args.held / "report.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["swapguard"], default=float), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prior", "fit", "score", "report"))
    ap.add_argument("--out", type=Path, default=ROOT)
    ap.add_argument("--data", type=Path, default=ROOT, help="root holding units/ and pack/")
    ap.add_argument("--phase", choices=("pretrain", "rank", "both"), default="both")
    ap.add_argument("--tokens", type=int, default=40_000)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--joint-layers", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-rank", type=float, default=2e-4)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--pretrain-epochs", type=int, default=30)
    ap.add_argument("--pretrain-minutes", type=float, default=20, help="pretraining wall budget")
    ap.add_argument("--query-mix", action="store_true", help="resample training queries to the held mix "
                    "(single acquisitions, missing CE); off: the 2x2 put the W1 gap in the rivals, not the queries")
    ap.add_argument("--prior", action="store_true", help="train inside softmax(f + a*b) with the fitted priors")
    ap.add_argument("--rank-epochs", type=int, default=20)
    ap.add_argument("--checkpoint", default="reader.pt", help="score: fit/ checkpoint (reader-unconstrained.pt is "
                    "diagnosis only)")
    ap.add_argument("--held", default="held", help="score/report: output directory under --out")
    ap.add_argument("--profile", action="store_true", help="time real batches per bucket, then stop")
    ap.add_argument("--trace", action="store_true", help="with --profile: CUDA kernel table for bucket 0")
    args = ap.parse_args()
    global TRACE
    TRACE = args.trace
    torch._dynamo.config.cache_size_limit = 32
    {"prior": fit_prior, "fit": fit_reader, "score": score_held, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
